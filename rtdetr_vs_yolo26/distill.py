"""Knowledge distillation for RT-DETR: from a trained RT-DETR teacher and/or a vision foundation model.

Entries in experiments.yaml with a `distill` block train with the usual detection losses plus, on every
training step, losses that pull the model towards frozen teachers run on the same augmented batch.

Detector teacher (`teacher` and the keys next to it; DF18, DQ18, DFQ18, DFQ18K, KDG18, KDGK18, KDS18, KDGF18,
KDP18, KDM18, KDR18, KDA18, KDG50, TQI18, TQS18, TQIF18, FLI18, FLS18, DW18, DWC18, FGD18, FGDS18, FGDN18,
PKD18, OCW18, OCW18W, KDG18-SQ1, KDG18-SQ1E, KDG18-SQ1T, KDG18-SQ1TS, KDG18-SQ9, KDG18-SQ9T and KDG18-SQ9TS): a
trained RT-DETR-R50 (A6, V3K, SQ1 or SQ9, seed 42 best EMA) distilled into an RT-DETR-R18 student (an R50 one in
KDG50; an R18 with SQ1's or SQ9's static content queries in KDG18-SQ1, KDG18-SQ1E, KDG18-SQ1TS, KDG18-SQ9 and
KDG18-SQ9TS).

* feature distillation (`feature_weight` > 0): channel-wise distillation (CWD, Shu et al., ICCV 2021)
  between the student's and the teacher's HybridEncoder outputs. Both encoders emit 256 channels at
  strides 8/16/32, so the maps are compared directly, without an adapter. For every channel the spatial
  softmax of teacher/tau is the target for the student's (KL, times tau^2), averaged over images and
  channels and summed over the three levels (`feature_levels`, e.g. [0] for stride 8 only, picks some).
* query distillation (`logit_weight` > 0): KD-DETR (Wang et al., CVPR 2024), consistent distillation
  points in RT-DETR form. Both models have the same feature-map sizes, so an encoder position is a valid
  index into either memory; a distillation point is a position plus the teacher's initial box there, and
  each model decodes it from its own memory content. Points are
  - specific (always): the teacher's 300 selected positions; the teacher's own outputs are the targets;
  - general (`general_points` > 0, the paper uses 300): that many positions drawn uniformly at random
    from the valid anchors of all levels, redrawn every step, decoded by the teacher in a second pass.
  Every student decoder layer is pulled towards the teacher's final-layer scores (Bernoulli KL of the
  sigmoid scores, all six classes) and boxes (5 L1 + 2 GIoU), each point weighted by the teacher's top
  score (the paper's foreground rebalance weight); the student's encoder head at the same positions is
  pulled towards the teacher's encoder head the same way, weighted by the teacher's encoder-head top
  score. The sums run over all points and are divided by the summed weight, which plays the role of the
  number of boxes in the detection losses. This adapts the paper to RT-DETR and is not its exact
  formulas or settings: the score term is our choice of a per-class Bernoulli KL on RT-DETR's sigmoid
  scores; the specific points are the teacher's own top-k encoder positions with its initial boxes; the
  normalisation is ours; and the encoder-head term has no counterpart in the paper's DAB/Deformable-DETR
  setting.
* static-query students (`student_query_content`; KDG18-SQ1, KDG18-SQ1E; our addition). SQ1's decoder
  (static_query.py, static_fusion replace) builds its matching queries from learned static vectors S_i paired
  with the score rank i, not from the encoder content. `encoder` (the default; every other run and KDG18-SQ1E)
  keeps the student passes above: the student decodes every point from its own encoder content, a kind of
  query its detection pass never builds (SQ8 trained an SQ1 decoder on such queries as well and lost 1.13 to
  SQ1). `static` (KDG18-SQ1) builds the content the way the student builds its own queries,
  decoder.static_query applied to that content, so the i-th point of a set gets S_i: the specific points are
  the teacher's selection in score order, so S_i meets the teacher's rank i as it meets the student's own rank
  i (on the student's own selection the pass reproduces its detection queries), while the general points come
  in random draw order and get the entries in that order. Points, teacher passes, weights and losses are
  unchanged; with `static` the static vectors also get the distillation gradient. KD-DETR shares the same
  object queries (content and position) between teacher and student; A6 has no static vectors to share, so
  each model builds the content at a shared point by its own rule.
  The own rule also covers SQ9 (class_content into the decoder input, KDG18-SQ9, KDG18-SQ9TS): content =
  S_i + sigmoid(encoder class logits at the point) @ E, the logits the model's own encoder head gives there.
* static-query teachers (`teacher_query_content`; KDG18-SQ1T, KDG18-SQ1TS, KDG18-SQ9T, KDG18-SQ9TS; our
  addition). The teacher's specific-point targets are its own detection outputs whatever the option. At the
  general and ground-truth points `encoder` (the default) decodes the teacher's encoder content, which an SQ1
  or SQ9 teacher never sees in its own forward; `static` builds the content by the teacher's own rule, as
  `student_query_content static` does for the student (point i of a set gets S_i, plus SQ9's class prior).
* small-box boost (`small_boost` > 1; KDS18, our addition): every point's weight is further multiplied by
  clamp(SMALL_SIDE / sqrt(w h), 1, small_boost), with w, h the teacher's box at that point (its final box in
  the decoder term, its encoder box in the encoder-head term), normalised to the image, so SMALL_SIDE =
  1/40 is 32 px at 1280: with small_boost 4 a point on a 16 px box counts twice and one on a box of 8 px
  or less four times as much as before. The top-score weight counts the weld's small, low-confidence
  defects little (porosity: median 10 px at 1280, and A6 itself scores a quarter of them below 0.5), and
  the #89 diagnosis found KDG18 left porosity recall where R18A had it. The sums are still divided by the
  summed weight, so the boost moves weight between points rather than scaling the loss.
* ground-truth-aware points (KDP18, KDM18, KDR18, KDA18; our additions, each against KDG18). The #94 diagnosis
  found most of the porosity the students lose to be found at the right place with a low score (KDG18 31.0%
  of porosity, KDGK18 36.7%, A6 itself 26.3%), and KDGK18 copied its teacher's low scores. KD-DETR's points
  and weights both follow the teacher's confidence, so a pore the teacher scores low is rarely sampled,
  counts little when it is, and teaches the student that low score. Three options use the training
  ground truth, one for each of these:
  - sampling (`gt_points` = k > 0): for every ground-truth box, the k encoder positions whose teacher
    proposal (initial box) overlaps it most (IoU), taken rank by rank over the boxes up to
    GT_POINTS_PER_IMAGE per image, are added as a third set of points, decoded by the teacher like the
    general ones and weighted the same way. KD-DETR samples heterogeneous distillation points by anchor
    IoU with the ground truth (k = 10); CLoCKDistill (Lan et al., WACV 2026) builds its distillation
    queries from the ground-truth boxes.
  - weighting (`matched_iou_weight`): the teacher's final predictions at all points are matched one to one
    with the ground truth (Hungarian, A6's matcher costs); a matched point is weighted by the IoU of the
    teacher's box with its ground truth instead of the teacher's top score (in the encoder-head term the
    teacher's encoder box), the other points as before. This is the decoupled weighting of D-FINE's DDF
    loss (Peng et al., ICLR 2025), there for "high-IoU but low-confidence predictions"; DETRDistill (Chang
    et al., ICCV 2023) weights its teacher queries by a ground-truth quality score in the same spirit.
  - target (`matched_iou_target`): with the same matching, a matched point's teacher score for the ground
    truth's class is raised to at least that IoU (RT-DETR's own VFL target for a matched query is the IoU),
    so the student is not taught to score a well-placed box on a real object lower than its overlap; the
    other classes, the unmatched points (the teacher's suppressed duplicates among them) and the weights
    are unchanged.
* teacher quality floor (`score_floor`; TQI18, TQS18, TQIF18, FLI18, FLS18; our addition). None of the options
  above moved the porosity the students score low (#101 diagnosis: 31-33% of porosity found at the right place
  below 0.5 in all seven KD-DETR students with the A6 teacher and in R18A, 26.3% in A6): they all act on the
  extra distillation points, while the student's own scores are trained by its VFL, whose target for a matched
  query is the IoU of the student's own box. Our reading, not yet tested: a few pixels of error cut that IoU
  sharply on a pore of ten, so the student is taught to score the pores it finds low. With a floor, the
  student's VFL target (and, as VFL weights a positive by its target, the weight) for the queries matched to a
  ground-truth box is at least that box's floor, taken from the teacher on the same batch: the teacher's final
  predictions on its 300 queries are matched one to one with the ground truth (Hungarian, A6's costs, as
  above), and a box's floor is the IoU of the teacher's matched box with it (`teacher_iou`) or the teacher's
  score for the box's class there (`teacher_score`). The floor applies wherever the criterion computes VFL
  (final and auxiliary decoder layers, the encoder head, the denoising queries) and changes nothing else; a
  floor of 0 is RT-DETR's own VFL. It needs no query distillation (FLI18 and FLS18 have only the floor).
* difference-aware point weights (`point_weight`; DW18, DWC18). KD-DETR's top-score weight is largest on the
  large, clear objects the student already scores like the teacher, and smallest on the pores the teacher
  scores low (#102). BCKD (Yang et al., ICCV 2023, "Bridging Cross-task Protocol Inconsistency for
  Distillation in Dense Object Detection", Sec. 3.2-3.3) weights its binary classification distillation of each
  class at each point by |teacher score - student score| and its localization distillation by the largest of
  those over the classes; the difference-aware weighted BCDL of Cao et al. (Sci. Rep. 16, 25700, 2026) is the
  same weight with an exponent (1 in their experiments). `difference` uses both weights in our score and box
  terms (the score term's per-class Bernoulli KL has the gradient of BCKD's binary cross entropy),
  `difference_cls` only the first. The weights carry no gradient and the divisor is still the summed
  top-score weight (ours; BCKD divides by a count), so only which points and classes count changes.
* FGD focal distillation (`feature_loss: fgd`; FGD18, FGDS18). Focal and Global Distillation (Yang et al.,
  CVPR 2022) compares the encoder maps inside the training ground-truth boxes and outside them separately:
  every cell of a box gets 1 / (the box's number of cells), the smallest box's where boxes overlap, so a pore
  of a few cells counts as much as a whole weld bead, and the background shares a weight of 1; the teacher's
  spatial and channel attention (softmax of the mean |feature| over channels / positions, temperature T =
  feature_tau) weight the squared differences, and an L1 term pulls the student's attention to the
  teacher's. CWD (KDGF18) instead normalises each channel over the whole map, where pores are a few of
  25600 cells. The masks and sums follow the released code (mmdet/distillation/losses/fgd.py, FeatureLoss),
  with the released weights for anchor-free one-stage detectors (FGD_ALPHA, FGD_BETA, FGD_GAMMA, T = 0.5;
  feature_weight 1 keeps them as they are). The global (GcBlock relation) term is left out: it trains
  extra modules, and on top of the focal term it adds 0.2 mAP in the paper's Table 4 (RetinaNet, 40.2 to
  40.4). "Model Scaling Degrades Small-Object Detection in PCB Inspection" (FAIA, 2026; read from its
  abstract only) raises the P3 weight of the feature distillation for small defects; FGDS18 distils stride
  8 only.
* standardised maps (`feature_norm: standardize`; FGDN18) and PKD (`feature_loss: pkd`; PKD18). In the
  FGD18 / FGDS18 smoke runs of issue 106 loss_kd_feat started at 4385 / 2218, so the two runs were
  skipped; the unweighted terms at the first step (fgd_fg 0.01 against fgd_bg 5.4e6, fgd_att 3.7e4 of at
  most about 6.9e4) read as FGD's attention, a softmax of the mean |feature| at temperature 0.5 tuned on
  FPN maps, piling onto a few background cells of our larger-valued encoder maps (our reading; the
  `fgd_top_cell` statistic, the largest share of the teacher's stride-8 spatial attention on one cell,
  checks it). PKD (Cao et al., "PKD: General Distillation Framework
  for Object Detectors via Pearson Correlation Coefficient", NeurIPS 2022) standardises every channel to
  zero mean and unit variance over the batch and the positions before comparing the maps, which removes
  the scale of either model's features; `feature_norm: standardize` applies that normalisation (pkd_norm,
  mmrazor's PKDLoss.norm) to both maps before CWD or FGD, so FGDN18 is FGD18 on standardised maps.
  `feature_loss: pkd` is PKD itself: the MSE of the standardised maps over 2 (about 1 - Pearson r),
  summed over the levels, with the paper's weight for one-stage teachers (feature_weight 10).
* CWD without the teacher's outlier cells (`feature_outlier_share`; OCW18, OCW18W; our addition). Issue 110
  (results/rtdetr_vs_yolo26_feature_focus_2026-11-08/) found that the largest cell of A6's encoder maps by
  mean_c |f| is the top-left corner in 327 of 349 validation images, never inside a box, and that the R18
  students have their largest cell at the same place 91-96% of the time, R18A without distillation included;
  48% of KDGF18's CWD gradient at stride 8 falls on the teacher's top 1% of cells, and porosity boxes get
  0.8% of it on 0.6% of the cells. With feature_outlier_share the teacher's largest cells by mean_c |f| (that
  share of each image's cells at each level, at least one, as in feature_focus.py) are left out of both
  spatial softmaxes, so CWD matches the distribution over the other cells; CWD only.

Vision foundation model (`vfm`; VD18, VDA6): the Deep Semantic Injector of RT-DETRv4 (Liao et al.,
2025). A training-only linear projector (`encoder.dsi_projector`, 256 -> 768, attached to the model when
it is built so the optimizer, EMA and checkpoints include it; the forward pass never uses it) maps the
AIFI output F5 (stride 32) to the teacher's width, and the loss is 1 - cosine similarity with the frozen
DINOv2 ViT-B/14 patch tokens, averaged over the F5 positions. The teacher sees the batch normalised with
the ImageNet statistics and resized (bicubic, antialiased) so that its 14-pixel patch grid equals the F5
grid. With `gam`, RT-DETRv4's Gradient-guided Adaptive Modulation sets the loss weight: at the end of
every epoch the mean share of the gradient L1 norm that falls on AIFI is compared with [rho - delta,
rho + delta] percent and the weight is rescaled towards the nearer bound (ratio p*(1-r)/(r*(1-p)),
clamped to [0.1 x, 10 x]). RT-DETRv4 releases DINOv3 ViT-B/16 as the teacher; DINOv2 ViT-B/14 is used
here because its weights are public without a licence request, and the framework is teacher-agnostic.

The teachers are attached lazily on the first training forward, after the trainer has copied the model
into its EMA, so evaluation, EMA, checkpoints and exported weights only ever contain the student.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import common

DETECTOR_KEYS = {'teacher', 'teacher_native_config', 'teacher_weights', 'teacher_weights_sha256',
                 'feature_weight', 'feature_tau', 'logit_weight'}
OPTIONAL_DETECTOR_KEYS = {'general_points', 'small_boost', 'gt_points', 'matched_iou_weight', 'matched_iou_target',
                          'score_floor', 'point_weight', 'feature_loss', 'feature_levels', 'feature_norm',
                          'feature_outlier_share', 'student_query_content', 'teacher_query_content'}
SCORE_FLOORS = ('teacher_iou', 'teacher_score')
# student_query_content; the first is the default. teacher: the student decodes the content the teacher
# used at each point (shared queries, KDG18-SQ1SH)
STUDENT_CONTENTS = ('encoder', 'static', 'teacher')
TEACHER_CONTENTS = ('encoder', 'static')  # teacher_query_content; the first is the default
POINT_WEIGHTS = ('teacher_score', 'difference', 'difference_cls')  # the first is KD-DETR's, the default
FEATURE_LOSSES = ('cwd', 'fgd', 'pkd')  # the first is the default
FEATURE_NORMS = ('standardize',)  # feature_norm left out: the maps as the encoders emit them
# feature_loss fgd: FGD's released balance weights for anchor-free one-stage detectors (yzd-v/FGD,
# configs/distillers/fgd/fgd_reppoints_rx101_64x4d_distill_reppoints_r50_fpn_2x_coco.py: alpha_fgd, beta_fgd,
# gamma_fgd; its temp 0.5 is feature_tau). The paper's Sec. 4.1 prints gamma 8e-3 for these; the configs use
# 8e-4. The global (GcBlock relation) term and its lambda are left out.
FGD_ALPHA, FGD_BETA, FGD_GAMMA = 1.6e-3, 8e-4, 8e-4
VFM_KEYS = {'model', 'repo', 'repo_commit', 'source_sha256', 'weights', 'weights_sha256', 'weight', 'gam'}
GAM_KEYS = {'rho', 'delta'}
# torch.hub constructor arguments of dinov2_vitb14 (dinov2/hub/backbones.py), built without torch.hub
VFM_MODELS = {'dinov2_vitb14': {'arch': 'vit_base', 'dim': 768,
                                'kwargs': dict(patch_size=14, img_size=518, init_values=1.0, ffn_layer='mlp',
                                               block_chunks=0, num_register_tokens=0,
                                               interpolate_antialias=False, interpolate_offset=0.1)}}
PROJECTOR = 'dsi_projector'  # attribute of model.encoder
AIFI_PREFIX = 'encoder.encoder.'  # parameter names of the HybridEncoder's transformer layer (AIFI)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SMALL_SIDE = 1 / 40     # small_boost: boxes with a side (sqrt of the area) below this fraction count more
BOX_L1_WEIGHT = 5.0    # same weights as the detection loss (loss_bbox 5, loss_giou 2)
BOX_GIOU_WEIGHT = 2.0
GT_POINTS_PER_IMAGE = 300  # gt_points: at most this many ground-truth points per image
# matched_iou_weight / matched_iou_target: one-to-one matching with A6's matcher (rtdetr_native.yml)
MATCH_COSTS = {'cost_class': 2, 'cost_bbox': 5, 'cost_giou': 2}
MATCH_ALPHA, MATCH_GAMMA = 0.25, 2.0
LOG_EVERY = 50


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def check_spec(spec):
    keys = set(spec)
    unknown = keys - DETECTOR_KEYS - OPTIONAL_DETECTOR_KEYS - {'vfm'}
    if unknown:
        raise ValueError(f'distill block has unknown keys {sorted(unknown)}')
    detector = keys & (DETECTOR_KEYS | OPTIONAL_DETECTOR_KEYS)
    if detector and not DETECTOR_KEYS <= keys:
        raise ValueError(f'a detector teacher needs all of {sorted(DETECTOR_KEYS)}')
    if not detector and 'vfm' not in spec:
        raise ValueError('distill needs a detector teacher, a vfm teacher or both')
    if detector:
        fw, lw, tau = float(spec['feature_weight']), float(spec['logit_weight']), float(spec['feature_tau'])
        floor = spec.get('score_floor')
        if 'score_floor' in spec and floor not in SCORE_FLOORS:
            raise ValueError(f'score_floor must be one of {list(SCORE_FLOORS)}')
        if fw < 0 or lw < 0 or not (fw or lw or floor):
            raise ValueError('distill needs a nonnegative feature_weight and logit_weight, at least one positive '
                             'unless a score_floor is the only use of the teacher')
        if tau <= 0:
            raise ValueError('feature_tau must be positive')
        general = spec.get('general_points', 0)
        if not isinstance(general, int) or isinstance(general, bool) or general < 0:
            raise ValueError('general_points must be a nonnegative integer')
        if general and not lw:
            raise ValueError('general_points are distillation points for the query losses (logit_weight > 0)')
        boost = spec.get('small_boost', 1)
        if isinstance(boost, bool) or not isinstance(boost, (int, float)) or not boost >= 1:
            raise ValueError('small_boost must be a number >= 1 (1 leaves the weights as they are)')
        if boost != 1 and not lw:
            raise ValueError('small_boost weights the points of the query losses (logit_weight > 0)')
        gt = spec.get('gt_points', 0)
        if not isinstance(gt, int) or isinstance(gt, bool) or gt < 0:
            raise ValueError('gt_points must be a nonnegative integer')
        if gt and not lw:
            raise ValueError('gt_points are distillation points for the query losses (logit_weight > 0)')
        for key in ('matched_iou_weight', 'matched_iou_target'):
            if not isinstance(spec.get(key, False), bool):
                raise ValueError(f'{key} must be true or false')
            if spec.get(key, False) and not lw:
                raise ValueError(f'{key} changes the query losses (logit_weight > 0)')
        point_weight = spec.get('point_weight', POINT_WEIGHTS[0])
        if point_weight not in POINT_WEIGHTS:
            raise ValueError(f'point_weight must be one of {list(POINT_WEIGHTS)}')
        if point_weight != POINT_WEIGHTS[0]:
            if not lw:
                raise ValueError('point_weight weights the points of the query losses (logit_weight > 0)')
            if boost != 1 or spec.get('matched_iou_weight', False):
                raise ValueError('point_weight difference replaces the teacher-score weight that small_boost and '
                                 'matched_iou_weight change')
        if spec.get('feature_loss', FEATURE_LOSSES[0]) not in FEATURE_LOSSES:
            raise ValueError(f'feature_loss must be one of {list(FEATURE_LOSSES)}')
        if 'feature_loss' in spec and not fw:
            raise ValueError('feature_loss chooses the feature distillation (feature_weight > 0)')
        if 'feature_levels' in spec:
            levels = spec['feature_levels']
            if (not isinstance(levels, list) or not levels or levels != sorted(set(levels))
                    or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in levels)):
                raise ValueError('feature_levels must be a nonempty increasing list of encoder level indices')
            if not fw:
                raise ValueError('feature_levels choose the levels of the feature distillation (feature_weight > 0)')
        if 'feature_norm' in spec:
            if spec['feature_norm'] not in FEATURE_NORMS:
                raise ValueError(f'feature_norm must be one of {list(FEATURE_NORMS)}')
            if not fw:
                raise ValueError('feature_norm normalises the maps of the feature distillation (feature_weight > 0)')
            if spec.get('feature_loss', FEATURE_LOSSES[0]) == 'pkd':
                raise ValueError('feature_loss pkd standardises the maps itself')
        if 'feature_outlier_share' in spec:
            share = spec['feature_outlier_share']
            if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share < 0.5:
                raise ValueError('feature_outlier_share must be a number in (0, 0.5)')
            if not fw or spec.get('feature_loss', FEATURE_LOSSES[0]) != 'cwd':
                raise ValueError('feature_outlier_share leaves cells out of the CWD feature distillation '
                                 '(feature_weight > 0, feature_loss cwd)')
        if 'student_query_content' in spec:
            if spec['student_query_content'] not in STUDENT_CONTENTS:
                raise ValueError(f'student_query_content must be one of {list(STUDENT_CONTENTS)}')
            if not lw:
                raise ValueError("student_query_content builds the student's distillation queries (logit_weight > 0)")
            if spec['student_query_content'] == 'teacher' and spec.get('teacher_query_content') != 'static':
                raise ValueError('student_query_content teacher shares the content of a static teacher at every '
                                 'point set (teacher_query_content static)')
        if 'teacher_query_content' in spec:
            if spec['teacher_query_content'] not in TEACHER_CONTENTS:
                raise ValueError(f'teacher_query_content must be one of {list(TEACHER_CONTENTS)}')
            if not (lw and (spec.get('general_points') or spec.get('gt_points'))):
                raise ValueError("teacher_query_content builds the teacher's queries at the general or ground-truth "
                                 "points (logit_weight > 0 with general_points or gt_points)")
    if 'vfm' in spec:
        check_vfm(spec['vfm'])
    return spec


def check_vfm(vfm):
    if not isinstance(vfm, dict) or set(vfm) != VFM_KEYS:
        raise ValueError(f'vfm block keys must be {sorted(VFM_KEYS)}')
    if vfm['model'] not in VFM_MODELS:
        raise ValueError(f'unknown vfm model {vfm["model"]}; choose from {sorted(VFM_MODELS)}')
    if not _is_sha256(vfm['source_sha256']):
        raise ValueError('vfm source_sha256 must be a lowercase sha256')
    # The weights' hash is recorded at the first run when it is not known yet (null).
    if vfm['weights_sha256'] is not None and not _is_sha256(vfm['weights_sha256']):
        raise ValueError('vfm weights_sha256 must be null or a lowercase sha256')
    if not float(vfm['weight']) > 0:
        raise ValueError('vfm weight (the initial DSI loss weight) must be positive')
    gam = vfm['gam']
    if gam is not None:
        if not isinstance(gam, dict) or set(gam) != GAM_KEYS:
            raise ValueError(f'gam must be null or have keys {sorted(GAM_KEYS)}')
        rho, delta = float(gam['rho']), float(gam['delta'])
        if not (0 <= delta < rho < 100):
            raise ValueError('gam needs 0 <= delta < rho < 100 (percent)')
    return vfm


def verify_teacher(spec):
    """Teacher checkpoint path, checked against the SHA256 pinned in experiments.yaml."""
    path = common.resolve(spec['teacher_weights'])
    if not path.is_file():
        raise SystemExit(f'Missing teacher checkpoint {path} ({spec["teacher"]} seed 42 best)')
    digest = common.sha256(path)
    if spec['teacher_weights_sha256'] is None:
        # public-dataset students (PUBLIC.md): the teacher is trained first, then its hash is pinned in a commit
        raise SystemExit(f'{spec["teacher"]} teacher hash is not pinned yet: {path} sha256 {digest}; '
                         'write it into teacher_weights_sha256 of experiments.yaml and commit before training students')
    if digest != spec['teacher_weights_sha256']:
        raise SystemExit(f'{path} sha256 {digest} != pinned {spec["teacher_weights_sha256"]}')
    return path, digest


def source_digest(repo):
    """sha256 over the DINOv2 files the teacher is built from (relative path, NUL, bytes, NUL each)."""
    repo = Path(repo)
    files = [repo / 'dinov2/models/vision_transformer.py'] + sorted((repo / 'dinov2/layers').glob('*.py'))
    digest = hashlib.sha256()
    for f in files:
        if not f.is_file():
            raise SystemExit(f'Missing DINOv2 source file {f}')
        digest.update(str(f.relative_to(repo)).encode() + b'\0' + f.read_bytes() + b'\0')
    return digest.hexdigest()


def verify_vfm(vfm):
    """Source tree and weights of the foundation-model teacher; the weights' hash is checked when pinned."""
    repo, weights = common.resolve(vfm['repo']), common.resolve(vfm['weights'])
    if not weights.is_file():
        raise SystemExit(f'Missing {vfm["model"]} weights {weights}')
    got = source_digest(repo)
    if got != vfm['source_sha256']:
        raise SystemExit(f'{repo} DINOv2 source sha256 {got} != pinned {vfm["source_sha256"]} '
                         f'(commit {vfm["repo_commit"]})')
    digest = common.sha256(weights)
    if vfm['weights_sha256'] is not None and digest != vfm['weights_sha256']:
        raise SystemExit(f'{weights} sha256 {digest} != pinned {vfm["weights_sha256"]}')
    return repo, weights, digest


def build_teacher(spec, device):
    """The teacher from its native config with the checkpoint's EMA weights (the evaluated ones), frozen.

    rtdetr_pytorch merges configs into shared dicts in place: every YAMLConfig starts from load_config's one
    default dict, merge_config updates the nested dicts of the module-level GLOBAL_CONFIG, and the student's
    built criterion keeps a reference to its weight_dict. Merging a teacher config with other loss weights
    therefore rewrote the student's (issue 94: the V3K teacher turned the R18 student's VFL weight from 1
    into 3). The teacher is read into a fresh dict and created against copies of the registry entries, and
    the original entries are put back, so nothing the student was built from or still holds changes."""
    from src.core import yaml_utils

    path, digest = verify_teacher(spec)

    def copy_dicts(value):
        return {k: copy_dicts(v) for k, v in value.items()} if isinstance(value, dict) else value
    registry = yaml_utils.GLOBAL_CONFIG
    originals = dict(registry)
    registry.update(copy_dicts(originals))
    try:
        cfg = yaml_utils.load_config(str(common.repo_path(spec['teacher_native_config'])), dict())
        yaml_utils.merge_config(cfg)  # what YAMLConfig(...).model does, without the shared default dict
        teacher = yaml_utils.create(cfg['model'])
    finally:
        registry.clear()
        registry.update(originals)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint['ema'] if isinstance(checkpoint, dict) and 'ema' in checkpoint else checkpoint
    teacher.load_state_dict(state, strict=True)
    teacher.to(device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    record = {'teacher': spec['teacher'], 'path': str(path), 'sha256': digest,
              'epoch': checkpoint.get('epoch') if isinstance(checkpoint, dict) else None,
              'best_ap': checkpoint.get('best_ap') if isinstance(checkpoint, dict) else None,
              'parameters': sum(p.numel() for p in teacher.parameters())}
    return teacher, record


def attach_projector(model, vfm):
    """The DSI projector as a submodule of the model, so the trainer optimises, averages and saves it."""
    hidden = model.encoder.hidden_dim
    setattr(model.encoder, PROJECTOR, torch.nn.Linear(hidden, VFM_MODELS[vfm['model']]['dim']))
    return model


class VFMTeacher(torch.nn.Module):
    """Frozen DINOv2 patch tokens on the student's stride-32 grid: [B, dim, H/32, W/32]."""

    def __init__(self, vfm, stride=32):
        super().__init__()
        repo, weights, digest = verify_vfm(vfm)
        info = VFM_MODELS[vfm['model']]
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from dinov2.models import vision_transformer as vits
        self.model = vits.__dict__[info['arch']](**info['kwargs'])
        self.model.load_state_dict(torch.load(weights, map_location='cpu'), strict=True)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.patch, self.stride, self.dim = info['kwargs']['patch_size'], stride, info['dim']
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.record = {'model': vfm['model'], 'path': str(weights), 'sha256': digest,
                       'sha256_pinned': vfm['weights_sha256'] is not None, 'repo': str(repo),
                       'repo_commit': vfm['repo_commit'], 'source_sha256': vfm['source_sha256'],
                       'parameters': sum(p.numel() for p in self.model.parameters())}

    def train(self, mode=True):
        return super().train(False)  # always frozen

    @torch.no_grad()
    def forward(self, images):
        b, _, h, w = images.shape
        if h % self.stride or w % self.stride:
            raise ValueError(f'input {h}x{w} is not a multiple of stride {self.stride}')
        gh, gw = h // self.stride, w // self.stride
        x = (images.float() - self.mean) / self.std
        x = F.interpolate(x, size=(gh * self.patch, gw * self.patch), mode='bicubic', align_corners=False,
                          antialias=True)
        tokens = self.model.forward_features(x)['x_norm_patchtokens']
        if tokens.shape[1] != gh * gw:
            raise ValueError(f'{tokens.shape[1]} patch tokens for a {gh}x{gw} grid')
        return tokens.transpose(1, 2).reshape(b, -1, gh, gw)


def gam_update(weight, percent, rho, delta):
    """RT-DETRv4's epoch-end rule: new weight and reason, given the mean AIFI gradient share in percent."""
    lower, upper = rho - delta, rho + delta
    if not percent > 1e-6:
        return weight, 'no_gradient'
    if lower <= percent <= upper:
        return weight, 'in_range'
    target = upper if percent < lower else lower
    p, r = target / 100.0, percent / 100.0
    ratio = max(p * (1.0 - r) / (r * (1.0 - p)), 0.1)
    new = min(max(weight * ratio, weight / 10.0), weight * 10.0)
    return new, f'towards_{target:g}%'


def cwd_loss(student, teacher, tau, outlier_share=0.0):
    """Channel-wise distillation for one level: [B, C, H, W] maps, mean over images and channels. With
    outlier_share > 0 the teacher's largest cells by mean_c |f| (that share of each image's cells, at least one)
    are left out of both spatial softmaxes."""
    b, c, h, w = student.shape
    s = student.float().reshape(b, c, h * w) / tau
    t = teacher.float().reshape(b, c, h * w) / tau
    if outlier_share:
        n = h * w
        k = min(max(1, int(round(n * outlier_share))), n - 1)
        act = teacher.detach().float().abs().mean(1).reshape(b, n)
        keep = act.topk(n - k, dim=1, largest=False).indices  # every cell but the k largest
        keep = keep[:, None, :].expand(b, c, n - k)
        s, t = s.gather(2, keep), t.gather(2, keep)
    s, t = s.reshape(b * c, -1), t.reshape(b * c, -1)
    p = F.softmax(t, dim=1)
    return (p * (F.log_softmax(t, dim=1) - F.log_softmax(s, dim=1))).sum(1).mean() * tau ** 2


def fgd_masks(boxes, h, w):
    """FGD's masks for one image on an h x w map (official mmdet code, FeatureLoss.forward): boxes [K, 4]
    normalised cxcywh cover the cells floor(x0 w)..ceil(x1 w) and floor(y0 h)..ceil(y1 h), both ends
    included; a covered cell takes 1 / (number of cells of the box), the smallest box's where boxes overlap
    (foreground scale mask M * S), and the other cells share 1 (background scale mask (1 - M) * S)."""
    fg = torch.zeros(h, w, device=boxes.device)
    if len(boxes):
        b = box_cxcywh_to_xyxy(boxes.float()).clamp(0.0, 1.0)
        x0, x1 = torch.floor(b[:, 0] * w), torch.ceil(b[:, 2] * w)
        y0, y1 = torch.floor(b[:, 1] * h), torch.ceil(b[:, 3] * h)
        area = 1.0 / ((y1 + 1 - y0) * (x1 + 1 - x0))
        ys = torch.arange(h, device=boxes.device, dtype=torch.float32)[None, :, None]
        xs = torch.arange(w, device=boxes.device, dtype=torch.float32)[None, None, :]
        inside = ((ys >= y0[:, None, None]) & (ys <= y1[:, None, None]) &
                  (xs >= x0[:, None, None]) & (xs <= x1[:, None, None]))
        fg = (inside * area[:, None, None]).amax(0)
    bg = (fg == 0).float()
    return fg, bg / bg.sum().clamp(min=1.0)


def pkd_norm(f):
    """PKD's normalisation (mmrazor PKDLoss.norm): every channel of a [N, C, H, W] map to zero mean and unit
    variance over the batch and the positions (unbiased standard deviation, plus 1e-6), in fp32."""
    n, c, h, w = f.shape
    x = f.float().permute(1, 0, 2, 3).reshape(c, -1)
    x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
    return x.reshape(c, n, h, w).permute(1, 0, 2, 3)


def pkd_loss(student, teacher):
    """PKD's imitation loss for one level, unweighted (mmrazor PKDLoss.forward): the mean squared difference
    of the standardised maps over 2, which is about 1 - (the channels' mean Pearson r)."""
    return F.mse_loss(pkd_norm(student), pkd_norm(teacher)) / 2


def fgd_attention(f, temp):
    """FGD's spatial [N, H, W] and channel [N, C] attention masks (Eq. 5-8) of a [N, C, H, W] map."""
    n, c, h, w = f.shape
    value = f.abs()
    spatial = h * w * F.softmax((value.mean(1) / temp).reshape(n, -1), dim=1).reshape(n, h, w)
    channel = c * F.softmax(value.mean((2, 3)) / temp, dim=1)
    return spatial, channel


def fgd_loss(student, teacher, fg, bg, temp):
    """Focal distillation of FGD for one level, unweighted: (foreground, background, attention) losses, each
    summed over the map and averaged over the N images like the official code. fg, bg [N, H, W] from
    fgd_masks; the teacher's attention weights the squared differences (Eq. 9), and the student's attention
    is pulled to the teacher's by L1 (Eq. 10). The maps have the same width, so there is no adapter."""
    s, t = student.float(), teacher.float()
    n = len(s)
    s_spatial, s_channel = fgd_attention(s, temp)
    t_spatial, t_channel = fgd_attention(t, temp)
    sq = (s - t) ** 2 * t_spatial[:, None] * t_channel[:, :, None, None]
    fg_loss = (sq * fg[:, None]).sum() / n
    bg_loss = (sq * bg[:, None]).sum() / n
    att = ((s_channel - t_channel).abs().sum() + (s_spatial - t_spatial).abs().sum()) / n
    return fg_loss, bg_loss, att


def dsi_loss(projected, teacher):
    """1 - cosine similarity per position, averaged: projected [B, N, D], teacher [B, D, H, W] with N = HW."""
    target = teacher.float().flatten(2).transpose(1, 2)
    if projected.shape != target.shape:
        raise ValueError(f'projected F5 {tuple(projected.shape)} != teacher tokens {tuple(target.shape)}')
    return (1 - F.cosine_similarity(projected.float(), target, dim=-1)).mean()


def sigmoid_kl(student_logits, teacher_prob):
    """Elementwise KL(Bernoulli(teacher) || Bernoulli(sigmoid(student))); zero when the scores agree."""
    t = teacher_prob
    entropy = -(torch.xlogy(t, t) + torch.xlogy(1 - t, 1 - t))
    return F.binary_cross_entropy_with_logits(student_logits, t, reduction='none') - entropy


def box_cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def paired_giou(a, b):
    """GIoU of matching rows of two [..., 4] cxcywh box tensors."""
    a, b = box_cxcywh_to_xyxy(a), box_cxcywh_to_xyxy(b)
    area_a = (a[..., 2] - a[..., 0]).clamp(min=0) * (a[..., 3] - a[..., 1]).clamp(min=0)
    area_b = (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)
    lt, rb = torch.maximum(a[..., :2], b[..., :2]), torch.minimum(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = area_a + area_b - inter
    iou = inter / union.clamp(min=1e-7)
    elt, erb = torch.minimum(a[..., :2], b[..., :2]), torch.maximum(a[..., 2:], b[..., 2:])
    enclose = (erb - elt).clamp(min=0).prod(-1)
    return iou - (enclose - union) / enclose.clamp(min=1e-7)


def pairwise_iou(a, b):
    """IoU of every row of a [N, 4] with every row of b [M, 4], cxcywh -> [N, M]."""
    a, b = box_cxcywh_to_xyxy(a)[:, None], box_cxcywh_to_xyxy(b)[None]
    area_a = (a[..., 2] - a[..., 0]).clamp(min=0) * (a[..., 3] - a[..., 1]).clamp(min=0)
    area_b = (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)
    lt, rb = torch.maximum(a[..., :2], b[..., :2]), torch.minimum(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / (area_a + area_b - inter).clamp(min=1e-7)


def query_losses(s_logits, s_boxes, t_logits, t_boxes, valid, small_boost=1.0, matched=None,
                 iou_weight=False, iou_target=False, point_weight='teacher_score'):
    """Score and box distillation for stacked student layers [L, B, Q, *] against one teacher output
    [B, Q, *]. Both terms weight every point by the teacher's top score (KD-DETR's foreground rebalance,
    so random background points count little), times the small-box factor when small_boost > 1, and are
    divided by the summed weight, at least 1; queries with valid False (teacher box at an invalid anchor)
    get weight 0. matched = (class [B, Q], iou [B, Q]) gives each point's matched ground-truth class (-1
    for none) and the IoU of the teacher's box with that ground truth; with iou_weight a matched point is
    weighted by that IoU instead of the top score, with iou_target its target score for that class is at
    least the IoU (the weights still come from the teacher's own scores).

    point_weight 'difference' (BCKD) weights each class of each point in the score term by |teacher score
    - student score| of that layer (no gradient through it) and the point's box term by the largest of
    those over the classes; 'difference_cls' changes the score term only. The divisor stays the summed
    top-score weight, so a batch the student already agrees on contributes less, as in BCKD."""
    t_prob = torch.sigmoid(t_logits.float())
    s_logits, s_boxes, t_boxes = s_logits.float(), s_boxes.float(), t_boxes.float()
    weight = t_prob.max(-1).values
    if matched is not None and (iou_weight or iou_target):
        m_class, m_iou = matched[0], matched[1].float()
        hit = m_class >= 0
        if iou_weight:
            weight = torch.where(hit, m_iou, weight)
        if iou_target:
            own = F.one_hot(m_class.clamp(min=0), t_prob.shape[-1]).bool() & hit[..., None]
            t_prob = torch.where(own, torch.maximum(t_prob, m_iou[..., None]), t_prob)
    if small_boost > 1:
        side = (t_boxes[..., 2] * t_boxes[..., 3]).clamp(min=0).sqrt()
        factor = (SMALL_SIDE / side.clamp(min=1e-12)).clamp(1.0, float(small_boost))
        weight = weight * torch.nan_to_num(factor, nan=1.0)
    weight = weight * valid
    norm = weight.sum().clamp(min=1.0)
    kl = sigmoid_kl(s_logits, t_prob.expand_as(s_logits))
    box_weight = weight
    if point_weight == 'teacher_score':
        cls = (weight * kl.sum(-1)).sum() / norm
    elif point_weight in ('difference', 'difference_cls'):
        diff = (torch.sigmoid(s_logits.detach()) - t_prob).abs() * valid[..., None]
        cls = (diff * kl).sum() / norm
        if point_weight == 'difference':
            box_weight = diff.amax(-1)
    else:
        raise ValueError(f'unknown point_weight {point_weight}')
    l1 = (s_boxes - t_boxes).abs().sum(-1)
    giou = 1 - paired_giou(s_boxes, t_boxes.expand_as(s_boxes))
    box = (box_weight * (BOX_L1_WEIGHT * l1 + BOX_GIOU_WEIGHT * giou)).sum() / norm
    return cls, box


def floored_vfl(criterion, outputs, targets, indices, num_boxes):
    """RT-DETR's VFL (SetCriterion.loss_labels_vfl in rtdetr_pytorch/src/zoo/rtdetr/rtdetr_criterion.py, line
    for line) with the IoU target of every matched query raised to at least its ground-truth box's floor,
    targets[b]['score_floor'][j], when every target carries one. Returns the loss and, for the log, the
    matched queries' mean IoU, their mean target and the share of them whose target the floor raised."""
    from src.zoo.rtdetr.box_ops import box_cxcywh_to_xyxy as to_xyxy, box_iou
    assert 'pred_boxes' in outputs
    idx = criterion._get_src_permutation_idx(indices)

    src_boxes = outputs['pred_boxes'][idx]
    target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
    ious, _ = box_iou(to_xyxy(src_boxes), to_xyxy(target_boxes))
    ious = torch.diag(ious).detach()
    student_iou = ious
    if all('score_floor' in t for t in targets):
        floor = torch.cat([t['score_floor'][j] for t, (_, j) in zip(targets, indices)]).to(ious)
        ious = torch.maximum(ious, floor)

    src_logits = outputs['pred_logits']
    target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
    target_classes = torch.full(src_logits.shape[:2], criterion.num_classes,
                                dtype=torch.int64, device=src_logits.device)
    target_classes[idx] = target_classes_o
    target = F.one_hot(target_classes, num_classes=criterion.num_classes + 1)[..., :-1]

    target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
    target_score_o[idx] = ious.to(target_score_o.dtype)
    target_score = target_score_o.unsqueeze(-1) * target

    pred_score = F.sigmoid(src_logits).detach()
    weight = criterion.alpha * pred_score.pow(criterion.gamma) * (1 - target) + target_score

    loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')
    loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
    n = len(student_iou)
    stats = {'vfl_iou': round(float(student_iou.float().mean()), 5) if n else None,
             'vfl_target': round(float(ious.float().mean()), 5) if n else None,
             'vfl_raised': round(float((ious > student_iou).float().mean()), 5) if n else None}
    return loss, stats


def gather_rows(values, index):
    """values [B, N, D], index [B, K] -> [B, K, D]."""
    return values.gather(1, index.unsqueeze(-1).expand(-1, -1, values.shape[-1]))


def flatten_levels(maps):
    """Same layout as RTDETRTransformer._get_encoder_input: [B, sum(HW), C], shapes, level starts."""
    flat, shapes, starts = [], [], [0]
    for m in maps:
        _, _, h, w = m.shape
        flat.append(m.flatten(2).permute(0, 2, 1))
        shapes.append([h, w])
        starts.append(starts[-1] + h * w)
    return torch.concat(flat, 1), shapes, starts[:-1]


def gt_point_index(proposals, gt_boxes, k, cap=GT_POINTS_PER_IMAGE):
    """One image's ground-truth points: proposals [N, 4] (inverse sigmoid, non-finite at invalid anchors),
    gt_boxes [M, 4] cxcywh. The k positions whose proposal overlaps each ground-truth box most, rank by rank
    over the boxes (every box's best position before any box's second), each position once, at most cap."""
    if len(gt_boxes) == 0 or k == 0:
        return torch.zeros(0, dtype=torch.long, device=proposals.device)
    finite = torch.isfinite(proposals).all(-1)
    iou = pairwise_iou(torch.sigmoid(proposals.float()), gt_boxes.float().to(proposals.device))
    iou = torch.where(finite[:, None], iou, torch.full_like(iou, -1.0))
    flat = torch.topk(iou, min(k, int(finite.sum())), dim=0).indices.reshape(-1)  # row r: every box's rank r
    unique, inverse = torch.unique(flat, return_inverse=True)
    order = torch.arange(len(flat), device=flat.device)
    first = torch.full((len(unique),), len(flat), dtype=torch.long, device=flat.device)
    first = first.scatter_reduce(0, inverse, order, reduce='amin')
    return unique[first.argsort()][:cap]


def gt_point_batch(proposals, gt, k, pad):
    """[B, K] indices and a [B, K] 0/1 mask of every image's ground-truth points, padded with the valid
    position pad (so the padding decodes to finite values) up to the batch's largest count, at least 1."""
    rows = [gt_point_index(proposals[b], t['boxes'], k) for b, t in enumerate(gt)]
    width = max([1] + [len(r) for r in rows])
    index = torch.full((len(rows), width), pad, dtype=torch.long, device=proposals.device)
    mask = torch.zeros(len(rows), width, device=proposals.device)
    for b, r in enumerate(rows):
        index[b, :len(r)], mask[b, :len(r)] = r, 1.0
    return index, mask


def point_content(memory_out, index, content_rule=None):
    """Query content at distillation points: memory_out at index (detached, as RT-DETR does for its own
    queries), passed through content_rule(content, index) when given (the model's own rule, own_content_rule)."""
    content = gather_rows(memory_out, index).detach()
    return content_rule(content, index) if content_rule is not None else content


def decode_points(dec, memory_out, index, ref_unact, memory, shapes, starts, content_rule=None, content=None):
    """RT-DETR decoder on distillation points: content point_content(memory_out, index, content_rule), or the
    given content instead (student_query_content teacher: the teacher's), initial boxes ref_unact (inverse
    sigmoid). Returns stacked boxes, logits."""
    if content is None:
        content = point_content(memory_out, index, content_rule)
    return dec.decoder(content, ref_unact, memory, shapes, starts, dec.dec_bbox_head, dec.dec_score_head,
                       dec.query_pos_head, attn_mask=None)


def check_static_decoder(dec, key='student_query_content'):
    """`key` static: the model must build its matching queries by a rule own_content_rule repeats, i.e. a
    StaticQueryTransformer (static_query.py) with a rank-paired static_fusion, optionally SQ9's class prior into
    the decoder input, and none of the other options. Returns the number of static vectors."""
    import static_query
    if not isinstance(dec, static_query.StaticQueryTransformer):
        raise ValueError(f'{key} static needs a StaticQueryTransformer (SQ1- or SQ9-style decoder)')
    extras = [name for name, on in (('class_content_target classification_head',
                                     dec.class_content and dec.class_content_target != 'decoder_input'),
                                    ('layer_rank_content', dec.layer_rank_content),
                                    ('train_content_group', dec.train_content_group),
                                    ('num_global_tokens', hasattr(dec.static_query, 'tokens'))) if on]
    if dec.static_fusion not in static_query.RANK_PAIRED or extras:
        raise ValueError(f'{key} static covers a rank-paired static_fusion, with or without the class prior into '
                         f'the decoder input; got {dec.static_fusion} with {extras}')
    return dec.static_query.embed.num_embeddings


def check_static_student(dec):
    return check_static_decoder(dec, 'student_query_content')


def own_content_rule(dec, store):
    """The model's own content rule at distillation points (student_query_content / teacher_query_content
    static), as StaticQueryTransformer._selected_content builds its matching queries: decoder.static_query of
    the encoder content (point i of a set gets S_i), plus with class_content the class prior
    sigmoid(detached encoder class logits at the point) @ E (gated and scaled as the decoder does). store holds
    the model's hooked encoder class logits over every position."""
    def rule(content, index):
        out = dec.static_query(content)
        if dec.class_content:
            scores = gather_rows(store['enc_logits'], index).detach().sigmoid()
            prior = scores @ dec.class_embedding().to(scores.dtype)
            if dec.class_content_gate == 'max_confidence':
                prior = prior * scores.max(-1, keepdim=True).values
            if dec.class_content_alpha != 1.0:
                prior = prior * dec.class_content_alpha
            out = out + prior
        return out
    return rule


class Distiller:
    def __init__(self, spec, state_path=None, *, isolate_teacher_init=False):
        self.spec = check_spec(dict(spec))
        self.isolate_teacher_init = isolate_teacher_init
        self.detector = 'teacher' in spec
        self.feature_weight = float(spec.get('feature_weight', 0))
        self.feature_tau = float(spec.get('feature_tau', 1.0))
        self.logit_weight = float(spec.get('logit_weight', 0))
        self.general_points = int(spec.get('general_points', 0))
        self.small_boost = float(spec.get('small_boost', 1))
        self.gt_points = int(spec.get('gt_points', 0))
        self.iou_weight = bool(spec.get('matched_iou_weight', False))
        self.iou_target = bool(spec.get('matched_iou_target', False))
        self.score_floor = spec.get('score_floor')
        self.point_weight = spec.get('point_weight', POINT_WEIGHTS[0])
        self.student_content = spec.get('student_query_content', STUDENT_CONTENTS[0])
        self.static_slots = None  # student_query_content static: the number of static vectors S
        self.teacher_content = spec.get('teacher_query_content', TEACHER_CONTENTS[0])
        self.teacher_slots = None  # teacher_query_content static: the teacher's number of static vectors
        self.feature_loss = spec.get('feature_loss', FEATURE_LOSSES[0])
        self.feature_levels = spec.get('feature_levels')  # None: every encoder level
        self.feature_norm = spec.get('feature_norm')  # None: the maps as the encoders emit them
        self.feature_outlier_share = float(spec.get('feature_outlier_share', 0))  # 0: CWD over every cell
        self.matcher, self.match_stats, self.floor_stats, self.fgd_stats = None, None, None, None
        self.vfm_spec = spec.get('vfm')
        self.vfm_weight = float(self.vfm_spec['weight']) if self.vfm_spec else 0.0
        self.gam = self.vfm_spec['gam'] if self.vfm_spec else None
        self.gam_history, self.ratios = [], []
        self._grad_total = self._grad_aifi = None
        self.state_path = Path(state_path) if state_path else None
        self.student = self.teacher = self.record = self.vfm = None
        self.s, self.t = {}, {}
        self.steps = 0

    @staticmethod
    def _capture(store, key):
        def hook(module, inputs, output):
            store[key] = output
        return hook

    def _hook(self, model, store):
        dec = model.decoder
        model.encoder.register_forward_hook(self._capture(store, 'feats'))
        dec.enc_output.register_forward_hook(self._capture(store, 'memory_out'))
        dec.enc_score_head.register_forward_hook(self._capture(store, 'enc_logits'))
        dec.enc_bbox_head.register_forward_hook(self._capture(store, 'enc_box'))
        for i, proj in enumerate(dec.input_proj):
            proj.register_forward_hook(self._capture(store, f'proj{i}'))

    def _grad_hook(self, aifi):
        def hook(grad):
            value = grad.detach().abs().sum().float()
            self._grad_total = value if self._grad_total is None else self._grad_total + value
            if aifi:
                self._grad_aifi = value if self._grad_aifi is None else self._grad_aifi + value
        return hook

    def attach(self, student, device):
        """Hook the training model (never its EMA copy) and load the teachers, once."""
        if self.student is student:
            return
        if self.student is not None:
            raise RuntimeError('distillation is attached to a different training model')
        if self.detector:
            self.teacher, self.record = build_teacher(self.spec, device)
            sd, td = student.decoder, self.teacher.decoder
            if sd.num_queries != td.num_queries or sd.hidden_dim != td.hidden_dim:
                raise ValueError('student and teacher need the same number of queries and hidden size')
            if list(sd.feat_strides) != list(td.feat_strides) or sd.num_levels != td.num_levels:
                raise ValueError('student and teacher need the same feature levels')
            widest = max(td.num_queries, self.general_points, GT_POINTS_PER_IMAGE if self.gt_points else 0)
            if self.student_content in ('static', 'teacher'):  # teacher: the student is static too (SQ1-R18)
                self.static_slots = check_static_student(sd)
                if widest > self.static_slots:
                    raise ValueError(f'student_query_content static pairs point i of a set with S_i: {widest} points '
                                     f'in a set, {self.static_slots} static vectors')
            if self.teacher_content == 'static':
                self.teacher_slots = check_static_decoder(td, 'teacher_query_content')
                if widest > self.teacher_slots:
                    raise ValueError(f'teacher_query_content static pairs point i of a set with S_i: {widest} points '
                                     f'in a set, {self.teacher_slots} static vectors')
            self._hook(student, self.s)
            self._hook(self.teacher, self.t)
            line = {**self.record, 'feature_weight': self.feature_weight, 'feature_tau': self.feature_tau,
                    'logit_weight': self.logit_weight, 'general_points': self.general_points}
            if self.small_boost != 1:  # runs without the boost keep the line they have always had
                line['small_boost'] = self.small_boost
            for key, value in (('gt_points', self.gt_points), ('matched_iou_weight', self.iou_weight),
                               ('matched_iou_target', self.iou_target), ('score_floor', self.score_floor),
                               ('point_weight', self.point_weight != POINT_WEIGHTS[0] and self.point_weight),
                               ('feature_loss', self.feature_loss != FEATURE_LOSSES[0] and self.feature_loss),
                               ('feature_levels', self.feature_levels), ('feature_norm', self.feature_norm),
                               ('feature_outlier_share', self.feature_outlier_share),
                               ('student_query_content',
                                self.student_content != STUDENT_CONTENTS[0] and self.student_content),
                               ('teacher_query_content',
                                self.teacher_content != TEACHER_CONTENTS[0] and self.teacher_content)):
                if value:  # likewise only when set
                    line[key] = value
            if self.feature_levels and self.feature_levels[-1] >= len(sd.feat_strides):
                raise ValueError(f'feature_levels {self.feature_levels} beyond the encoder levels '
                                 f'(there are {len(sd.feat_strides)})')
            if self.iou_weight or self.iou_target or self.score_floor:
                from src.zoo.rtdetr.matcher import HungarianMatcher
                self.matcher = HungarianMatcher(MATCH_COSTS, use_focal_loss=True, alpha=MATCH_ALPHA, gamma=MATCH_GAMMA)
            print('DISTILL_TEACHER', json.dumps(line), flush=True)
        if self.vfm_spec:
            projector = getattr(student.encoder, PROJECTOR, None)
            if projector is None:
                raise RuntimeError('the model was built without the DSI projector (distill.attach_projector)')
            self.vfm = VFMTeacher(self.vfm_spec, stride=student.encoder.feat_strides[-1]).to(device)
            if projector.out_features != self.vfm.dim:
                raise ValueError(f'projector width {projector.out_features} != teacher width {self.vfm.dim}')
            if list(student.encoder.use_encoder_idx) != [len(student.encoder.in_channels) - 1]:
                raise ValueError('DSI aligns the AIFI output of the last level (use_encoder_idx [2])')
            student.encoder.encoder[-1].register_forward_hook(self._capture(self.s, 'aifi'))
            if self.gam and self.state_path and self.state_path.is_file():  # resumed run: keep the adapted weight
                state = json.loads(self.state_path.read_text())
                self.vfm_weight, self.gam_history = float(state['weight']), list(state['history'])
                print('DISTILL_GAM_RESUME', json.dumps({'weight': self.vfm_weight, 'epochs': len(self.gam_history)}),
                      flush=True)
            if self.gam:
                for name, param in student.named_parameters():
                    if param.requires_grad:
                        param.register_hook(self._grad_hook(name.startswith(AIFI_PREFIX)))
            print('DISTILL_VFM', json.dumps({**self.vfm.record, 'weight': self.vfm_weight, 'gam': self.gam}),
                  flush=True)
        self.student = student

    def _close_step(self):
        """Gradient share of AIFI for the backward pass that just finished (GAM)."""
        if self._grad_total is not None:
            total = float(self._grad_total)
            aifi = float(self._grad_aifi) if self._grad_aifi is not None else 0.0
            if total > 0 and torch.isfinite(torch.tensor([total, aifi])).all():
                self.ratios.append(aifi / total)
        self._grad_total = self._grad_aifi = None

    def epoch_end(self):
        """GAM: adapt the DSI weight from this epoch's mean AIFI gradient share (called before validation)."""
        if not (self.gam and self.student is not None):
            return
        self._close_step()
        if not self.ratios:
            return  # nothing trained since the last call (e.g. a resumed pending validation)
        percent = 100.0 * sum(self.ratios) / len(self.ratios)
        new, reason = gam_update(self.vfm_weight, percent, float(self.gam['rho']), float(self.gam['delta']))
        row = {'epoch': len(self.gam_history) + 1, 'steps': len(self.ratios), 'aifi_grad_percent': percent,
               'weight_before': self.vfm_weight, 'weight_after': new, 'reason': reason}
        self.gam_history.append(row)
        self.vfm_weight, self.ratios = new, []
        print('DISTILL_GAM', json.dumps(row), flush=True)
        if self.state_path:
            tmp = self.state_path.with_suffix('.tmp')
            tmp.write_text(json.dumps({'weight': new, 'gam': self.gam, 'history': self.gam_history}, indent=2))
            tmp.replace(self.state_path)

    def teacher_targets(self, images, gt=None):
        """Run the frozen teacher; returns its encoder maps and, for query distillation or a score floor,
        its selected positions, initial boxes and final/encoder outputs at those positions (and at general
        points and the ground-truth points of gt, the batch's targets)."""
        decode = bool(self.logit_weight or self.score_floor)
        with torch.no_grad():
            if decode:
                out = self.teacher(images)
            else:  # feature distillation only needs the teacher's encoder
                self.teacher.encoder(self.teacher.backbone(images))
            t = self.t
            targets = {'t_feats': [f.detach() for f in t['feats']]}
            if decode:
                dec = self.teacher.decoder
                enc_logits = t['enc_logits']
                _, topk = torch.topk(enc_logits.max(-1).values, dec.num_queries, dim=1)
                anchors = dec.anchors.to(enc_logits.device)
                proposals = t['enc_box'] + anchors
                ref_unact = gather_rows(proposals, topk)
                targets.update(topk=topk, ref_unact=ref_unact, valid=torch.isfinite(ref_unact).all(-1).float(),
                               t_logits=out['pred_logits'].detach(), t_boxes=out['pred_boxes'].detach(),
                               t_enc_logits=gather_rows(enc_logits, topk), t_enc_boxes=torch.sigmoid(ref_unact))
                if self.general_points or self.gt_points:
                    memory, shapes, starts = flatten_levels([t[f'proj{i}'] for i in range(dec.num_levels)])
                    usable = torch.isfinite(anchors).all(-1).float().reshape(1, -1)
                rule = own_content_rule(dec, t) if self.teacher_content == 'static' else None
                share = self.student_content == 'teacher'
                if share:  # the content the teacher's own forward used at its top-k (point i: S_i)
                    targets['t_content'] = point_content(t['memory_out'], topk, rule)
                if self.general_points:
                    gidx = torch.multinomial(usable.repeat(len(images), 1), self.general_points, replacement=False)
                    g_ref = gather_rows(proposals, gidx)
                    g_content = point_content(t['memory_out'], gidx, rule)
                    boxes, logits = decode_points(dec, None, gidx, g_ref, memory, shapes, starts, content=g_content)
                    targets.update(gidx=gidx, g_ref_unact=g_ref, g_valid=torch.isfinite(g_ref).all(-1).float(),
                                   g_t_logits=logits[-1], g_t_boxes=boxes[-1],
                                   g_t_enc_logits=gather_rows(enc_logits, gidx), g_t_enc_boxes=torch.sigmoid(g_ref))
                    if share:
                        targets['g_t_content'] = g_content
                if self.gt_points:
                    if gt is None:
                        raise ValueError('gt_points need the batch targets')
                    oidx, present = gt_point_batch(proposals, gt, self.gt_points, int(usable[0].argmax()))
                    o_ref = gather_rows(proposals, oidx)
                    o_content = point_content(t['memory_out'], oidx, rule)
                    boxes, logits = decode_points(dec, None, oidx, o_ref, memory, shapes, starts, content=o_content)
                    if share:
                        targets['o_t_content'] = o_content
                    targets.update(oidx=oidx, o_ref_unact=o_ref,
                                   o_valid=present * torch.isfinite(o_ref).all(-1).float(),
                                   o_t_logits=logits[-1], o_t_boxes=boxes[-1],
                                   o_t_enc_logits=gather_rows(enc_logits, oidx), o_t_enc_boxes=torch.sigmoid(o_ref))
        t.clear()
        return targets

    def _student_pass(self, memory, shapes, starts, index, ref_unact, content=None):
        """The student's decoder at one point set; content (student_query_content teacher) is the teacher's
        content at those points, used in place of the student's own."""
        dec, s = self.student.decoder, self.s
        rule = None
        if self.student_content == 'teacher' and content is None:
            raise ValueError("student_query_content teacher needs the teacher's content at every point set")
        if self.student_content == 'static':
            if index.shape[1] > self.static_slots:  # attach() bounds every set; this guards the shapes
                raise ValueError(f'{index.shape[1]} points in a set, {self.static_slots} static vectors')
            rule = own_content_rule(dec, s)
        boxes, logits = decode_points(dec, s['memory_out'], index, ref_unact, memory, shapes, starts, rule,
                                      content=content)
        anchors, _ = dec._generate_anchors(shapes, device=memory.device)
        return {'s_logits': logits, 's_boxes': boxes, 's_enc_logits': gather_rows(s['enc_logits'], index),
                's_enc_boxes': torch.sigmoid(gather_rows(s['enc_box'] + anchors, index))}

    def student_queries(self, kd):
        """Extra student decoder passes on the teacher's distillation points (specific, general, then
        ground-truth points)."""
        s = self.s
        memory, shapes, starts = flatten_levels([s[f'proj{i}'] for i in range(len(s['feats']))])
        out = self._student_pass(memory, shapes, starts, kd['topk'], kd['ref_unact'], kd.get('t_content'))
        for index, ref, content in (('gidx', 'g_ref_unact', 'g_t_content'), ('oidx', 'o_ref_unact', 'o_t_content')):
            if index in kd:
                g = self._student_pass(memory, shapes, starts, kd[index], kd[ref], kd.get(content))
                out = {k: torch.concat([out[k], g[k]], dim=2 if k in ('s_logits', 's_boxes') else 1) for k in out}
        return out

    def forward(self, model, images, targets):
        """Training forward of the student plus everything the distillation losses need (under the
        trainer's autocast); the extra tensors travel in outputs['kd']."""
        # A new PA18 worker rebuilds the frozen teacher even after restoring the student's RNG.
        # Isolate that one-time allocation so DN and the KD point draws continue at the saved state.
        if self.isolate_teacher_init and self.student is None:
            with torch.random.fork_rng(devices=[images.device] if images.is_cuda else []):
                self.attach(model, images.device)
        else:
            self.attach(model, images.device)
        self._close_step()
        outputs = model(images, targets)
        kd = {}
        if self.detector:
            kd.update(self.teacher_targets(images, targets))
            kd['s_feats'] = list(self.s['feats'])
            if self.matcher is not None or self.feature_loss == 'fgd':
                kd['gt'] = [{'labels': t['labels'], 'boxes': t['boxes']} for t in targets]
            if self.logit_weight:
                kd.update(self.student_queries(kd))
        if self.vfm is not None:
            kd['vfm'] = self.vfm(images)
            kd['s_aifi'] = self.s['aifi']
        self.s.clear()
        outputs['kd'] = kd
        return outputs

    @torch.no_grad()
    def _pairs(self, t_logits, t_boxes, valid, gt):
        """Hungarian matching (A6's costs) of the teacher's final predictions [B, Q] with the ground truth;
        points at invalid anchors take no part. Returns the float targets and, per image, the matched
        (point, box) index pairs."""
        t_logits, t_boxes = t_logits.float(), t_boxes.float()
        off = (valid <= 0)[..., None]
        logits = torch.where(off, torch.full_like(t_logits, -30.0), torch.nan_to_num(t_logits))
        far = t_boxes.new_tensor([2.0, 2.0, 1e-3, 1e-3]).expand_as(t_boxes)
        boxes = torch.where(off, far, torch.nan_to_num(t_boxes).clamp(0.0, 1.0))
        targets = [{'labels': g['labels'].to(valid.device), 'boxes': g['boxes'].float().to(valid.device)} for g in gt]
        pairs = []
        for b, (i, j) in enumerate(self.matcher({'pred_logits': logits, 'pred_boxes': boxes}, targets)):
            i, j = i.to(valid.device), j.to(valid.device)
            keep = valid[b, i] > 0
            pairs.append((i[keep], j[keep]))
        return targets, pairs

    @torch.no_grad()
    def match(self, t_logits, t_boxes, t_enc_boxes, valid, gt):
        """One-to-one matching of the teacher's final predictions at all distillation points [B, Q] with the
        ground truth (points at invalid anchors take no part). Returns (class, IoU of the teacher's final
        box) for the decoder term and (class, IoU of its encoder box) for the encoder-head term; class is
        -1 and IoU 0 at unmatched points."""
        t_logits, t_boxes, t_enc_boxes = t_logits.float(), t_boxes.float(), t_enc_boxes.float()
        targets, pairs = self._pairs(t_logits, t_boxes, valid, gt)
        cls = torch.full(valid.shape, -1, dtype=torch.long, device=valid.device)
        dec_iou, enc_iou = torch.zeros_like(valid, dtype=torch.float32), torch.zeros_like(valid, dtype=torch.float32)
        for b, (i, j) in enumerate(pairs):
            if len(i) == 0:
                continue
            gt_boxes = targets[b]['boxes'][j]
            cls[b, i] = targets[b]['labels'][j]
            dec_iou[b, i] = pairwise_iou(t_boxes[b, i], gt_boxes).diagonal()
            enc_iou[b, i] = pairwise_iou(t_enc_boxes[b, i], gt_boxes).diagonal()
        hit = cls >= 0
        count = int(hit.sum())
        top = torch.sigmoid(t_logits).max(-1).values
        self.match_stats = {'matched': count,
                            'matched_iou': round(float(dec_iou[hit].mean()), 5) if count else None,
                            'matched_score': round(float(top[hit].mean()), 5) if count else None}
        return (cls, dec_iou), (cls, enc_iou)

    @torch.no_grad()
    def floors(self, kd):
        """score_floor: one floor per ground-truth box of every image, from the teacher's final predictions
        on its 300 queries matched one to one with the ground truth: the IoU of the matched teacher box
        with the box (teacher_iou) or the teacher's score for the box's class there (teacher_score); 0 for
        a box left unmatched."""
        t_logits, t_boxes, valid = kd['t_logits'].float(), kd['t_boxes'].float(), kd['valid']
        targets, pairs = self._pairs(t_logits, t_boxes, valid, kd['gt'])
        floors = []
        for b, (i, j) in enumerate(pairs):
            floor = torch.zeros(len(targets[b]['labels']), device=valid.device)
            if len(i):
                if self.score_floor == 'teacher_iou':
                    floor[j] = pairwise_iou(t_boxes[b, i], targets[b]['boxes'][j]).diagonal()
                else:
                    floor[j] = torch.sigmoid(t_logits[b, i, targets[b]['labels'][j]])
            floors.append(floor)
        every = torch.cat(floors)
        self.floor_stats = {'floor_boxes': len(every),
                            'floor_mean': round(float(every.mean()), 5) if len(every) else None}
        return floors

    def install_floor(self, criterion):
        """score_floor: the criterion's VFL becomes floored_vfl (targets without a floor keep RT-DETR's
        own VFL), once; the final decoder layer's statistics go to the log."""
        if getattr(criterion, 'score_floor_by', None) is self:
            return
        if 'vfl' not in criterion.losses:
            raise ValueError(f'score_floor floors the VFL target; the criterion computes {list(criterion.losses)}')

        def loss_labels_vfl(outputs, targets, indices, num_boxes, log=True):
            loss, stats = floored_vfl(criterion, outputs, targets, indices, num_boxes)
            if self.floor_stats is not None and 'vfl_iou' not in self.floor_stats:
                self.floor_stats.update(stats)  # the criterion's first VFL call is the final decoder layer
            return {'loss_vfl': loss}
        criterion.loss_labels_vfl = loss_labels_vfl
        criterion.score_floor_by = self

    def losses(self, kd):
        """Weighted distillation losses (fp32), added to the detection losses the trainer sums."""
        device = next(iter(self.student.parameters())).device
        with torch.autocast(device_type=device.type, enabled=False):
            out = {}
            if self.feature_weight:
                pairs = list(zip(kd['s_feats'], kd['t_feats']))
                if self.feature_levels:
                    pairs = [pairs[i] for i in self.feature_levels]
                for s, t in pairs:
                    if s.shape != t.shape:
                        raise ValueError(f'student map {tuple(s.shape)} != teacher map {tuple(t.shape)}')
                if self.feature_norm == 'standardize':
                    pairs = [(pkd_norm(s), pkd_norm(t)) for s, t in pairs]
                if self.feature_loss == 'cwd':
                    out['loss_kd_feat'] = self.feature_weight * sum(cwd_loss(s, t, self.feature_tau,
                                                                             self.feature_outlier_share)
                                                                    for s, t in pairs)
                elif self.feature_loss == 'pkd':
                    out['loss_kd_feat'] = self.feature_weight * sum(pkd_loss(s, t) for s, t in pairs)
                else:
                    parts = []
                    for s, t in pairs:
                        masks = [fgd_masks(g['boxes'].to(s.device), *s.shape[-2:]) for g in kd['gt']]
                        fg, bg = (torch.stack([m[k] for m in masks]) for k in (0, 1))
                        parts.append(fgd_loss(s, t, fg, bg, self.feature_tau))
                    fg_loss, bg_loss, att = (sum(p[k] for p in parts) for k in range(3))
                    fgd = FGD_ALPHA * fg_loss + FGD_BETA * bg_loss + FGD_GAMMA * att
                    out['loss_kd_feat'] = self.feature_weight * fgd
                    t0 = pairs[0][1]  # the first chosen level, stride 8 unless feature_levels skips it
                    top = fgd_attention(t0.detach().float(), self.feature_tau)[0].flatten(1).amax(1)
                    self.fgd_stats = {'fgd_fg': round(float(fg_loss.detach()), 5),
                                      'fgd_bg': round(float(bg_loss.detach()), 5),
                                      'fgd_att': round(float(att.detach()), 5),
                                      'fgd_top_cell': round(float((top / t0[0, 0].numel()).mean()), 5)}
            if self.logit_weight:
                t_logits, t_boxes, valid = kd['t_logits'], kd['t_boxes'], kd['valid']
                t_enc_logits, t_enc_boxes = kd['t_enc_logits'], kd['t_enc_boxes']
                for p in ('g_', 'o_'):
                    if f'{p}t_logits' in kd:
                        t_logits = torch.concat([t_logits, kd[f'{p}t_logits']], 1)
                        t_boxes = torch.concat([t_boxes, kd[f'{p}t_boxes']], 1)
                        valid = torch.concat([valid, kd[f'{p}valid']], 1)
                        t_enc_logits = torch.concat([t_enc_logits, kd[f'{p}t_enc_logits']], 1)
                        t_enc_boxes = torch.concat([t_enc_boxes, kd[f'{p}t_enc_boxes']], 1)
                dec_match = enc_match = None
                if self.iou_weight or self.iou_target:  # a score_floor alone needs no matching of the points
                    dec_match, enc_match = self.match(t_logits, t_boxes, t_enc_boxes, valid, kd['gt'])
                options = dict(small_boost=self.small_boost, iou_weight=self.iou_weight, iou_target=self.iou_target,
                               point_weight=self.point_weight)
                dec_cls, dec_box = query_losses(kd['s_logits'], kd['s_boxes'], t_logits, t_boxes, valid,
                                                matched=dec_match, **options)
                enc_cls, enc_box = query_losses(kd['s_enc_logits'][None], kd['s_enc_boxes'][None],
                                                t_enc_logits, t_enc_boxes, valid, matched=enc_match, **options)
                out['loss_kd_cls'] = self.logit_weight * (dec_cls + enc_cls)
                out['loss_kd_box'] = self.logit_weight * (dec_box + enc_box)
            if 'vfm' in kd:
                projector = getattr(self.student.encoder, PROJECTOR)
                projected = projector(kd['s_aifi'].float())
                out['loss_kd_dsi'] = self.vfm_weight * dsi_loss(projected, kd['vfm'])
        self.steps += 1
        if self.steps % LOG_EVERY == 1:
            row = {k: round(float(v.detach()), 5) for k, v in out.items()}
            if 'vfm' in kd:
                row['dsi_weight'] = round(self.vfm_weight, 5)
            if self.match_stats is not None:  # this batch's matched points: count, mean IoU, mean teacher top score
                row.update(self.match_stats)
            if self.floor_stats is not None:  # boxes, mean floor; final layer's matched queries: IoU, target, raised
                row.update(self.floor_stats)
            if self.fgd_stats is not None:  # this batch's FGD foreground, background and attention losses, unweighted
                row.update(self.fgd_stats)
            print('DISTILL', self.steps, json.dumps(row), flush=True)
        return out

    def wrap_forward(self, base_forward):
        def forward(name, model, images, targets, args, training):
            if name == 'rtdetr' and training:
                return self.forward(model, images, targets), None
            return base_forward(name, model, images, targets, args, training)
        return forward

    def wrap_loss(self, base_loss_for):
        def loss_for(name, criterion, outputs, targets, extra):
            kd = outputs.pop('kd', None) if isinstance(outputs, dict) else None
            if kd is not None and self.score_floor:
                self.install_floor(criterion)
                targets = [{**t, 'score_floor': f} for t, f in zip(targets, self.floors(kd))]
            losses = base_loss_for(name, criterion, outputs, targets, extra)
            if kd is not None:
                losses = {**losses, **self.losses(kd)}
            return losses
        return loss_for
