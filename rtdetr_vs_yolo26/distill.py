"""Knowledge distillation from a trained RT-DETR teacher into a smaller RT-DETR student.

Entries in experiments.yaml with a `distill` block (DF18, DQ18, DFQ18, DFQ18K) train an RT-DETR-R18 student
with the R18A recipe and add, on every training step, losses that pull it towards a frozen RT-DETR-R50
teacher (A6 or V3K, seed 42 best EMA) run on the same augmented batch:

* feature distillation (`feature_weight` > 0): channel-wise distillation (CWD, Shu et al., ICCV 2021)
  between the student's and the teacher's HybridEncoder outputs. Both encoders emit 256 channels at
  strides 8/16/32, so the maps are compared directly, without an adapter. For every channel the spatial
  softmax of teacher/tau is the target for the student's (KL, times tau^2), averaged over images and
  channels and summed over the three levels.
* query distillation (`logit_weight` > 0): the consistent-distillation-point idea of KD-DETR
  (Wang et al., CVPR 2024) in RT-DETR form. The teacher's 300 selected encoder positions are valid indices
  into the student's memory, because both have the same feature-map sizes, so the student decoder runs a
  second time on queries taken from its own memory at those positions, starting from the teacher's initial
  boxes. Every student decoder layer is then pulled towards the teacher's final-layer scores (Bernoulli KL
  of the sigmoid scores, all six classes) and boxes (5 L1 + 2 GIoU, weighted by the teacher's top score);
  the student's encoder head at the same positions is pulled towards the teacher's encoder head the same
  way. Both terms are normalised by the summed top score of the teacher's queries, which plays the role
  of the number of boxes in the detection losses.

The teacher is attached lazily on the first training forward, after the trainer has copied the model into
its EMA, so evaluation, EMA, checkpoints and exported weights only ever contain the student.
"""
import json

import torch
import torch.nn.functional as F

import common

SPEC_KEYS = {'teacher', 'teacher_native_config', 'teacher_weights', 'teacher_weights_sha256',
             'feature_weight', 'feature_tau', 'logit_weight'}
BOX_L1_WEIGHT = 5.0    # same weights as the detection loss (loss_bbox 5, loss_giou 2)
BOX_GIOU_WEIGHT = 2.0
LOG_EVERY = 50


def check_spec(spec):
    keys = set(spec)
    if keys != SPEC_KEYS:
        raise ValueError(f'distill block keys {sorted(keys)} != {sorted(SPEC_KEYS)}')
    fw, lw, tau = float(spec['feature_weight']), float(spec['logit_weight']), float(spec['feature_tau'])
    if fw < 0 or lw < 0 or not (fw or lw):
        raise ValueError('distill needs a nonnegative feature_weight and logit_weight, at least one positive')
    if tau <= 0:
        raise ValueError('feature_tau must be positive')
    return spec


def verify_teacher(spec):
    """Teacher checkpoint path, checked against the SHA256 pinned in experiments.yaml."""
    path = common.resolve(spec['teacher_weights'])
    if not path.is_file():
        raise SystemExit(f'Missing teacher checkpoint {path} ({spec["teacher"]} seed 42 best)')
    digest = common.sha256(path)
    if digest != spec['teacher_weights_sha256']:
        raise SystemExit(f'{path} sha256 {digest} != pinned {spec["teacher_weights_sha256"]}')
    return path, digest


def build_teacher(spec, device):
    """The teacher from its native config with the checkpoint's EMA weights (the evaluated ones), frozen.

    rtdetr_pytorch's YAMLConfig merges every config into one module-level dict; that dict is restored
    afterwards so the student's settings stay what the trainer built them from."""
    from src.core import YAMLConfig
    from src.core import yaml_utils

    path, digest = verify_teacher(spec)

    def copy_dicts(value):
        return {k: copy_dicts(v) for k, v in value.items()} if isinstance(value, dict) else value
    saved = copy_dicts(yaml_utils.GLOBAL_CONFIG)
    try:
        teacher = YAMLConfig(str(common.repo_path(spec['teacher_native_config']))).model
    finally:
        yaml_utils.GLOBAL_CONFIG.clear()
        yaml_utils.GLOBAL_CONFIG.update(saved)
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


def cwd_loss(student, teacher, tau):
    """Channel-wise distillation for one level: [B, C, H, W] maps, mean over images and channels."""
    b, c, h, w = student.shape
    s = student.float().reshape(b * c, h * w) / tau
    t = teacher.float().reshape(b * c, h * w) / tau
    p = F.softmax(t, dim=1)
    return (p * (F.log_softmax(t, dim=1) - F.log_softmax(s, dim=1))).sum(1).mean() * tau ** 2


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


def query_losses(s_logits, s_boxes, t_logits, t_boxes, valid):
    """Score and box distillation for stacked student layers [L, B, Q, *] against one teacher output
    [B, Q, *]; queries with valid False (teacher box at an invalid anchor) are ignored."""
    t_prob = torch.sigmoid(t_logits.float())
    weight = t_prob.max(-1).values * valid
    norm = weight.sum().clamp(min=1.0)
    s_logits, s_boxes, t_boxes = s_logits.float(), s_boxes.float(), t_boxes.float()
    cls = (sigmoid_kl(s_logits, t_prob.expand_as(s_logits)).sum(-1) * valid).sum() / norm
    l1 = (s_boxes - t_boxes).abs().sum(-1)
    giou = 1 - paired_giou(s_boxes, t_boxes.expand_as(s_boxes))
    box = (weight * (BOX_L1_WEIGHT * l1 + BOX_GIOU_WEIGHT * giou)).sum() / norm
    return cls, box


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


class Distiller:
    def __init__(self, spec):
        self.spec = check_spec(dict(spec))
        self.feature_weight = float(spec['feature_weight'])
        self.feature_tau = float(spec['feature_tau'])
        self.logit_weight = float(spec['logit_weight'])
        self.student = self.teacher = self.record = None
        self.s, self.t = {}, {}
        self.steps = 0

    @staticmethod
    def _capture(store, key):
        def hook(module, inputs, output):
            store[key] = output
        return hook

    def _hook(self, model, store, with_projections):
        dec = model.decoder
        model.encoder.register_forward_hook(self._capture(store, 'feats'))
        dec.enc_output.register_forward_hook(self._capture(store, 'memory_out'))
        dec.enc_score_head.register_forward_hook(self._capture(store, 'enc_logits'))
        dec.enc_bbox_head.register_forward_hook(self._capture(store, 'enc_box'))
        if with_projections:
            for i, proj in enumerate(dec.input_proj):
                proj.register_forward_hook(self._capture(store, f'proj{i}'))

    def attach(self, student, device):
        """Hook the training model (never its EMA copy) and load the teacher, once."""
        if self.student is student:
            return
        if self.student is not None:
            raise RuntimeError('distillation is attached to a different training model')
        self.teacher, self.record = build_teacher(self.spec, device)
        sd, td = student.decoder, self.teacher.decoder
        if sd.num_queries != td.num_queries or sd.hidden_dim != td.hidden_dim:
            raise ValueError('student and teacher need the same number of queries and hidden size')
        if list(sd.feat_strides) != list(td.feat_strides) or sd.num_levels != td.num_levels:
            raise ValueError('student and teacher need the same feature levels')
        self._hook(student, self.s, with_projections=True)
        self._hook(self.teacher, self.t, with_projections=False)
        self.student = student
        print('DISTILL_TEACHER', json.dumps({**self.record, 'feature_weight': self.feature_weight,
                                             'feature_tau': self.feature_tau, 'logit_weight': self.logit_weight}),
              flush=True)

    def teacher_targets(self, images):
        """Run the frozen teacher; returns its encoder maps and, for query distillation, its selected
        positions, initial boxes and final/encoder outputs at those positions."""
        with torch.no_grad():
            if self.logit_weight:
                out = self.teacher(images)
            else:  # feature distillation only needs the teacher's encoder
                self.teacher.encoder(self.teacher.backbone(images))
        t = self.t
        targets = {'t_feats': [f.detach() for f in t['feats']]}
        if self.logit_weight:
            dec = self.teacher.decoder
            enc_logits = t['enc_logits']
            _, topk = torch.topk(enc_logits.max(-1).values, dec.num_queries, dim=1)
            anchors = dec.anchors.to(enc_logits.device)
            ref_unact = gather_rows(t['enc_box'] + anchors, topk)
            targets.update(topk=topk, ref_unact=ref_unact, valid=torch.isfinite(ref_unact).all(-1).float(),
                           t_logits=out['pred_logits'].detach(), t_boxes=out['pred_boxes'].detach(),
                           t_enc_logits=gather_rows(enc_logits, topk), t_enc_boxes=torch.sigmoid(ref_unact))
        t.clear()
        return targets

    def student_queries(self, kd):
        """Second student decoder pass on the teacher's positions and initial boxes."""
        dec, s = self.student.decoder, self.s
        projections = [s[f'proj{i}'] for i in range(len(s['feats']))]
        memory, shapes, starts = flatten_levels(projections)
        topk, ref_unact = kd['topk'], kd['ref_unact']
        content = gather_rows(s['memory_out'], topk).detach()  # RT-DETR detaches the query content too
        boxes, logits = dec.decoder(content, ref_unact, memory, shapes, starts, dec.dec_bbox_head,
                                    dec.dec_score_head, dec.query_pos_head, attn_mask=None)
        anchors, _ = dec._generate_anchors(shapes, device=memory.device)
        enc_logits = gather_rows(s['enc_logits'], topk)
        enc_boxes = torch.sigmoid(gather_rows(s['enc_box'] + anchors, topk))
        return {'s_logits': logits, 's_boxes': boxes, 's_enc_logits': enc_logits, 's_enc_boxes': enc_boxes}

    def forward(self, model, images, targets):
        """Training forward of the student plus everything the distillation losses need (under the
        trainer's autocast); the extra tensors travel in outputs['kd']."""
        self.attach(model, images.device)
        outputs = model(images, targets)
        kd = self.teacher_targets(images)
        kd['s_feats'] = list(self.s['feats'])
        if self.logit_weight:
            kd.update(self.student_queries(kd))
        self.s.clear()
        outputs['kd'] = kd
        return outputs

    def losses(self, kd):
        """Weighted distillation losses (fp32), added to the detection losses the trainer sums."""
        with torch.autocast(device_type=kd['s_feats'][0].device.type, enabled=False):
            out = {}
            if self.feature_weight:
                pairs = list(zip(kd['s_feats'], kd['t_feats']))
                for s, t in pairs:
                    if s.shape != t.shape:
                        raise ValueError(f'student map {tuple(s.shape)} != teacher map {tuple(t.shape)}')
                out['loss_kd_feat'] = self.feature_weight * sum(cwd_loss(s, t, self.feature_tau) for s, t in pairs)
            if self.logit_weight:
                valid = kd['valid']
                dec_cls, dec_box = query_losses(kd['s_logits'], kd['s_boxes'], kd['t_logits'], kd['t_boxes'], valid)
                enc_cls, enc_box = query_losses(kd['s_enc_logits'][None], kd['s_enc_boxes'][None],
                                                kd['t_enc_logits'], kd['t_enc_boxes'], valid)
                out['loss_kd_cls'] = self.logit_weight * (dec_cls + enc_cls)
                out['loss_kd_box'] = self.logit_weight * (dec_box + enc_box)
        self.steps += 1
        if self.steps % LOG_EVERY == 1:
            print('DISTILL', self.steps, json.dumps({k: round(float(v.detach()), 5) for k, v in out.items()}),
                  flush=True)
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
            losses = base_loss_for(name, criterion, outputs, targets, extra)
            if kd is not None:
                losses = {**losses, **self.losses(kd)}
            return losses
        return loss_for
