"""Static (DETR-style) queries combined with RT-DETR's selected queries (SQ1-SQ10 and the SQ9 ablations).

RT-DETR picks the 300 encoder positions with the highest class score; the encoder box at each position becomes
the query's reference box and the encoder feature there its content (`d`, detached, see
RTDETRTransformer._get_decoder_input). DETR instead learns a fixed set of content queries shared by every image.
This decoder keeps RT-DETR's selection and reference boxes and adds learned static vectors in two places.

1. Input content of the 300 matching queries (`static_fusion`), with a learned static bank S
   (`static_query.embed`, xavier-initialised like the upstream tgt_embed):

  none             SQ6, SQ7  c = d                                 (A6's content)
  replace          SQ1  c = S_i                                   (upstream learnt_init_query, DINO's mixed query
                                                                    selection)
  add              SQ2  c = d + S_i
  concat_linear    SQ3  c = W [S_i ; d] + b                        W starts as [0 | I], b as 0, so c = d at step 0
  concat_gate      SQ4  g = sigmoid(W_g [S_i ; d] + b_g), c = d + g * S_i
  cross_attn_gate  SQ5  r = MHA(query d, keys and values S), g = sigmoid(W_g [d ; r] + b_g), c = d + g * r

   `static_layer_scale` (SQ4Z, SQ5Z) multiplies the added branch by a learned per-channel gamma that starts at the
   given value (LayerScale, as in CaiT and ResMLP): c = d + gamma * g * S_i. With gamma = 0 the model starts exactly
   as A6, which SQ4 and SQ5 do not (their gate starts near 0.5).

2. Global tokens in every decoder layer (`num_global_tokens`, `global_image_token`; SQ6, SQ7): K learned vectors
   (`static_query.tokens`, xavier) are appended to the keys and values of the self-attention in each of the six
   decoder layers. They are not queries: they are not updated, have no reference box, take no part in the
   deformable cross-attention, matching, losses or post-processing, and every query (denoising ones included; the
   tokens carry nothing about the targets) may attend to them. With `global_image_token` one more token,
   Linear(mean of the encoder memory over all positions and levels), gives each image's overall context; this
   path is not detached, so it also trains the encoder. The same tokens serve all six layers, each through its own
   attention projections. Unlike part 1, the tokens enter every layer, not only the decoder input.

3. On top of static content (SQ8-SQ10, all built on SQ1's `static_fusion: replace`; SQ1 is the only fusion of
   #112 that left A6's seed range, the ones that keep d did not):

  train_content_group  SQ8   Training only. A second group of num_queries queries with A6's content d (detached)
                             and the same reference boxes runs through the same decoder and heads. Each group
                             sees only itself in self-attention (the denoising queries see the static group only,
                             as in SQ1) and is matched to the targets on its own in every layer (Group DETR's
                             separate matching; here the groups differ in content, not in initialisation). The
                             group's six outputs follow the encoder output in `aux_outputs`, with the main
                             group's loss weights. Inference is SQ1's: same parameters, no extra cost.
  class_content        SQ9   c = c + sigmoid(encoder class logits at the selected position) @ E, E the first
                             num_classes rows of `denoising_class_embed`, the content of the denoising queries.
                             The encoder's class judgement reaches the query as a low-dimensional prior instead
                             of the 256-d feature; the scores are detached, no new parameters.
  layer_rank_content   SQ10  Before decoder layers 2..L the matching queries are ranked by the previous layer's
                             maximum class score (detached) and R_l[rank] is added to their content
                             (`static_query.rank_embed`, [L - 1, num_queries, C], zeros, so step 0 is SQ1).
                             Rank-DETR's query rank layer (Pu et al., NeurIPS 2023) in additive form, without
                             its concat-MLP or rank-adaptive classification head; SQ1 gives the rank content once,
                             at the decoder input.

4. SQ9's class prior e = alpha * gate * sigmoid(detach(z)) @ E (#124, #127; all need class_content and static_fusion
   replace, and the defaults give SQ9 exactly): class_content_alpha (SQ9-A025, SQ9-A050), class_content_gate
   max_confidence (SQ9-Gate), class_content_target classification_head (SQ9-ClsOnly: e goes to the input of every
   decoder layer's classification head for the matching queries, not to the decoder input) and
   class_content_embed (#127):
     denoising (SQ9)  E = the first num_classes rows of denoising_class_embed, shared with the denoising queries.
     own (SQ9-OwnE)   E = `static_query.class_embed` [num_classes, C], used only by the prior. Drawn from N(0, 1)
                      like the reinitialised denoising embedding, but from its own fixed generator, so the global
                      RNG and every other initial value stay SQ9's.
   class_embedding() returns E for the model and class_prior_trace.py.

S_i is the static entry paired with the i-th selected query. The selection is sorted by score, so in the
rank-paired modes S_i pairs with the score rank, as the upstream tgt_embed and DINO do. cross_attn_gate instead lets
every selected query attend over the whole bank (num_static_queries entries) and so does not tie an entry to a
rank. Denoising queries keep their class-embedding content. The selected content stays detached, as upstream, so
the decoder losses reach S and the fusion layers but not the encoder through this path. Reference boxes,
selection, losses and post-processing are unchanged.

A native config selects it with `RTDETR.decoder: StaticQueryTransformer` and a `StaticQueryTransformer` block
(the RTDETRTransformer keys plus the options above). The COCO checkpoint loads unchanged; only the tensors under
FRESH_PREFIX start from their own initialisation. With the defaults of the later options (no layer scale, no global
tokens, no content group, class content or layer rank content) SQ1-SQ7 build exactly the modules and run exactly
the computation they did before.
"""
import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init

from src.core import register
from src.zoo.rtdetr.denoising import get_contrastive_denoising_training_group
from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer, TransformerDecoderLayer

MODES = ('none', 'replace', 'add', 'concat_linear', 'concat_gate', 'cross_attn_gate')
RANK_PAIRED = ('replace', 'add', 'concat_linear', 'concat_gate')
RESIDUAL = ('add', 'concat_gate', 'cross_attn_gate')
FRESH_PREFIX = 'decoder.static_query.'
CLASS_EMBEDS = ('denoising', 'own')
OWN_CLASS_EMBED_SEED = 20261113  # fixed generator for static_query.class_embed; leaves the global RNG alone
DECODER_NAME = 'StaticQueryTransformer'


class StaticQueryFusion(nn.Module):
    """Content of the selected queries from their encoder content d [B, Q, C] and the static bank, and the global
    tokens of the decoder's self-attention."""

    def __init__(self, mode, num_static, hidden_dim, num_queries, heads=8, layer_scale=None, num_tokens=0,
                 image_token=False, rank_layers=0, class_embed_classes=0):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'static_fusion must be one of {MODES}, got {mode!r}')
        if mode in RANK_PAIRED and num_static != num_queries:
            raise ValueError(f'static_fusion {mode} pairs entry i with selected query i: num_static_queries '
                             f'{num_static} must equal num_queries {num_queries}')
        if layer_scale is not None and mode not in RESIDUAL:
            raise ValueError(f'static_layer_scale scales the added branch of {RESIDUAL}, not {mode}')
        if num_tokens < 0 or (image_token and not num_tokens):
            raise ValueError('global_image_token needs num_global_tokens > 0')
        self.mode = mode
        if mode != 'none':
            self.embed = nn.Embedding(num_static, hidden_dim)
            init.xavier_uniform_(self.embed.weight)
        if mode == 'concat_linear':
            self.proj = nn.Linear(2 * hidden_dim, hidden_dim)
            with torch.no_grad():
                self.proj.weight.zero_()
                self.proj.weight[:, hidden_dim:].copy_(torch.eye(hidden_dim))
                self.proj.bias.zero_()
        if mode in ('concat_gate', 'cross_attn_gate'):
            self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
            init.zeros_(self.gate.bias)
        if mode == 'cross_attn_gate':
            self.attn = nn.MultiheadAttention(hidden_dim, heads, dropout=0.0, batch_first=True)
        if layer_scale is not None:
            self.gamma = nn.Parameter(torch.full((hidden_dim,), float(layer_scale)))
        if num_tokens:
            self.tokens = nn.Parameter(torch.empty(num_tokens, hidden_dim))
            init.xavier_uniform_(self.tokens)
        if image_token:
            self.image_proj = nn.Linear(hidden_dim, hidden_dim)
        if rank_layers:
            self.rank_embed = nn.Parameter(torch.zeros(rank_layers, num_queries, hidden_dim))
        if class_embed_classes:
            # Created last and from its own generator: every tensor above, and everything built after this module,
            # gets the same initial values as without it.
            generator = torch.Generator().manual_seed(OWN_CLASS_EMBED_SEED)
            self.class_embed = nn.Parameter(torch.randn(class_embed_classes, hidden_dim, generator=generator))

    def scaled(self, x):
        return self.gamma * x if hasattr(self, 'gamma') else x

    def forward(self, d):
        if self.mode == 'none':
            return d
        bs, q, _ = d.shape
        s = self.embed.weight.unsqueeze(0).expand(bs, -1, -1)
        if self.mode == 'cross_attn_gate':
            r, _ = self.attn(d, s, s, need_weights=False)
            g = torch.sigmoid(self.gate(torch.cat([d, r], -1)))
            return d + self.scaled(g * r)
        s = s[:, :q]
        if self.mode == 'replace':
            return s
        if self.mode == 'add':
            return d + self.scaled(s)
        if self.mode == 'concat_linear':
            return self.proj(torch.cat([s, d], -1))
        g = torch.sigmoid(self.gate(torch.cat([s, d], -1)))
        return d + self.scaled(g * s)

    def global_tokens(self, memory):
        """[B, K(+1), C] keys and values for the decoder's self-attention, or None without global tokens."""
        if not hasattr(self, 'tokens'):
            return None
        tokens = self.tokens.unsqueeze(0).expand(memory.shape[0], -1, -1)
        if hasattr(self, 'image_proj'):
            tokens = torch.cat([tokens, self.image_proj(memory.mean(1)).unsqueeze(1)], 1)
        return tokens


class GlobalTokenDecoderLayer(TransformerDecoderLayer):
    """TransformerDecoderLayer whose self-attention also sees `global_kv` [B, T, C] as extra keys and values (set by
    StaticQueryTransformer for one forward pass; None gives the upstream layer). Same parameters as upstream."""

    def forward(self, tgt, reference_points, memory, memory_spatial_shapes, memory_level_start_index,
                attn_mask=None, memory_mask=None, query_pos_embed=None):
        kv = getattr(self, 'global_kv', None)
        if kv is None:
            return super().forward(tgt, reference_points, memory, memory_spatial_shapes, memory_level_start_index,
                                   attn_mask, memory_mask, query_pos_embed)
        # self attention over the queries plus the global tokens (keys and values only)
        q = k = self.with_pos_embed(tgt, query_pos_embed)
        kv = kv.to(tgt.dtype)
        if attn_mask is not None:
            attn_mask = F.pad(attn_mask, (0, kv.shape[1]), value=False)  # every query may see every token
        tgt2, _ = self.self_attn(q, torch.cat([k, kv], 1), value=torch.cat([tgt, kv], 1), attn_mask=attn_mask,
                                 need_weights=False)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # cross attention and ffn as upstream
        tgt2 = self.cross_attn(self.with_pos_embed(tgt, query_pos_embed), reference_points, memory,
                               memory_spatial_shapes, memory_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.forward_ffn(tgt)
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt.clamp(min=-65504, max=65504))
        return tgt


class RankContentDecoderLayer(GlobalTokenDecoderLayer):
    """Decoder layer that first passes its input queries through `rank_inject` (set by StaticQueryTransformer for
    one forward pass; None gives the parent layer). Same parameters as upstream."""

    def forward(self, tgt, *args, **kwargs):
        inject = getattr(self, 'rank_inject', None)
        if inject is not None:
            tgt = inject(tgt)
        return super().forward(tgt, *args, **kwargs)


class ClassPriorLinear(nn.Linear):
    """A score head with a per-forward prior on matching queries only.

    Changing the class of the existing Linear preserves parameter names, initialization,
    checkpoint keys and EMA deepcopy. The owner installs/clears context every forward.
    """
    prior = None
    num_dn = 0

    def forward(self, x):
        prior = self.prior
        if prior is None:
            return super().forward(x)
        matching = x[:, self.num_dn:] + prior.to(x.dtype)
        cls_input = torch.cat((x[:, :self.num_dn], matching), 1) if self.num_dn else matching
        return super().forward(cls_input)


@register
class StaticQueryTransformer(RTDETRTransformer):
    __share__ = ['num_classes']

    def __init__(self,
                 num_classes=80,
                 hidden_dim=256,
                 num_queries=300,
                 position_embed_type='sine',
                 feat_channels=[512, 1024, 2048],
                 feat_strides=[8, 16, 32],
                 num_levels=3,
                 num_decoder_points=4,
                 nhead=8,
                 num_decoder_layers=6,
                 dim_feedforward=1024,
                 dropout=0.,
                 activation="relu",
                 num_denoising=100,
                 label_noise_ratio=0.5,
                 box_noise_scale=1.0,
                 learnt_init_query=False,
                 eval_spatial_size=None,
                 eval_idx=-1,
                 eps=1e-2,
                 aux_loss=True,
                 static_fusion='add',
                 num_static_queries=300,
                 static_attn_heads=8,
                 static_layer_scale=None,
                 num_global_tokens=0,
                 global_image_token=False,
                 train_content_group=False,
                 class_content=False,
                 layer_rank_content=False,
                 class_content_alpha=1.0,
                 class_content_gate='none',
                 class_content_target='decoder_input',
                 class_content_embed='denoising'):
        if learnt_init_query:
            raise ValueError('StaticQueryTransformer sets the content itself; use static_fusion: replace instead '
                             'of learnt_init_query')
        super().__init__(num_classes=num_classes, hidden_dim=hidden_dim, num_queries=num_queries,
                         position_embed_type=position_embed_type, feat_channels=list(feat_channels),
                         feat_strides=list(feat_strides), num_levels=num_levels,
                         num_decoder_points=num_decoder_points, nhead=nhead, num_decoder_layers=num_decoder_layers,
                         dim_feedforward=dim_feedforward, dropout=dropout, activation=activation,
                         num_denoising=num_denoising, label_noise_ratio=label_noise_ratio,
                         box_noise_scale=box_noise_scale, learnt_init_query=False,
                         eval_spatial_size=eval_spatial_size, eval_idx=eval_idx, eps=eps, aux_loss=aux_loss)
        if train_content_group and static_fusion == 'none':
            raise ValueError('train_content_group adds a group with content d; with static_fusion none the main '
                             'group already has it')
        if train_content_group and layer_rank_content:
            raise ValueError('layer_rank_content ranks one group of matching queries; not with train_content_group')
        if class_content and num_denoising <= 0:
            raise ValueError('class_content uses denoising_class_embed, which needs num_denoising > 0')
        alpha = float(class_content_alpha)
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError('class_content_alpha must be finite and nonnegative')
        if class_content_gate not in ('none', 'max_confidence'):
            raise ValueError('unknown class_content_gate')
        if class_content_target not in ('decoder_input', 'classification_head'):
            raise ValueError('unknown class_content_target')
        if class_content_embed not in CLASS_EMBEDS:
            raise ValueError('unknown class_content_embed')
        ablation = (alpha != 1.0 or class_content_gate != 'none' or class_content_target != 'decoder_input'
                    or class_content_embed != 'denoising')
        if ablation and (not class_content or static_fusion != 'replace' or
                         train_content_group or layer_rank_content):
            raise ValueError('class-content ablations require replace + class_content, without group/rank content')
        self.class_content_alpha = alpha
        self.class_content_gate = class_content_gate
        self.class_content_target = class_content_target
        self.class_content_embed = class_content_embed
        self._class_prior = None
        self.static_fusion = static_fusion
        self.train_content_group = bool(train_content_group)
        self.class_content = bool(class_content)
        self.layer_rank_content = bool(layer_rank_content)
        self.static_query = StaticQueryFusion(static_fusion, num_static_queries, hidden_dim, num_queries,
                                              static_attn_heads, static_layer_scale, int(num_global_tokens),
                                              bool(global_image_token),
                                              num_decoder_layers - 1 if layer_rank_content else 0,
                                              num_classes if class_content and class_content_embed == 'own' else 0)
        if class_content and class_content_target == 'classification_head':
            for head in self.dec_score_head:
                if type(head) is not nn.Linear:
                    raise TypeError('classification_head requires the upstream Linear score heads')
                head.__class__ = ClassPriorLinear
        if num_global_tokens:
            for layer in self.decoder.layers:
                layer.__class__ = GlobalTokenDecoderLayer  # same parameters, self-attention also sees the tokens
                layer.global_kv = None
        if layer_rank_content:
            for layer in self.decoder.layers[1:]:
                layer.__class__ = RankContentDecoderLayer  # same parameters, input content gets the rank vectors
                layer.global_kv = layer.rank_inject = None

    def _selected_content(self, memory, spatial_shapes):
        """Upstream selection without the denoising part. Returns the content of the matching queries, A6's
        content d (the detached encoder feature at each selected position), the reference boxes (encoder boxes
        there, also detached) and the encoder outputs for the auxiliary loss."""
        d, ref_unact, enc_topk_bboxes, enc_topk_logits = super()._get_decoder_input(memory, spatial_shapes)
        content = self.static_query(d)
        if self.class_content:
            scores = enc_topk_logits.detach().sigmoid()
            prior = scores @ self.class_embedding().to(scores.dtype)
            if self.class_content_gate == 'max_confidence':
                prior = prior * scores.max(-1, keepdim=True).values
            if self.class_content_alpha != 1.0:
                prior = prior * self.class_content_alpha
            if self.class_content_target == 'classification_head':
                self._class_prior = prior
            else:
                content = content + prior
        return content, d, ref_unact.detach(), enc_topk_bboxes, enc_topk_logits

    def class_embedding(self):
        """E [num_classes, C] of the class prior: the denoising queries' class embedding, or its own (SQ9-OwnE)."""
        if self.class_content_embed == 'own':
            return self.static_query.class_embed
        return self.denoising_class_embed.weight[:self.num_classes]

    def _prepare_layers(self, memory, num_dn):
        """Per-pass inputs of the decoder layers; forward() clears them after the decoder has run."""
        if self.class_content and self.class_content_target == 'classification_head':
            for head in self.dec_score_head:
                head.prior, head.num_dn = self._class_prior, num_dn
        tokens = self.static_query.global_tokens(memory)
        if tokens is not None:
            for layer in self.decoder.layers:
                layer.global_kv = tokens
        if self.layer_rank_content:
            for index, layer in enumerate(self.decoder.layers[1:]):
                layer.rank_inject = partial(self._add_rank_content, index, num_dn)

    def _add_rank_content(self, index, num_dn, tgt):
        """tgt [B, num_dn + num_queries, C], the output of decoder layer `index` (0-based): add rank_embed[index]
        to the matching queries by the rank of their maximum class score under that layer's head."""
        queries = tgt[:, num_dn:]
        scores = self.dec_score_head[index](queries).detach().max(-1).values
        rank = scores.argsort(dim=1, descending=True, stable=True).argsort(dim=1)  # 0 for the highest score
        queries = queries + self.static_query.rank_embed[index][rank].to(queries.dtype)
        return torch.cat([tgt[:, :num_dn], queries], 1) if num_dn else queries

    def _get_decoder_input(self, memory, spatial_shapes, denoising_class=None, denoising_bbox_unact=None):
        target, _, ref_unact, enc_topk_bboxes, enc_topk_logits = self._selected_content(memory, spatial_shapes)
        num_dn = 0
        if denoising_class is not None:
            num_dn = denoising_class.shape[1]
            target = torch.concat([denoising_class, target], 1)
            ref_unact = torch.concat([denoising_bbox_unact, ref_unact], 1)
        # The decoder runs right after this call in RTDETRTransformer.forward.
        self._prepare_layers(memory, num_dn)
        return target, ref_unact.detach(), enc_topk_bboxes, enc_topk_logits

    def _forward_two_groups(self, feats, targets):
        """RTDETRTransformer.forward for training with the content group (train_content_group): the queries are
        [denoising | static group | content group]."""
        memory, spatial_shapes, level_start_index = self._get_encoder_input(feats)
        dn_class = dn_bbox_unact = dn_mask = dn_meta = None
        if self.num_denoising > 0:
            dn_class, dn_bbox_unact, dn_mask, dn_meta = get_contrastive_denoising_training_group(
                targets, self.num_classes, self.num_queries, self.denoising_class_embed,
                num_denoising=self.num_denoising, label_noise_ratio=self.label_noise_ratio,
                box_noise_scale=self.box_noise_scale)
        content, d, ref_unact, enc_topk_bboxes, enc_topk_logits = self._selected_content(memory, spatial_shapes)
        q = self.num_queries
        num_dn = dn_class.shape[1] if dn_class is not None else 0
        target = torch.concat([content, d.to(content.dtype)], 1)
        ref_unact = torch.concat([ref_unact, ref_unact], 1)
        if num_dn:
            target = torch.concat([dn_class, target], 1)
            ref_unact = torch.concat([dn_bbox_unact, ref_unact], 1)
        # True blocks attention. Upstream's mask covers [denoising | static group]; the content group sees only
        # itself and nobody else sees it.
        size = num_dn + 2 * q
        attn_mask = torch.zeros(size, size, dtype=torch.bool, device=memory.device)
        if dn_mask is not None:
            attn_mask[:num_dn + q, :num_dn + q] = dn_mask
        attn_mask[num_dn + q:, :num_dn + q] = True
        attn_mask[:num_dn + q, num_dn + q:] = True
        self._prepare_layers(memory, num_dn)

        out_bboxes, out_logits = self.decoder(
            target, ref_unact.detach(), memory, spatial_shapes, level_start_index, self.dec_bbox_head,
            self.dec_score_head, self.query_pos_head, attn_mask=attn_mask)
        dn_out_bboxes, out_bboxes, group_bboxes = torch.split(out_bboxes, [num_dn, q, q], dim=2)
        dn_out_logits, out_logits, group_logits = torch.split(out_logits, [num_dn, q, q], dim=2)

        out = {'pred_logits': out_logits[-1], 'pred_boxes': out_bboxes[-1]}
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(out_logits[:-1], out_bboxes[:-1])
            out['aux_outputs'].extend(self._set_aux_loss([enc_topk_logits], [enc_topk_bboxes]))
            # Every layer of the content group, each matched to the targets on its own by the criterion.
            out['aux_outputs'].extend(self._set_aux_loss(group_logits, group_bboxes))
            if dn_meta is not None:
                out['dn_aux_outputs'] = self._set_aux_loss(dn_out_logits, dn_out_bboxes)
                out['dn_meta'] = dn_meta
        return out

    def forward(self, feats, targets=None):
        try:
            if self.training and self.train_content_group:
                return self._forward_two_groups(feats, targets)
            return super().forward(feats, targets)
        finally:
            self._class_prior = None
            for head in self.dec_score_head:
                if isinstance(head, ClassPriorLinear):
                    head.prior, head.num_dn = None, 0
            for layer in self.decoder.layers:
                if isinstance(layer, GlobalTokenDecoderLayer):
                    layer.global_kv = None
                if isinstance(layer, RankContentDecoderLayer):
                    layer.rank_inject = None
