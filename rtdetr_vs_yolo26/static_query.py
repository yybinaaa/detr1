"""Static (DETR-style) queries combined with RT-DETR's selected queries (SQ1-SQ7).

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

S_i is the static entry paired with the i-th selected query. The selection is sorted by score, so in the
rank-paired modes S_i pairs with the score rank, as the upstream tgt_embed and DINO do. cross_attn_gate instead lets
every selected query attend over the whole bank (num_static_queries entries) and so does not tie an entry to a
rank. Denoising queries keep their class-embedding content. The selected content stays detached, as upstream, so
the decoder losses reach S and the fusion layers but not the encoder through this path. Reference boxes,
selection, losses and post-processing are unchanged.

A native config selects it with `RTDETR.decoder: StaticQueryTransformer` and a `StaticQueryTransformer` block
(the RTDETRTransformer keys plus the options above). The COCO checkpoint loads unchanged; only the tensors under
FRESH_PREFIX start from their own initialisation. With the defaults of the new options (no layer scale, no global
tokens) SQ1-SQ5 build exactly the modules they built before.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import init

from src.core import register
from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer, TransformerDecoderLayer

MODES = ('none', 'replace', 'add', 'concat_linear', 'concat_gate', 'cross_attn_gate')
RANK_PAIRED = ('replace', 'add', 'concat_linear', 'concat_gate')
RESIDUAL = ('add', 'concat_gate', 'cross_attn_gate')
FRESH_PREFIX = 'decoder.static_query.'
DECODER_NAME = 'StaticQueryTransformer'


class StaticQueryFusion(nn.Module):
    """Content of the selected queries from their encoder content d [B, Q, C] and the static bank, and the global
    tokens of the decoder's self-attention."""

    def __init__(self, mode, num_static, hidden_dim, num_queries, heads=8, layer_scale=None, num_tokens=0,
                 image_token=False):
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
                 global_image_token=False):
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
        self.static_fusion = static_fusion
        self.static_query = StaticQueryFusion(static_fusion, num_static_queries, hidden_dim, num_queries,
                                              static_attn_heads, static_layer_scale, int(num_global_tokens),
                                              bool(global_image_token))
        if num_global_tokens:
            for layer in self.decoder.layers:
                layer.__class__ = GlobalTokenDecoderLayer  # same parameters, self-attention also sees the tokens
                layer.global_kv = None

    def _get_decoder_input(self, memory, spatial_shapes, denoising_class=None, denoising_bbox_unact=None):
        # Upstream selection without the denoising part: content d is the detached encoder feature at each of
        # the num_queries selected positions, reference boxes the encoder boxes there (also detached).
        target, ref_unact, enc_topk_bboxes, enc_topk_logits = super()._get_decoder_input(memory, spatial_shapes)
        target = self.static_query(target)
        if denoising_class is not None:
            target = torch.concat([denoising_class, target], 1)
            ref_unact = torch.concat([denoising_bbox_unact, ref_unact], 1)
        # The decoder runs right after this call in RTDETRTransformer.forward; forward() clears the tokens after it.
        tokens = self.static_query.global_tokens(memory)
        if tokens is not None:
            for layer in self.decoder.layers:
                layer.global_kv = tokens
        return target, ref_unact.detach(), enc_topk_bboxes, enc_topk_logits

    def forward(self, feats, targets=None):
        try:
            return super().forward(feats, targets)
        finally:
            for layer in self.decoder.layers:
                if isinstance(layer, GlobalTokenDecoderLayer):
                    layer.global_kv = None
