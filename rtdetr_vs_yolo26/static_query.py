"""Static (DETR-style) content queries fused with RT-DETR's selected content queries (SQ1-SQ5).

RT-DETR picks the 300 encoder positions with the highest class score; the encoder box at each position becomes
the query's reference box and the encoder feature there its content (`d`, detached, see
RTDETRTransformer._get_decoder_input). DETR instead learns a fixed set of content queries shared by every image.
This decoder keeps RT-DETR's selection and reference boxes and changes only the content of the 300 matching
queries, using a learned static bank S (`static_query.embed`, xavier-initialised like the upstream tgt_embed):

  replace          SQ1  c = S_i                                   (upstream learnt_init_query, DINO's mixed query
                                                                    selection)
  add              SQ2  c = d + S_i
  concat_linear    SQ3  c = W [S_i ; d] + b                        W starts as [0 | I], b as 0, so c = d at step 0
  concat_gate      SQ4  g = sigmoid(W_g [S_i ; d] + b_g), c = d + g * S_i
  cross_attn_gate  SQ5  r = MHA(query d, keys and values S), g = sigmoid(W_g [d ; r] + b_g), c = d + g * r

S_i is the static entry paired with the i-th selected query. The selection is sorted by score, so in the first
four modes S_i pairs with the score rank, as the upstream tgt_embed and DINO do. cross_attn_gate instead lets
every selected query attend over the whole bank (num_static_queries entries) and so does not tie an entry to a
rank. Denoising queries keep their class-embedding content. The selected content stays detached, as upstream, so
the decoder losses reach S and the fusion layers but not the encoder through this path. Reference boxes,
selection, losses and post-processing are unchanged.

A native config selects it with `RTDETR.decoder: StaticQueryTransformer` and a `StaticQueryTransformer` block
(the RTDETRTransformer keys plus `static_fusion`, `num_static_queries`, `static_attn_heads`). The COCO checkpoint
loads unchanged; only the tensors under FRESH_PREFIX start from their own initialisation.
"""
import torch
from torch import nn
from torch.nn import init

from src.core import register
from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer

MODES = ('replace', 'add', 'concat_linear', 'concat_gate', 'cross_attn_gate')
RANK_PAIRED = ('replace', 'add', 'concat_linear', 'concat_gate')
FRESH_PREFIX = 'decoder.static_query.'
DECODER_NAME = 'StaticQueryTransformer'


class StaticQueryFusion(nn.Module):
    """Content of the selected queries from their encoder content d [B, Q, C] and the static bank."""

    def __init__(self, mode, num_static, hidden_dim, num_queries, heads=8):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f'static_fusion must be one of {MODES}, got {mode!r}')
        if mode in RANK_PAIRED and num_static != num_queries:
            raise ValueError(f'static_fusion {mode} pairs entry i with selected query i: num_static_queries '
                             f'{num_static} must equal num_queries {num_queries}')
        self.mode = mode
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

    def forward(self, d):
        bs, q, _ = d.shape
        s = self.embed.weight.unsqueeze(0).expand(bs, -1, -1)
        if self.mode == 'cross_attn_gate':
            r, _ = self.attn(d, s, s, need_weights=False)
            g = torch.sigmoid(self.gate(torch.cat([d, r], -1)))
            return d + g * r
        s = s[:, :q]
        if self.mode == 'replace':
            return s
        if self.mode == 'add':
            return d + s
        if self.mode == 'concat_linear':
            return self.proj(torch.cat([s, d], -1))
        g = torch.sigmoid(self.gate(torch.cat([s, d], -1)))
        return d + g * s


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
                 static_attn_heads=8):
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
                                              static_attn_heads)

    def _get_decoder_input(self, memory, spatial_shapes, denoising_class=None, denoising_bbox_unact=None):
        # Upstream selection without the denoising part: content d is the detached encoder feature at each of
        # the num_queries selected positions, reference boxes the encoder boxes there (also detached).
        target, ref_unact, enc_topk_bboxes, enc_topk_logits = super()._get_decoder_input(memory, spatial_shapes)
        target = self.static_query(target)
        if denoising_class is not None:
            target = torch.concat([denoising_class, target], 1)
            ref_unact = torch.concat([denoising_bbox_unact, ref_unact], 1)
        return target, ref_unact.detach(), enc_topk_bboxes, enc_topk_logits

