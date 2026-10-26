"""COCO initialisation for F4, RT-DETR-R50 with an extra stride-4 feature level.

The COCO checkpoint has three levels (strides 8/16/32). F4 adds stride 4 below them, which shifts the
index of every per-level module that counts from the lowest level. Loading the checkpoint by key
would put stride-8 weights on the stride-4 branch and so on, or fail on shape. This maps each
pretrained per-level module to the level it was trained on and leaves only the new stride-4 parts
freshly initialised:

  encoder.input_proj.i            -> i + 1     (1x1 projection of backbone stage i; new 0 = stage C2)
  encoder.downsample_convs.i      -> i + 1     (bottom-up path counts from the lowest level; new 0 = 4->8)
  encoder.pan_blocks.i            -> i + 1
  encoder.lateral_convs / fpn_blocks           unchanged (top-down path counts from the top; new 2 = 8->4)
  encoder.encoder.0                            unchanged (AIFI still runs on stride 32, use_encoder_idx [3])
  decoder.input_proj.i            -> i + 1
  decoder ... cross_attn.sampling_offsets / attention_weights
      rows are laid out (heads, levels, points, ...); the stride-4 level is inserted in front as a
      copy of the stride-8 level's rows, so every query starts by sampling the new level the way it
      sampled stride 8. The attention logits of the copy equal those of stride 8, so the two levels
      start by sharing stride 8's attention mass.

Backbone, query selection heads and all other decoder weights are level-independent and load as is.
"""
import re

import torch

SHIFT = re.compile(r'^(encoder\.(?:input_proj|downsample_convs|pan_blocks)|decoder\.input_proj)\.(\d+)\.(.*)$')
ATTN = re.compile(r'^decoder\..*cross_attn\.(sampling_offsets|attention_weights)\.(weight|bias)$')
# Parameters with no pretrained counterpart (new stride-4 modules); everything else must load.
FRESH = re.compile(r'^(encoder\.(?:input_proj|downsample_convs|pan_blocks)\.0\.|encoder\.(?:lateral_convs|fpn_blocks)\.2\.'
                   r'|decoder\.input_proj\.0\.)')


def insert_level(tensor, heads, old_levels, copy_from=0):
    """Rows (heads * levels * rest) -> (heads * (levels + 1) * rest), new level 0 = copy of old level copy_from."""
    rows = tensor.shape[0]
    rest = rows // (heads * old_levels)
    assert rest * heads * old_levels == rows, (tensor.shape, heads, old_levels)
    t = tensor.reshape(heads, old_levels, rest, *tensor.shape[1:])
    out = torch.cat([t[:, copy_from:copy_from + 1], t], dim=1)
    return out.reshape(heads * (old_levels + 1) * rest, *tensor.shape[1:])


def remap(state, heads=8, old_levels=3):
    """Checkpoint state dict (three levels) -> state dict keyed and shaped for the four-level model."""
    out = {}
    for key, value in state.items():
        m = SHIFT.match(key)
        if m:
            out[f'{m.group(1)}.{int(m.group(2)) + 1}.{m.group(3)}'] = value
        elif ATTN.match(key):
            out[key] = insert_level(value, heads, old_levels)
        else:
            out[key] = value
    return out


def is_fresh(key):
    return bool(FRESH.match(key))
