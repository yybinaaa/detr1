"""Encoder-score fusion at inference (#126, stage 0b): rescore RT-DETR's final class scores with the encoder's.

RT-DETR selects its 300 queries by the encoder head's class scores and then scores them again in the decoder; the
post-processor uses only the decoder's. Fusion keeps every box and replaces each query's class score by the weighted
geometric mean

    s = p_dec^(1 - w) * p_enc^w,      p_dec = sigmoid(decoder logit), p_enc = sigmoid(encoder logit at the same
                                      selected position and class)

and hands the post-processor logit(s), so its top-300 selection over queries x classes and the score threshold run
unchanged. w = 0 is the model's own score. Only the ranking changes: boxes, classes per query and the query set are
the same, so a change in AP comes from ordering alone. It asks whether SQ9's encoder class prior helps as a scoring
signal, without letting it into the decoder (static_query.py, part 4).
"""
import torch
import torch.nn.functional as F

LOG_CEIL = -1e-7  # log s is clamped below 0 so logit(s) stays finite


def parse_weight(text):
    """The --enc-score-fusion value: a float in [0, 1]. The text itself names the output file, so the shell
    wrapper and the predictor agree on it."""
    try:
        weight = float(text)
    except ValueError:
        raise SystemExit(f'--enc-score-fusion {text!r} is not a number')
    if not 0.0 <= weight <= 1.0:
        raise SystemExit(f'--enc-score-fusion must be in [0, 1], got {text}')
    return weight


def fuse_logits(pred_logits, enc_logits, weight):
    """logit(sigmoid(pred)^(1-w) * sigmoid(enc)^w), computed in log space, float32. Same shape as the inputs."""
    if pred_logits.shape != enc_logits.shape:
        raise ValueError(f'decoder logits {tuple(pred_logits.shape)} and encoder logits '
                         f'{tuple(enc_logits.shape)} differ in shape')
    log_s = (1.0 - weight) * F.logsigmoid(pred_logits.float()) + weight * F.logsigmoid(enc_logits.float())
    log_s = log_s.clamp(max=LOG_CEIL)
    return log_s - torch.log(-torch.expm1(log_s))


class EncoderLogits:
    """Keeps the encoder logits of the selected queries (`enc_topk_logits`, the 4th value _get_decoder_input
    returns in RTDETRTransformer and StaticQueryTransformer) from the decoder's last forward pass."""

    def __init__(self, decoder):
        self.logits = None
        original = decoder._get_decoder_input

        def captured(*args, **kwargs):
            out = original(*args, **kwargs)
            self.logits = out[3]
            return out

        decoder._get_decoder_input = captured

    def fuse(self, outputs, weight):
        """outputs with pred_logits replaced by the fused logits (eval mode: no denoising queries)."""
        if self.logits is None:
            raise RuntimeError('no encoder logits captured; run the model first')
        fused = fuse_logits(outputs['pred_logits'], self.logits, weight).to(outputs['pred_logits'].dtype)
        self.logits = None
        return {**outputs, 'pred_logits': fused}
