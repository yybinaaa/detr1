from pathlib import Path
import sys, json, torch
from safetensors.torch import load_file

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "benchmarks/hf_reference_packages"))
from transformers import (
    DabDetrConfig,
    DabDetrForObjectDetection,
    DeformableDetrConfig,
    DeformableDetrForObjectDetection,
)

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
name = sys.argv[1]
short = "dab" if name == "dab_detr" else "deform"
cfg_cls, model_cls = (
    (DabDetrConfig, DabDetrForObjectDetection)
    if short == "dab"
    else (DeformableDetrConfig, DeformableDetrForObjectDetection)
)
if short == "dab":
    import transformers.models.dab_detr.modeling_dab_detr as hf_dab

    original_inverse = hf_dab.inverse_sigmoid
    hf_dab.inverse_sigmoid = lambda x, eps=1e-3: original_inverse(x, eps=eps)
cfg = cfg_cls.from_dict(json.loads((R / "weights/downloads" / (short + "_config.json")).read_text()))
cfg.use_pretrained_backbone = False
cfg.disable_custom_kernels = True
cfg._attn_implementation = "eager"
hf = model_cls(cfg).eval().cuda()
h = load_file(str(R / "weights/downloads" / (short + "_hf.safetensors")))
# HF safetensors omits shared parameter aliases; populate only actual aliases.
current = hf.state_dict()
filled = {}
unmatched = []
for k in current:
    if k in h:
        filled[k] = h[k]
        continue
    candidate = k.replace(
        "model.backbone.conv_encoder.model.", "model.backbone.conv_encoder.model._backbone."
    )
    if candidate in h:
        filled[k] = h[candidate]
        continue
    if short == "deform":
        import re

        candidate = re.sub(r"^(class_embed|bbox_embed)\.[0-9]+\.", r"\1.0.", k)
        if candidate in h:
            filled[k] = h[candidate]
            continue
    if short == "dab" and k.startswith("bbox_predictor."):
        candidate = k.replace("bbox_predictor.", "model.decoder.bbox_embed.")
        if candidate in h:
            filled[k] = h[candidate]
            continue
    unmatched.append(k)
print("HF_MISSING", unmatched, flush=True)
assert not unmatched
hf.load_state_dict(filled, strict=True)
import train

old = train.repository_args


def args_for(n, r):
    a = old(n, r)
    a.num_classes = 91
    return a


train.repository_args = args_for
native, _, _, _ = train.build(name)
native.load_state_dict(
    torch.load(R / "weights" / name / "coco_r50.pth", map_location="cpu")["model"], strict=True
)
native = native.eval().cuda()
torch.manual_seed(17)
x = torch.randn(1, 3, 256, 320, device="cuda")
with torch.no_grad():
    a = native(x)
    b = hf(pixel_values=x)
    errors = {
        "logits_max_abs": float((a["pred_logits"] - b.logits).abs().max()),
        "boxes_max_abs": float((a["pred_boxes"] - b.pred_boxes).abs().max()),
    }
    print("ERRORS", errors, flush=True)
    torch.testing.assert_close(a["pred_logits"], b.logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(a["pred_boxes"], b.pred_boxes, rtol=1e-4, atol=1e-5)
result = {
    "model": name,
    "status": "passed",
    "full_coco_head_strict_load": True,
    "comparison": "native official repository vs HF source model, FP32 same input",
    "errors": errors,
    "reference_alignment": (
        "DAB HF inverse_sigmoid epsilon aligned to original repository 1e-3; native code unchanged"
        if short == "dab"
        else "none"
    ),
}
(R / "reports" / ("hf_conversion_parity_" + name + ".json")).write_text(json.dumps(result, indent=2))
print(result)
