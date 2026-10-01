from pathlib import Path
import json, sys, re, hashlib, torch
from safetensors.torch import load_file

R = Path(__file__).resolve().parents[1]
name = sys.argv[1]
source = R / "weights/downloads" / ("dab_hf.safetensors" if name == "dab_detr" else "deform_hf.safetensors")
h = load_file(str(source))
target = json.loads((R / "reports" / ("native_" + name + "_keys.json")).read_text())
used = set()
mapping = {}
state = {}


def get(k):
    used.add(k)
    return h[k]


def dab(k):
    if k.startswith("backbone.0.body."):
        return k.replace("backbone.0.body.", "model.backbone.conv_encoder.model._backbone.")
    if k.startswith("bbox_embed."):
        return "model.decoder." + k
    if k.startswith("input_proj."):
        return k.replace("input_proj.", "model.input_projection.")
    if k.startswith("refpoint_embed."):
        return k.replace("refpoint_embed.", "model.query_refpoint_embeddings.")
    k = k.replace("transformer.", "model.")
    if k.startswith("model.encoder."):
        for a, b in [
            ("linear1", "fc1"),
            ("linear2", "fc2"),
            ("norm1", "self_attn_layer_norm"),
            ("norm2", "final_layer_norm"),
            ("activation", "activation_fn"),
        ]:
            k = k.replace(a, b)
    if k.startswith("model.decoder.layers."):
        pairs = [
            ("self_attn.out_proj", "self_attn.self_attn.output_proj"),
            ("cross_attn.out_proj", "cross_attn.cross_attn.output_proj"),
            ("sa_qcontent_proj", "self_attn.self_attn_query_content_proj"),
            ("sa_qpos_proj", "self_attn.self_attn_query_pos_proj"),
            ("sa_kcontent_proj", "self_attn.self_attn_key_content_proj"),
            ("sa_kpos_proj", "self_attn.self_attn_key_pos_proj"),
            ("sa_v_proj", "self_attn.self_attn_value_proj"),
            ("ca_qcontent_proj", "cross_attn.cross_attn_query_content_proj"),
            ("ca_qpos_proj", "cross_attn.cross_attn_query_pos_proj"),
            ("ca_kcontent_proj", "cross_attn.cross_attn_key_content_proj"),
            ("ca_kpos_proj", "cross_attn.cross_attn_key_pos_proj"),
            ("ca_v_proj", "cross_attn.cross_attn_value_proj"),
            ("ca_qpos_sine_proj", "cross_attn.cross_attn_query_pos_sine_proj"),
            ("linear1", "mlp.fc1"),
            ("linear2", "mlp.fc2"),
            ("norm1", "self_attn.self_attn_layer_norm"),
            ("norm2", "cross_attn.cross_attn_layer_norm"),
            ("norm3", "mlp.final_layer_norm"),
            ("activation", "mlp.activation_fn"),
        ]
        for a, b in pairs:
            k = k.replace(a, b)
    k = k.replace("model.decoder.norm.", "model.decoder.layernorm.")
    return k


def deform(k):
    k = k.replace("backbone.0.body.", "backbone.conv_encoder.model.").replace("transformer.", "")
    if "encoder" in k:
        k = k.replace("norm1", "self_attn_layer_norm").replace("norm2", "final_layer_norm")
    else:
        k = k.replace("norm1", "encoder_attn_layer_norm").replace("norm2", "self_attn_layer_norm")
    k = (
        k.replace("norm3", "final_layer_norm")
        .replace("linear1", "fc1")
        .replace("linear2", "fc2")
        .replace("query_embed", "query_position_embeddings")
        .replace("cross_attn", "encoder_attn")
    )
    if not k.startswith(("class_embed", "bbox_embed")):
        k = "model." + k
    if k not in h:
        k = re.sub(r"^(class_embed|bbox_embed)\.[0-9]+\.", r"\1.0.", k)
    return k


missing = []
for k, shape in target.items():
    hk = (dab if name == "dab_detr" else deform)(k)
    if ".in_proj_" in hk:
        prefix, kind = hk.rsplit("in_proj_", 1)
        keys = [prefix + x + "_proj." + kind for x in ["q", "k", "v"]]
        if not all(q in h for q in keys):
            missing.append((k, keys))
            continue
        v = torch.cat([get(q) for q in keys], dim=0)
        mapping[k] = keys
    else:
        if hk not in h:
            missing.append((k, hk))
            continue
        v = get(hk)
        mapping[k] = [hk]
    if list(v.shape) != shape and "class_embed" not in k:
        raise ValueError((k, list(v.shape), shape))
    state[k] = v
unused = set(h) - used
print("MISSING", missing)
print("UNUSED", sorted(unused))
ignored = [k for k in unused if k.endswith(".num_batches_tracked")]
assert not missing and unused == set(ignored)
assert all(torch.isfinite(v).all() for v in state.values())
out = R / "weights" / name / "coco_r50.pth"
out.parent.mkdir(exist_ok=True)
provenance = {
    "source": str(source),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "conversion": "exact tensor rename, QKV concatenation, shared-head aliases; no tensor interpolation or finetuning",
    "ignored_nonlearned_batch_counters": ignored,
    "source_tensors": len(h),
    "native_tensors": len(state),
    "mapping": mapping,
}
torch.save({"model": state, "provenance": provenance}, out)
(R / "reports" / ("conversion_" + name + ".json")).write_text(json.dumps(provenance, indent=2))
print("SAVED", out, len(state))
