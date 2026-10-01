from pathlib import Path
import torch, json, re, hashlib

R = Path(__file__).resolve().parents[1]
source = R / "weights/downloads/dn_detrex_model_only.pth"
assert (
    hashlib.sha256(source.read_bytes()).hexdigest()
    == "95f8eebf30c926da4b960238175ee3e0eea35c66c6268eb2d18d72ddbedc0a58"
)
h = torch.load(source, map_location="cpu", weights_only=True)["model"]
target = json.loads((R / "reports/native_dn_detr_keys.json").read_text())
state = {}
mapping = {}
used = set()


def translate(k):
    if k.startswith("backbone.0.body."):
        k = k.replace("backbone.0.body.", "backbone.")
        if k.startswith("backbone.conv1."):
            return k.replace("backbone.conv1.", "backbone.stem.conv1.")
        if k.startswith("backbone.bn1."):
            return k.replace("backbone.bn1.", "backbone.stem.conv1.norm.")
        k = re.sub(r"backbone.layer([1-4])", lambda m: "backbone.res" + str(int(m[1]) + 1), k)
        k = k.replace("downsample.0", "shortcut").replace("downsample.1", "shortcut.norm")
        return re.sub(r"\.bn([1-3])\.", lambda m: ".conv" + m[1] + ".norm.", k)
    if k.startswith("label_enc."):
        return k.replace("label_enc.", "denoising_generator.label_encoder.")
    if k.startswith("refpoint_embed."):
        return k.replace("refpoint_embed.", "anchor_box_embed.")
    if k.startswith("transformer.decoder.norm."):
        return k.replace("decoder.norm.", "decoder.post_norm_layer.")
    if re.match(r"transformer.(encoder|decoder).layers.", k):
        if ".encoder." in k:
            k = k.replace("self_attn.", "attentions.0.attn.")
        else:
            for a, b in [
                ("self_attn.out_proj", "attentions.0.out_proj"),
                ("cross_attn.out_proj", "attentions.1.out_proj"),
                ("sa_qcontent_proj", "attentions.0.query_content_proj"),
                ("sa_qpos_proj", "attentions.0.query_pos_proj"),
                ("sa_kcontent_proj", "attentions.0.key_content_proj"),
                ("sa_kpos_proj", "attentions.0.key_pos_proj"),
                ("sa_v_proj", "attentions.0.value_proj"),
                ("ca_qcontent_proj", "attentions.1.query_content_proj"),
                ("ca_qpos_proj", "attentions.1.query_pos_proj"),
                ("ca_kcontent_proj", "attentions.1.key_content_proj"),
                ("ca_kpos_proj", "attentions.1.key_pos_proj"),
                ("ca_v_proj", "attentions.1.value_proj"),
                ("ca_qpos_sine_proj", "attentions.1.query_pos_sine_proj"),
            ]:
                k = k.replace(a, b)
        for a, b in [
            ("linear1", "ffns.0.layers.0.0"),
            ("linear2", "ffns.0.layers.1"),
            ("activation", "ffns.0.activation"),
            ("norm1", "norms.0"),
            ("norm2", "norms.1"),
            ("norm3", "norms.2"),
        ]:
            k = k.replace(a, b)
    return k


missing = []
for k, shape in target.items():
    hk = translate(k)
    if hk not in h:
        missing.append((k, hk))
        continue
    value = h[hk]
    if list(value.shape) != shape and not any(t in k for t in ["class_embed", "label_enc"]):
        raise ValueError((k, list(value.shape), shape))
    state[k] = value
    mapping[k] = hk
    used.add(hk)
unused = set(h) - used
aliases = {}
for k in list(unused):
    if ".ffns.0.layers.0.1.weight" in k:
        alias = k.replace(".ffns.0.layers.0.1.weight", ".ffns.0.activation.weight")
        assert torch.equal(h[k], h[alias])
        aliases[k] = alias
        unused.remove(k)
print("MISSING", missing)
print("UNUSED", unused)
assert not missing and not unused
assert all(torch.isfinite(v).all() for v in state.values())
provenance = {
    "publisher": "IDEA-Research/detrex",
    "release": "v0.1.0/dn_detr_r50_50ep.pth",
    "original_sha256": "c18131eec32e15e5901af9c453b64c10b2ff5191cb232eb8ff795c38a048b9dc",
    "conversion": "exact rename of Detectron2 backbone and detrex transformer keys; duplicate activation aliases verified identical",
    "mapping": mapping,
    "duplicate_aliases": aliases,
    "source_tensors": len(h),
    "native_tensors": len(state),
}
out = R / "weights/dn_detr/coco_r50.pth"
out.parent.mkdir(exist_ok=True)
torch.save({"model": state, "provenance": provenance}, out)
(R / "reports/conversion_dn_detr.json").write_text(json.dumps(provenance, indent=2))
print("SAVED", len(state))
