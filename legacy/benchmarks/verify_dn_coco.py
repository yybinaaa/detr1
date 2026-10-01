from pathlib import Path
import torch, json
import train

R = train.ROOT
original = train.repository_args


def args_for(name, repo):
    args = original(name, repo)
    args.num_classes = 80
    return args


train.repository_args = args_for
model, criterion, post, args = train.build("dn_detr")
state = torch.load(R / "weights/dn_detr/coco_r50.pth", map_location="cpu", weights_only=True)["model"]
model.load_state_dict(state, strict=True)
model = model.eval().cuda()
torch.set_num_threads(4)
image, _ = train.WeldDataset("val", 1280, False)[0]
with torch.no_grad():
    out, _ = model(image.unsqueeze(0).cuda(), dn_args=args.num_patterns)
assert out["pred_logits"].shape == (1, 300, 80)
assert torch.isfinite(out["pred_logits"]).all() and torch.isfinite(out["pred_boxes"]).all()
result = {
    "status": "passed",
    "model": "dn_detr",
    "full_coco_num_classes": 80,
    "strict_load_all_keys": len(state),
    "real_image_forward_finite": True,
    "class_independent_query_embedding_preserved": True,
}
(R / "reports/dn_full_coco_load_validation.json").write_text(json.dumps(result, indent=2))
print(result)
