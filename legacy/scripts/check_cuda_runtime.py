from pathlib import Path
import json, warnings, torch

r = Path("/home/seu/Desktop/detr")
torch.backends.cudnn.benchmark = True
with warnings.catch_warnings(record=True) as captured:
    warnings.simplefilter("always")
    model = torch.nn.Conv2d(3, 64, 3, padding=1).cuda()
    x = torch.randn(8, 3, 640, 640, device="cuda")
    with torch.autocast("cuda"):
        loss = model(x).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    assert torch.isfinite(model.weight.grad).all()
messages = [str(w.message) for w in captured]
report = json.loads((r / "reports/final_validation.json").read_text())
report["final_runtime_conv_forward_backward"] = True
report["final_runtime_conv_warnings"] = messages
(r / "reports/final_validation.json").write_text(json.dumps(report, indent=2))
print("RUNTIME_CONV_SUCCESS", messages)
