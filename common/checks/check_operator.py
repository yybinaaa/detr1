import importlib.util
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import OPS_ROOT, REPORTS_ROOT, code_dir

name = sys.argv[1]
sys.path.insert(0, str(OPS_ROOT / name))
f = code_dir(name) / (
    "models/dino/ops/functions/ms_deform_attn_func.py"
    if name == "dino"
    else "models/ops/functions/ms_deform_attn_func.py"
)
spec = importlib.util.spec_from_file_location("tested_op", f)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
torch.manual_seed(42)
shapes = torch.tensor([[4, 4], [2, 2]], device="cuda", dtype=torch.long)
starts = torch.tensor([0, 16], device="cuda", dtype=torch.long)
v = torch.randn(1, 20, 2, 4, device="cuda", requires_grad=True)
l = torch.rand(1, 3, 2, 2, 2, 2, device="cuda", requires_grad=True)
a = torch.rand(1, 3, 2, 2, 2, device="cuda", requires_grad=True)
y = m.MSDeformAttnFunction.apply(v, shapes, starts, l, a, 64)
z = m.ms_deform_attn_core_pytorch(v, shapes, l, a)
torch.testing.assert_close(y, z, rtol=1e-4, atol=1e-5)
g = torch.randn_like(y)
gy = torch.autograd.grad(y, (v, l, a), g, retain_graph=True)
gz = torch.autograd.grad(z, (v, l, a), g)
for x, t in zip(gy, gz):
    torch.testing.assert_close(x, t, rtol=1e-4, atol=1e-5)
with torch.cuda.amp.autocast():
    yh = m.MSDeformAttnFunction.apply(v.half(), shapes, starts, l.half(), a.half(), 64)
yh.sum().backward()
assert all(torch.isfinite(t.grad).all() for t in (v, l, a))
result = {
    "model": name,
    "forward_max_error": float((y - z).abs().max()),
    "gradient_max_errors": [float((x - t).abs().max()) for x, t in zip(gy, gz)],
    "amp_backward_finite": True,
}
(REPORTS_ROOT.parent / ("operator_" + name + ".json")).write_text(json.dumps(result, indent=2))
print(json.dumps(result))
