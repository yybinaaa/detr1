#!/usr/bin/env bash
# D-FINE 运行环境 benchmarks/.venv_dfine（服务器上执行一次）：
#   bash dfine_weld/run.sh setup-env
# 复用 DETR 环境（benchmarks/.venv）里的 torch 2.0.1 / torchvision 0.15.2 / numpy 等，
# 新环境只装 D-FINE 另需的包，不改动 DETR 环境本身。
set -euo pipefail
ROOT="${DETR_ROOT:-/home/seu/Desktop/detr}"
DETR_PY="${DETR_PYTHON:-$ROOT/benchmarks/.venv/bin/python}"
VENV="${DFINE_VENV:-$ROOT/benchmarks/.venv_dfine}"

[ -x "$DETR_PY" ] || { echo "DETR 环境不存在：$DETR_PY" >&2; exit 1; }
[ -x "$VENV/bin/python" ] || "$DETR_PY" -m venv "$VENV"

purelib() { "$1" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'; }
# 新环境的 site-packages 排在前面，DETR 环境的包通过 .pth 追加在后面
purelib "$DETR_PY" > "$(purelib "$VENV/bin/python")/_detr_venv.pth"

# 固定共享包的版本，防止 pip 为满足依赖而在新环境里装另一版 torch / numpy
"$DETR_PY" -m pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|numpy|pillow)==' > "$VENV/constraints.txt" || true
grep -qi '^torch==' "$VENV/constraints.txt" || { echo "DETR 环境里没找到 torch：$DETR_PY" >&2; exit 1; }
echo "固定版本："; cat "$VENV/constraints.txt"

# calflops 在导入时需要 transformers；4.40.2 仍支持 torch 2.0
"$VENV/bin/python" -m pip install -c "$VENV/constraints.txt" \
  'faster-coco-eval>=1.6.6' calflops 'transformers==4.40.2' loguru scipy sympy matplotlib tensorboard pyyaml

"$VENV/bin/python" - <<'EOF'
import torch, torchvision, faster_coco_eval, calflops, loguru, scipy, sympy, matplotlib, tensorboard
print('DFINE_ENV_OK torch', torch.__version__, 'torchvision', torchvision.__version__,
      'cuda', torch.cuda.is_available(), 'faster_coco_eval', faster_coco_eval.__version__)
EOF
