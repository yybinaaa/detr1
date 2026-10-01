#!/usr/bin/env bash
# 创建 RT-DETR 基础虚拟环境 $DETR_SERVER_ROOT/.venv（服务器上已存在时只补装依赖）。
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/paths.sh"
ROOT="$DETR_SERVER_ROOT"
PY="$ROOT/.venv/bin/python"
PIP_OPTS=(--disable-pip-version-check --progress-bar off --timeout 60 --retries 2)

if [[ ! -x "$PY" ]]; then
  "$YOLO_BASE_ENV/bin/python" -m venv "$ROOT/.venv"
fi
"$PY" -m pip install "${PIP_OPTS[@]}" torch==2.0.1 torchvision==0.15.2 \
  --index-url https://download.pytorch.org/whl/cu118
"$PY" -m pip install "${PIP_OPTS[@]}" -r "$HERE/requirements/training.txt"

# torch 2.0.1 只带版本号后缀的 libnvrtc，补一个无后缀的软链接
"$PY" - <<'PYCODE'
from pathlib import Path
import torch
lib = Path(torch.__file__).resolve().parent / "lib"
target = next(p for p in lib.glob("libnvrtc-*.so*") if "builtins" not in p.name)
link = lib / "libnvrtc.so"
if not link.exists():
    link.symlink_to(target.name)
PYCODE

export LD_LIBRARY_PATH="$ROOT/.venv/lib/python3.11/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PY" -m pip check
"$PY" -m pip freeze > "$HERE/requirements/lock.txt"
"$PY" -c 'import torch,torchvision; print("VERSIONS",torch.__version__,torchvision.__version__); print("CUDA",torch.cuda.is_available(),torch.version.cuda); print("GPU",torch.cuda.get_device_name(0))'
echo SETUP_SUCCESS
