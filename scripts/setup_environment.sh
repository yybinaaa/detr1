#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/seu/Desktop/detr
PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  /home/seu/anaconda3/envs/env1/bin/python -m venv "$ROOT/.venv"
fi
"$PY" -m pip install --disable-pip-version-check --progress-bar off --timeout 60 --retries 2 torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
"$PY" -m pip install --disable-pip-version-check --progress-bar off --timeout 60 --retries 2 -r "$ROOT/requirements-training.txt"
"$PY" - <<'PYCODE'
from pathlib import Path
import torch
lib=Path(torch.__file__).resolve().parent/"lib"
target=next(p for p in lib.glob("libnvrtc-*.so*") if "builtins" not in p.name)
link=lib/"libnvrtc.so"
if not link.exists(): link.symlink_to(target.name)
PYCODE
export LD_LIBRARY_PATH="$ROOT/.venv/lib/python3.11/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PY" -m pip check
"$PY" -m pip freeze > "$ROOT/requirements-lock.txt"
"$PY" -c 'import torch,torchvision; print("VERSIONS",torch.__version__,torchvision.__version__); print("CUDA",torch.cuda.is_available(),torch.version.cuda); print("GPU",torch.cuda.get_device_name(0))'
echo SETUP_SUCCESS
