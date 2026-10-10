#!/usr/bin/env bash
# TabPFN rescoring environment benchmarks/.venv_tabpfn (once on the server):
#   bash rtdetr_vs_yolo26/run.sh tabpfn-setup                       # environment + TabPFN-2 checkpoint
#   bash rtdetr_vs_yolo26/run.sh tabpfn-setup --versions v2 v3.5    # v2.5 and newer need TABPFN_TOKEN
#
# tabpfn 9.1 needs torch >= 2.5, so this is its own environment (torch 2.5.1 with CUDA 12.1 wheels,
# as .venv_quant already runs CUDA 12 on this driver). The DETR (torch 2.0.1 / CUDA 11.8), YOLO and
# quantisation environments are not touched. Candidate extraction stays in the DETR environment;
# the two stages exchange only .npz/.json files.
#
# Index URLs: TORCH_INDEX_URL (default https://download.pytorch.org/whl/cu121) for torch, pip's own
# configuration (or PIP_INDEX_URL) for the rest. Checkpoints go to $TABPFN_MODEL_CACHE_DIR
# (default <root>/weights/tabpfn, ignored by git). If huggingface.co is unreachable, set
# HF_ENDPOINT (e.g. https://hf-mirror.com) or copy the checkpoint into that directory by hand;
# rescore.py --model-path also accepts a file.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${DETR_ROOT:-/home/seu/Desktop/detr}"
VENV="${TABPFN_VENV:-$ROOT/benchmarks/.venv_tabpfn}"
BASE_PY="${TABPFN_BASE_PYTHON:-$ROOT/benchmarks/.venv/bin/python}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
export TABPFN_MODEL_CACHE_DIR="${TABPFN_MODEL_CACHE_DIR:-$ROOT/weights/tabpfn}" TABPFN_NO_BROWSER=1
unset LD_LIBRARY_PATH   # benchmarks/env.sh points it at CUDA 11.8 libraries

versions=(v2)
if [ "${1:-}" = --versions ]; then shift; versions=("$@"); fi
[ "${#versions[@]}" -gt 0 ] || { echo 'tabpfn-setup --versions needs at least one version' >&2; exit 2; }

if [ ! -x "$VENV/bin/python" ]; then
  # Same Python 3.11 interpreter as the DETR environment, but none of its packages.
  base="$("$BASE_PY" -c 'import sys; print(sys._base_executable)')"
  "$base" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install 'torch==2.5.1' --index-url "$TORCH_INDEX_URL"
"$VENV/bin/python" -m pip install -r "$HERE/requirements-tabpfn.txt"
"$VENV/bin/python" -m pip freeze > "$VENV/pip_freeze.txt"
mkdir -p "$TABPFN_MODEL_CACHE_DIR" "$ROOT/reports/rtdetr_vs_yolo26_tabpfn"
cd "$HERE/.."
"$VENV/bin/python" -u rescore/check_tabpfn.py --versions "${versions[@]}" --device auto \
  --output "$ROOT/reports/rtdetr_vs_yolo26_tabpfn/env_check.json"
