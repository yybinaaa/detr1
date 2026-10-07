#!/usr/bin/env bash
# Quantization environment (TensorRT 10.3, ONNX Runtime 1.18.0 CUDA 12, torch 2.1.2+cu121).
# Source after yolo_env.sh: it replaces LD_LIBRARY_PATH, which otherwise points at env1's cu118
# torch/lib, with the CUDA 12 libraries installed as pip packages inside .venv_quant.
_QUANT_VENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.venv_quant"
export QUANT_PYTHON="${QUANT_PYTHON:-$_QUANT_VENV/bin/python}"
_quant_libs() {
  local sp d out=""
  sp="$("$QUANT_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" || return 0
  for d in "$sp"/nvidia/*/lib "$sp"/tensorrt_libs "$sp"/torch/lib; do
    [ -d "$d" ] && out="${out:+$out:}$d"
  done
  printf '%s' "$out"
}
if [ -x "$QUANT_PYTHON" ]; then
  export LD_LIBRARY_PATH="$(_quant_libs)"
fi
unset -f _quant_libs
unset _QUANT_VENV
