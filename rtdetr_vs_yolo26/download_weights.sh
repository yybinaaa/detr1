#!/usr/bin/env bash
# COCO-pretrained checkpoints the comparison needs beyond what the server already has
# (rtdetr_r50vd_coco.pth and yolo26n.pt). SHA256 values are pinned in experiments.yaml.
set -euo pipefail
ROOT="${DETR_ROOT:-/home/seu/Desktop/detr}"
fetch() {  # url target sha256
  if [ -f "$2" ] && echo "$3  $2" | sha256sum -c --status; then echo "OK      $2"; return; fi
  mkdir -p "$(dirname "$2")"
  curl -L --fail --retry 3 --connect-timeout 20 --max-time 1800 "$1" -o "$2.part"
  echo "$3  $2.part" | sha256sum -c -
  mv "$2.part" "$2"
  echo "FETCHED $2"
}
fetch https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth \
  "$ROOT/weights/rtdetr_r18vd_dec3_6x_coco.pth" 3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0
fetch https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt \
  "$ROOT/benchmarks/weld_only/.venv_yolo/assets/yolo26l.pt" 9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26
fetch https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt \
  "$ROOT/benchmarks/weld_only/.venv_yolo/assets/yolo26x.pt" 9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92
for f in "$ROOT/weights/rtdetr_r50vd_coco.pth" "$ROOT/benchmarks/weld_only/.venv_yolo/assets/yolo26n.pt"; do
  [ -f "$f" ] && echo "OK      $f (existing)" || echo "MISSING $f"
done
