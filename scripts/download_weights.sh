#!/usr/bin/env bash
set -euo pipefail
cd /home/seu/Desktop/detr/weights
curl -L --fail --retry 3 --connect-timeout 20 --max-time 900 'https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r50vd_6x_coco_from_paddle.pth' -o rtdetr_r50vd_coco.pth.part
mv rtdetr_r50vd_coco.pth.part rtdetr_r50vd_coco.pth
sha256sum rtdetr_r50vd_coco.pth
echo WEIGHTS_SUCCESS
