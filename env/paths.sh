#!/usr/bin/env bash
# 服务器路径（数据、预训练权重、虚拟环境、CUDA 工具链、训练输出）。
# 这些位置与原 detr 项目完全一致，代码仓库放在哪里都不影响它们。
# 除非整个服务器目录迁移，否则不要修改。
export DETR_SERVER_ROOT="${DETR_SERVER_ROOT:-/home/seu/Desktop/detr}"

# DETR 系列共用的虚拟环境
export DETR_PYTHON="$DETR_SERVER_ROOT/benchmarks/.venv/bin/python"

# YOLO26n 使用的虚拟环境，以及它复用的 conda 基础环境
export YOLO_VENV_PARENT="$DETR_SERVER_ROOT/benchmarks/weld_only"
export YOLO_BASE_ENV="/home/seu/anaconda3/envs/env1"
