# legacy：早期实验代码（只读存档）

这里是整理前 `benchmarks/`、`scripts/` 中**不属于当前六类焊缝实验**的代码，原样保留（只做了 black 格式化）：

- 早期七类（含螺栓）实验：`benchmarks/train.py`、`run_all.py`、`smoke_*.py`、`scripts/run_training.py`、`train.sh`、`smoke_test.sh` 等
- COCO 预训练权重的下载、转换与校验：`convert_hf_to_native.py`、`convert_dn_detrex_to_native.py`、`deform_convert.py`、`activate_coco_weights.py`、`weights_manifest.json` 等（服务器 `weights/` 下的权重就是用它们生成的，权重来源与 SHA256 见 `benchmarks/weights_manifest.json`）
- 旧七类实验的训练配置：`benchmarks/configs/`

这些脚本按**整理前的目录结构**写路径（例如 `ROOT/repos/<model>`、`ROOT/rtdetr_pytorch`），
在本仓库里不能直接运行；需要时在服务器原目录 `/home/seu/Desktop/detr` 下使用原版本。
当前实验请使用仓库根目录的 `scripts/` 与 `common/`。
