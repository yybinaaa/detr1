# Six-class weld-only DETR training adapter

Start a fresh full experiment from its COCO pretrained detector:

```bash
bash scripts/train.sh rtdetr
bash scripts/train.sh detr
bash scripts/train.sh deformable_detr
bash scripts/train.sh dab_detr
bash scripts/train.sh dn_detr
bash scripts/train.sh dino
```

The root queue controls sequential execution; never start these simultaneously on one GPU. Defaults: 1280×1280, 120 epochs, seed 42, effective batch 6. Deformable DETR and DINO use physical batch 3 and accumulation 2. The other models use physical batch 6. AdamW uses lr 1e-4/backbone 1e-5, the previous decay rules, clip 0.1, LR milestone 100×0.1, AMP training, FP32 validation, and EMA 0.9999 with 2000 warmup updates. Outputs are `outputs/weld_only/<model>_r50_1280_120ep`.

Data and all category dimensions are read from `data/weld_only/annotations`. Categories are overlap, porosity, slag, spatter, undercut, weld, IDs 0–5. The audited current split has 1865 training images and 349 validation images. Full training batches use 1860 images per epoch; validation evaluates every image. CPU preflight checks checkpoint model, classes, dataset root, and annotation fingerprints before creating a lock or writing config/report metadata. Old seven-class checkpoints are rejected without changing existing metadata. Fresh runs refuse outputs containing metrics.jsonl, checkpoint.pth, training_pending.pth, or best.pth and require --resume or a new output.

Each fresh model must load its complete COCO pretrained detector. Only classification or category embedding tensors with incompatible shapes are reset. DN preserves the class-independent final query-content embedding row. RT-DETR uses its native model, criterion, and postprocessor built from `models/rtdetr/v1_base/rtdetr_native.yml`; its losses are already weighted by the native criterion. RT input is 0–1, other official models use ImageNet normalization. RT postprocessor needs original size `[width,height]`; the adapter converts from the common dataset `[height,width]` ordering.

Before each evaluation, `training_pending.pth` atomically saves model, EMA, optimizer, scheduler, scaler, epoch, updates, and all RNG states. The evaluator uses up to three fresh CPU processes. If all fail, resume from `training_pending.pth` to finish that same epoch evaluation without training again:

```bash
bash scripts/train.sh detr --resume outputs/weld_only/detr_r50_1280_120ep/training_pending.pth
```

`checkpoint.pth` is the last fully trained and evaluated epoch; `best.pth` uses mAP50–95. Resume uses the original experiment output unless `--output` is explicitly given. A new output requires the original best checkpoint if one already existed.

Validation records (written to the server `reports/weld_only/checks/` by `common/checks/`) are `cpu_validation_<model>.json`, `gpu_smoke_status.json`, `gpu_pending_resume_validation.json`, `cpu_recovery_validation.json`, and consolidated `detr_adapter_readiness.json`. Six GPU probes completed with actual optimizer updates, finite loss/predictions, 16 validation images, strict checkpoint reload, and peak reserved memory below 24 GiB. The pending-recovery probe deliberately failed evaluation and then successfully resumed without duplicate training or metrics.
