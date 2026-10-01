from pathlib import Path
import json, subprocess, sys, os, hashlib

ROOT = Path(__file__).resolve().parents[1]
code = """import sys,json
from pathlib import Path
sys.path.insert(0,str(Path('benchmarks').resolve()))
import train
name=sys.argv[1];repo=Path('repos')/name;sys.path.insert(0,str(repo.resolve()))
a=train.repository_args(name,repo)
keys=['backbone','num_classes','num_queries','num_feature_levels','enc_layers','dec_layers','hidden_dim','nheads','dim_feedforward','dropout','position_embedding','aux_loss','with_box_refine','two_stage','two_stage_type','num_patterns','use_dn','scalar','dn_number','dn_labelbook_size','label_noise_scale','box_noise_scale','dn_label_noise_ratio','dn_box_noise_scale','set_cost_class','set_cost_bbox','set_cost_giou','cls_loss_coef','bbox_loss_coef','giou_loss_coef','focal_alpha','query_dim','iter_update','query_scale_type','fix_refpoints_hw','random_refpoints_xy']
print('JSON '+json.dumps({k:getattr(a,k) for k in keys if hasattr(a,k)}))
"""
records = {}
for name in ["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]:
    p = subprocess.run(
        [sys.executable, "-c", code, name],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
    records[name] = json.loads(next(x[5:] for x in p.stdout.splitlines() if x.startswith("JSON ")))
    print(name, records[name].get("num_queries"), flush=True)
rtcode = """import sys,json,torch
from pathlib import Path
sys.path.insert(0,str(Path('rtdetr_pytorch').resolve()))
from src.core import YAMLConfig
model=YAMLConfig('outputs/rtdetr_r50_weld_1280_120ep/resolved_config.yml').model
ck=torch.load('weights/rtdetr_r50vd_coco.pth',map_location='cpu');state=ck['ema']['module'] if 'ema' in ck else ck['model'];expected=model.state_dict()
matched=[k for k,v in expected.items() if k in state and v.shape==state[k].shape]
missing=[k for k in expected if k not in state];mismatch=[k for k,v in expected.items() if k in state and v.shape!=state[k].shape]
print('JSON '+json.dumps({'matched_keys':len(matched),'missing_keys':missing,'reinitialized_keys':mismatch}))
"""
p = subprocess.run(
    [sys.executable, "-c", rtcode],
    cwd=ROOT,
    capture_output=True,
    text=True,
    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    check=True,
)
records["rtdetr_coco_loading"] = json.loads(
    next(x[5:] for x in p.stdout.splitlines() if x.startswith("JSON "))
)
Path(ROOT / "reports/training_model_metadata.json").write_text(json.dumps(records, indent=2))
print("RTDETR", records["rtdetr_coco_loading"], flush=True)
