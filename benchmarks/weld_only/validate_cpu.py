#!/usr/bin/env python
import argparse,importlib.util,json,torch
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args()
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('weld_train_adapter',here/'train.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
torch.set_num_threads(4)
model,criterion,post,args=m.build(a.model)
pretrained=m.load_coco_weights(a.model,model)
classes=m.dataset_classes();assert args.num_classes==len(classes)==6
logits_classes=7 if a.model=='detr' else 6
outputs={'pred_logits':torch.randn(1,900 if a.model=='dino' else 300,logits_classes),'pred_boxes':torch.rand(1,900 if a.model=='dino' else 300,4)}
pred=post['bbox'](outputs,torch.tensor([[960,1280]]))[0]
assert ((pred['labels']>=0)&(pred['labels']<6)).all()
for key in ['boxes','scores']:assert torch.isfinite(pred[key]).all()
assert criterion.num_classes==6
params=sum(v.numel() for v in model.parameters())
report={'status':'success','model':a.model,'classes':classes,'num_classes':6,'parameters':params,'pretrained':pretrained,'postprocessor_category_bounds_checked':True,'train_images':len(m.WeldDataset('train',1280,False)),'val_images':len(m.WeldDataset('val',1280,False))}
(here/f'cpu_validation_{a.model}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
