#!/usr/bin/env python
"""Six-class weld-only COCO fine-tuning adapter for six official DETR models."""
import argparse, ast, contextlib, copy, datetime, importlib.util, hashlib, shutil
import json, os, random, re, subprocess, sys, time, traceback, signal
from early_stopping import metric_early_stopping_state
from training_updates import PA18_STEP, amp_step_with_ema, hybrid_aux_gradient, record_step, restore_step, smoke_gradients
from training_updates import JPEG_STEPS, restore_jpeg_steps
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional
ROOT=Path('/home/seu/Desktop/detr')
HERE=Path(__file__).resolve().parent
DATA_ROOT=ROOT/'data/weld_only'
import numpy as np
import torch
from PIL import Image
import torchvision
from torchvision.transforms import functional as TF
torchvision.disable_beta_transforms_warning()
from torchvision.transforms import v2 as T
from torch.utils.data import Dataset,DataLoader,Subset
EXPECTED_NAMES=["overlap","porosity","slag","spatter","undercut","weld"]

@dataclass(frozen=True)
class RunPaths:
    root: Path = ROOT
    config_dir: Path = HERE
    data_root: Path = DATA_ROOT
    expected_names: tuple = tuple(EXPECTED_NAMES)


def dataset_classes(paths=RunPaths()):
    names=None
    for split in ['train','val']:
        data=json.loads((paths.data_root/'annotations'/('instances_'+split+'.json')).read_text())
        categories=sorted(data['categories'],key=lambda x:x['id'])
        assert [c['id'] for c in categories]==list(range(len(categories)))
        current=[c['name'] for c in categories]
        assert current==list(paths.expected_names),current
        if names is None:names=current
        else:assert current==names
    return names


def atomic_save(obj,path):
    temp=path.with_suffix(path.suffix+".tmp")
    torch.save(obj,temp);os.replace(temp,path)

def as_float(obj):
    if torch.is_tensor(obj): return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj,dict):return {k:as_float(v) for k,v in obj.items()}
    if isinstance(obj,tuple):return tuple(as_float(v) for v in obj)
    if isinstance(obj,list):return [as_float(v) for v in obj]
    return obj

class WeldDataset(Dataset):
    def __init__(self,split,size,training,normalize=True, *, paths=RunPaths()):
        self.split=split;self.size=size;self.training=training;self.normalize=normalize
        self.root=paths.data_root/"images"/split
        self.ann_file=paths.data_root/"annotations"/("instances_"+split+".json")
        data=json.loads(self.ann_file.read_text())
        self.names=dataset_classes(paths);assert [c["id"] for c in sorted(data["categories"],key=lambda c:c["id"])]==list(range(len(self.names)))
        self.images=data["images"];self.annotations={}
        for a in data["annotations"]:self.annotations.setdefault(a["image_id"],[]).append(a)
        self.photo=T.RandomPhotometricDistort(p=0.5)
    def __len__(self):return len(self.images)
    def __getitem__(self,index):
        info=self.images[index];w,h=info["width"],info["height"]
        with Image.open(self.root/info["file_name"]) as src:
            im=src.convert("RGB").resize((self.size,self.size),Image.Resampling.BILINEAR)
        anns=self.annotations.get(info["id"],[])
        boxes=torch.tensor([a["bbox"] for a in anns],dtype=torch.float32).reshape(-1,4)
        if len(boxes):
            boxes[:,:2]+=boxes[:,2:]/2
            boxes/=torch.tensor([w,h,w,h],dtype=torch.float32)
        if self.training:
            im=self.photo(im)
            if random.random()<0.5:
                im=TF.hflip(im)
                boxes[:,0]=1-boxes[:,0]
        image=TF.to_tensor(im)
        if self.normalize:image=TF.normalize(image,[0.485,0.456,0.406],[0.229,0.224,0.225])
        target={"boxes":boxes,"labels":torch.tensor([a["category_id"] for a in anns],dtype=torch.int64),
                "image_id":torch.tensor(info["id"]),"orig_size":torch.tensor([h,w]),
                "size":torch.tensor([self.size,self.size]),
                "area":torch.tensor([a["area"] for a in anns],dtype=torch.float32),
                "iscrowd":torch.tensor([a.get("iscrowd",0) for a in anns],dtype=torch.int64)}
        return image,target

def collate(batch):
    images,targets=zip(*batch)
    return torch.stack(images),list(targets)

def seed_worker(worker_id):
    seed=torch.initial_seed()%2**32;np.random.seed(seed);random.seed(seed)

def repository_args(name,repo,num_classes):
    if name=="dino":
        from util.slconfig import SLConfig
        cfg=SLConfig.fromfile(str(repo/"config/DINO/DINO_4scale.py"))
        args=argparse.Namespace(**dict(cfg._cfg_dict))
    else:
        tree=ast.parse((repo/"main.py").read_text())
        fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="get_args_parser")
        ns={"argparse":argparse,"np":np,"Optional":Optional}
        exec(compile(ast.Module(body=[fun],type_ignores=[]),str(repo/"main.py"),"exec"),ns)
        flags=[]
        if name in ["dab_detr","dn_detr"]:
            flags=["--modelname","dab_detr" if name=="dab_detr" else "dn_dab_detr","--coco_path",str(DATA_ROOT)]
            if name=="dn_detr":flags+=["--use_dn"]
        args=ns["get_args_parser"]().parse_args(flags)
    for k,v in dict(num_classes=num_classes,dn_labelbook_size=num_classes,device="cuda",dataset_file="coco",
                    lr=1e-4,lr_backbone=1e-5,distributed=False,rank=0,world_size=1,gpu=0,
                    coco_path=str(DATA_ROOT),amp=True,backbone_dir=str(ROOT/"weights/shared_backbone")).items():
        setattr(args,k,v)
    return args

def build(name, *, paths=RunPaths()):
    num_classes=len(dataset_classes(paths))
    if name=="rtdetr":
        if str(paths.root/'rtdetr_pytorch') not in sys.path:
            sys.path.insert(0,str(paths.root/'rtdetr_pytorch'))
        from src.core import YAMLConfig
        cfg=YAMLConfig(str(paths.config_dir/'configs/rtdetr_native.yml'))
        assert cfg.yaml_cfg['num_classes']==num_classes
        assert not cfg.yaml_cfg.get('remap_mscoco_category',False)
        model,criterion,post=cfg.model,cfg.criterion,cfg.postprocessor
        assert criterion.num_classes==num_classes and post.num_classes==num_classes
        assert model.decoder.num_classes==num_classes
        return model,criterion,{'bbox':post},argparse.Namespace(num_classes=num_classes,native_config=str(paths.config_dir/'configs/rtdetr_native.yml'))
    repo=ROOT/"repos"/name
    ops="dino" if name=="dino" else "deformable_detr"
    sys.path.insert(0,str(ROOT/"benchmarks/ops"/ops));sys.path.insert(0,str(repo))
    args=repository_args(name,repo,num_classes)
    import models
    fn={"detr":"build_model","deformable_detr":"build_model","dab_detr":"build_DABDETR",
        "dn_detr":"build_DABDETR","dino":"build_dino"}[name]
    model,criterion,postprocessors=getattr(models,fn)(args)
    assert criterion.num_classes==num_classes
    if hasattr(model,"num_classes"):assert model.num_classes==num_classes
    if name=="dino":assert args.dn_labelbook_size==num_classes and model.label_enc.num_embeddings==num_classes+1
    if name=="dn_detr":assert model.label_enc.num_embeddings==num_classes+1
    return model,criterion,postprocessors,args

def forward(name,model,images,targets,args,training):
    if name=="dn_detr":
        dn=(targets,args.scalar,args.label_noise_scale,args.box_noise_scale,args.num_patterns) if training else args.num_patterns
        outputs,extra=model(images,dn_args=dn)
        return outputs,extra
    if name in ["dino","rtdetr"]:return model(images,targets if training else None),None
    return model(images),None

def loss_for(name,criterion,outputs,targets,extra):
    with torch.cuda.amp.autocast(enabled=False):
        outputs=as_float(outputs);extra=as_float(extra)
        return criterion(outputs,targets,extra) if name=="dn_detr" else criterion(outputs,targets)

def evaluate(name,model,post,loader,args,out,max_images):
    model.eval();results=[];ids=[]
    with torch.inference_mode():
        for step,(images,targets) in enumerate(loader):
            if max_images and len(ids)>=max_images:break
            if max_images and len(ids)+len(targets)>max_images:
                keep=max_images-len(ids);images=images[:keep];targets=targets[:keep]
            images=images.cuda(non_blocking=True)
            with torch.cuda.amp.autocast(enabled=False):
                outputs,_=forward(name,model,images,None,args,False)
            sizes=torch.stack([t["orig_size"] for t in targets]).cuda()
            if name=="rtdetr":sizes=sizes[:,[1,0]]
            detections=post["bbox"](as_float(outputs),sizes)
            for target,pred in zip(targets,detections):
                image_id=int(target["image_id"]);ids.append(image_id)
                boxes=pred["boxes"].detach().float().cpu()
                boxes[:,2:]-=boxes[:,:2]
                scores=pred["scores"].detach().float().cpu()
                labels=pred["labels"].detach().cpu()
                assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
                assert ((labels>=0)&(labels<args.num_classes)).all()
                results.extend({"image_id":image_id,"category_id":int(label),"bbox":box.tolist(),"score":float(score)}
                               for box,score,label in zip(boxes,scores,labels))
            if step%25==0:print("VALIDATION",len(ids),flush=True)
    assert ids and len(ids)==len(set(ids))
    prediction_path=out/'validation_predictions.json'
    prediction_path.write_text(json.dumps({'ids':ids,'results':results}))
    metric_path=out/'validation_metrics.json'
    from coco_eval_runner import run_metrics
    evaluation=run_metrics(prediction_path,metric_path,len(ids))
    metrics=evaluation['metrics']
    return metrics,len(ids)

def class_parameter(name,key):
    tokens=['score_head','denoising_class_embed'] if name=='rtdetr' else ['class_embed','label_enc','labelbook']
    return any(token in key for token in tokens)

def load_coco_weights(name,model):
    path=ROOT/'weights/rtdetr_r50vd_coco.pth' if name=='rtdetr' else ROOT/'weights'/name/'coco_r50.pth'
    ck=torch.load(path,map_location='cpu')
    state=ck['ema']['module'] if name=='rtdetr' and 'ema' in ck and isinstance(ck['ema'],dict) and 'module' in ck['ema'] else ck.get('model',ck)
    state={k.removeprefix('module.'):v for k,v in state.items()}
    current=model.state_dict()
    unexpected_source=[k for k in state if k not in current]
    assert not unexpected_source,unexpected_source
    matched={k:v for k,v in state.items() if k in current and current[k].shape==v.shape}
    mismatched=[k for k in state if k in current and current[k].shape!=state[k].shape]
    assert matched and all(class_parameter(name,k) for k in mismatched),mismatched
    missing,unexpected=model.load_state_dict(matched,strict=False)
    assert not unexpected and all(class_parameter(name,k) for k in missing),(missing,unexpected)
    report={'type':'COCO full detector','path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'matched_keys':len(matched),'reinitialized_keys':list(missing)}
    if name=='dn_detr' and 'label_enc.weight' in missing:
        with torch.no_grad():model.label_enc.weight[-1].copy_(state['label_enc.weight'][-1])
        report['preserved_matching_query_embedding']={'source_row':state['label_enc.weight'].shape[0]-1,'target_row':model.label_enc.weight.shape[0]-1}
    return report

def training_loss(name,criterion,losses):
    # RT-DETR criterion returns already weighted primary, auxiliary, and DN losses.
    return sum(losses.values()) if name=='rtdetr' else sum(losses[k]*criterion.weight_dict[k] for k in losses if k in criterion.weight_dict)

def make_checkpoint(epoch,model,ema,optimizer,scheduler,scaler,updates,best,cfg):
    return {'model':model.state_dict(),'ema':ema.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'updates':updates,'best_ap':best,'config':cfg,'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()}

def finalize_epoch(checkpoint,cli,ema,post,vloader,args,out,best, *, evaluator=None):
    validation_started = time.monotonic() if 'pa18_elapsed_seconds' in checkpoint else None
    metrics,nval=(evaluator or evaluate)(cli.model,ema,post,vloader,args,out,cli.max_val_images)
    epoch=checkpoint['epoch'];improved=metrics[0]>best;best=max(best,metrics[0])
    row={'epoch':epoch+1,**checkpoint['training_stats'],'val_images':nval,'coco_metrics':metrics,'best_ap':best}
    path=out/'metrics.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    assert not any(r['epoch']>epoch+1 for r in rows),'Metrics contain later epochs than resumed checkpoint'
    duplicate=bool(rows and rows[-1]['epoch']==epoch+1)
    if duplicate:assert rows[-1]['coco_metrics']==metrics,'Pending recovery metrics differ from recorded epoch'
    else:rows.append(row)
    patience=int(getattr(cli,'early_stop_patience',checkpoint['config'].get('early_stop_patience',20)))
    stopping=metric_early_stopping_state(rows,patience,checkpoint.get('early_stopping'))
    row['early_stopping']=stopping
    checkpoint.update(best_ap=best,evaluation_pending=False,evaluation_metrics=metrics,early_stopping=stopping,
                      rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all())
    if validation_started is not None:
        checkpoint['pa18_elapsed_seconds'] += time.monotonic() - validation_started
    atomic_save(checkpoint,out/'checkpoint.pth')
    if improved:
        atomic_save(checkpoint,out/'best.pth')
        best_predictions=out/'best_validation_predictions.json'
        best_metrics=out/'best_validation_metrics.json'
        for source,target in [(out/'validation_predictions.json',best_predictions),(out/'validation_metrics.json',best_metrics)]:
            temporary=target.with_suffix(target.suffix+'.tmp');shutil.copyfile(source,temporary);temporary.replace(target)
        provenance={'model':cli.model,'seed':checkpoint['config']['seed'],'epoch':epoch+1,
                    'prediction_source':'training_time_best_epoch_EMA_evaluation',
                    'checkpoint_sha256':hashlib.sha256((out/'best.pth').read_bytes()).hexdigest(),
                    'validation_annotation_sha256':checkpoint['config']['annotations_sha256']['instances_val.json'],
                    'predictions_sha256':hashlib.sha256(best_predictions.read_bytes()).hexdigest(),
                    'metrics_sha256':hashlib.sha256(best_metrics.read_bytes()).hexdigest()}
        provenance_path=out/'best_validation_provenance.json';temporary=provenance_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(provenance,indent=2));temporary.replace(provenance_path)
    if (epoch+1)%10==0:atomic_save(checkpoint,out/('checkpoint_%04d.pth'%(epoch+1)))
    if not duplicate:
        with path.open('a') as f:f.write(json.dumps(row)+'\n')
    (out/'training_pending.pth').unlink(missing_ok=True)
    print('EPOCH_COMPLETE',json.dumps(row),flush=True)
    return best

def preflight_output(out,resume,model_name,classes, *, paths=RunPaths()):
    """Validate recovery on CPU before touching output metadata or CUDA state."""
    out=Path(out)
    if not resume:
        found=[name for name in ['metrics.jsonl','checkpoint.pth','training_pending.pth','best.pth'] if (out/name).exists()]
        if found:raise RuntimeError('Output already contains training state ('+', '.join(found)+'); use --resume or a new --output.')
        return None
    resume_path=paths.root/Path(resume)
    checkpoint=torch.load(resume_path,map_location='cpu')
    checkpoint_cfg=checkpoint.get('config',{})
    if checkpoint_cfg.get('model')!=model_name:raise ValueError('Checkpoint model mismatch')
    if checkpoint_cfg.get('classes')!=classes:raise ValueError('Checkpoint classes mismatch')
    if checkpoint_cfg.get('dataset_root')!=str(paths.data_root):raise ValueError('Checkpoint dataset root mismatch')
    current_sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (paths.data_root/'annotations').glob('instances_*.json')}
    if checkpoint_cfg.get('annotations_sha256')!=current_sha:raise ValueError('Checkpoint dataset fingerprint mismatch')
    return checkpoint

def make_optimizer(model, cfg):
    groups = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            lr = cfg["lr_backbone"] if "backbone" in name else cfg["lr"]
            zero_decay = any(re.search(pattern, name) for pattern in cfg["zero_decay_patterns"])
            decay = 0.0 if zero_decay else cfg["weight_decay"]
            groups.setdefault((lr, decay), []).append(param)
    parameters = [{"params": params, "lr": lr, "weight_decay": decay} for (lr, decay), params in groups.items()]
    return torch.optim.AdamW(parameters, lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"])


@dataclass
class TrainingHooks:
    """One run's dependencies. The standalone CLI keeps the six-class weld defaults."""
    paths: RunPaths = RunPaths()
    dataset: Callable = WeldDataset
    loader: Callable = DataLoader
    build: Callable = build
    load_coco_weights: Callable = load_coco_weights
    forward: Callable = forward
    loss_for: Callable = loss_for
    evaluate: Callable = evaluate
    amp_step_with_ema: Callable = amp_step_with_ema
    preflight_output: Callable = preflight_output


def main(argv=None, *, hooks=None):
    import fcntl
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True,choices=["rtdetr","detr","deformable_detr","dab_detr","dn_detr","dino"])
    p.add_argument("--epochs",type=int)
    p.add_argument("--early-stop-patience",type=int)
    p.add_argument("--batch-size",type=int)
    p.add_argument("--seed",type=int,help="Random seed for an independent COCO-initialized run")
    p.add_argument("--output")
    p.add_argument("--resume")
    p.add_argument("--init",choices=["coco", "pa18_ema"])
    p.add_argument("--max-train-batches",type=int,default=0)
    p.add_argument("--max-val-images",type=int,default=0)
    p.add_argument("--eval-only",action="store_true")
    command = list(sys.argv if argv is None else argv)
    cli=p.parse_args(command[1:])
    hooks = hooks or TrainingHooks()
    paths = hooks.paths
    NAMES=dataset_classes(paths)
    cfg=json.loads((paths.config_dir/"configs"/(cli.model+".json")).read_text())
    if cli.seed is not None:cfg["seed"]=cli.seed
    if not 0<=cfg["seed"]<2**32:raise ValueError("Seed must be in [0, 2**32)")
    if cli.epochs is not None:cfg["epochs"]=cli.epochs
    cfg.setdefault("early_stop_patience",20)
    if cli.early_stop_patience is not None:cfg["early_stop_patience"]=cli.early_stop_patience
    if cfg["early_stop_patience"]<0:raise ValueError("Early stopping patience must be nonnegative")
    cli.early_stop_patience=int(cfg["early_stop_patience"])
    cfg["early_stopping_metric"]="validation_COCO_mAP50_95"
    if cli.batch_size is not None:cfg["batch_size"]=cli.batch_size
    if cli.init is not None:cfg["initialization"]=cli.init
    pa18 = 'pa18' in cfg
    jpeg_training = 'jpeg_draft_probability' in cfg
    if pa18 != (cfg["initialization"] == "pa18_ema"):
        raise ValueError("PA18 runs require --init pa18_ema and a registered PA18 configuration")
    assert cfg["effective_batch_size"]%cfg["batch_size"]==0
    accum=cfg["effective_batch_size"]//cfg["batch_size"]
    out=paths.root/(cli.output or ("outputs/weld_only/"+cli.model+"_r50_1280_120ep"))
    resume_ck=hooks.preflight_output(out,cli.resume,cli.model,NAMES)
    if resume_ck is not None:
        resumed_seed=resume_ck["config"]["seed"]
        if cli.seed is not None and cli.seed!=resumed_seed:raise ValueError("Resume checkpoint seed mismatch; use a new output and --init coco for a new seed")
        cfg["seed"]=resumed_seed
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/".run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    repo=paths.root/'repos'/cli.model if cli.model!='rtdetr' else paths.root/'rtdetr_pytorch'
    if cli.model!='rtdetr':
        cfg['repository_commit']=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        cfg['repository_patch_sha256']=hashlib.sha256(subprocess.check_output(['git','-C',str(repo),'diff','--binary'])).hexdigest()
    else:
        cfg['repository_source']=str(repo)
        cfg['native_config_sha256']=hashlib.sha256((paths.config_dir/'configs/rtdetr_native.yml').read_bytes()).hexdigest()
        cfg['model_source_sha256']={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (repo/'src/zoo/rtdetr').glob('*.py')}
    cfg['annotations_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (paths.data_root/'annotations').glob('instances_*.json')}
    cfg["dataset_images"]={split:len(json.loads((paths.data_root/"annotations"/("instances_"+split+".json")).read_text())["images"]) for split in ["train","val"]}
    cfg.update(model=cli.model,gradient_accumulation=accum,max_train_batches=cli.max_train_batches,
               max_val_images=cli.max_val_images,output=str(out),classes=NAMES,num_classes=len(NAMES),dataset_root=str(paths.data_root),experiment="weld_only_six_classes",command=command)
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    random.seed(cfg["seed"]);np.random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"]);torch.cuda.manual_seed_all(cfg["seed"])
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    assert torch.cuda.is_available()
    report={"status":"running","model":cli.model,"config":cfg,"gpu":torch.cuda.get_device_name(0),"started_at":datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (out/"run_report.json").write_text(json.dumps(report,indent=2))
    mon=None;start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        model,criterion,post,args=hooks.build(cli.model)
        load_coco_weights = hooks.load_coco_weights
        (out/"upstream_args.json").write_text(json.dumps(vars(args),indent=2,default=str))
        if cfg["initialization"]=="coco" and not cli.resume:
            report['pretrained']=load_coco_weights(cli.model,model)
            report['coco_checkpoint_sha256']=report['pretrained']['sha256']
        elif pa18 and not cli.resume:
            report['pretrained'] = load_coco_weights(cli.model,model)
            report['initial_ema_sha256'] = report['pretrained']['sha256']
        elif cli.resume:report['pretrained']={'type':'resume_pending_load'}
        else:raise ValueError('Weld-only formal experiments require --init coco')
        model=model.cuda();criterion=criterion.cuda()
        optimizer=make_optimizer(model,cfg)
        report["optimizer_groups"]=[{"lr":g["lr"],"weight_decay":g["weight_decay"],"parameters":sum(p.numel() for p in g["params"])} for g in optimizer.param_groups]
        scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,[cfg["lr_drop"]],gamma=cfg["lr_gamma"])
        scaler=torch.cuda.amp.GradScaler(enabled=True)
        ema=copy.deepcopy(model).eval()
        for param in ema.parameters():param.requires_grad_(False)
        updates=0;best=-1.0;start_epoch=0;pending_epoch=None
        step_receipt = None
        previous_elapsed = 0.0
        jpeg_steps = {}
        jpeg_counts = dict(images=0, draft=0, reduced=0, skipped_amp=0)
        stopping=metric_early_stopping_state([],cli.early_stop_patience);completed_epochs=0
        if cli.resume:
            resume_path=paths.root/cli.resume
            ck=resume_ck
            assert ck is not None
            if pa18:
                step_receipt = restore_step(ck, resume_path, out)
                previous_elapsed = ck['pa18_elapsed_seconds']
            if jpeg_training:
                jpeg_steps = restore_jpeg_steps(ck, resume_path, out)
                jpeg_counts = ck['jpeg_counts'].copy()
            report['resumed_from']=str(resume_path)
            report['pretrained']={'type':'resume','original_initialization':ck['config']['initialization'],'path':str(resume_path)}
            if not cli.eval_only and not (out/'best.pth').exists():
                source_best=resume_path.parent/'best.pth'
                if source_best.exists():shutil.copy2(source_best,out/'best.pth')
                elif ck['best_ap']>=0:raise ValueError('Resuming into a new output requires best.pth beside the checkpoint')
            model.load_state_dict(ck["model"],strict=True);ema.load_state_dict(ck["ema"],strict=True)
            optimizer.load_state_dict(ck["optimizer"]);scheduler.load_state_dict(ck["scheduler"]);scaler.load_state_dict(ck["scaler"])
            start_epoch=ck["epoch"]+1;updates=ck["updates"];best=ck["best_ap"]
            if ck.get("evaluation_pending",False):pending_epoch=ck
            completed_epochs=ck["epoch"]+(0 if pending_epoch is not None else 1)
            history_path=out/"metrics.jsonl"
            if not history_path.exists():history_path=resume_path.parent/"metrics.jsonl"
            history=[json.loads(line) for line in history_path.read_text().splitlines() if line.strip()] if history_path.exists() else []
            if history and history_path.parent==out and history[-1]["epoch"]>completed_epochs+(1 if pending_epoch is not None else 0):
                raise ValueError("Resume checkpoint is older than existing validation history")
            history=[row for row in history if row["epoch"]<=completed_epochs]
            if completed_epochs and not history and not ck.get("early_stopping"):
                raise ValueError("Early stopping resume requires validation history or checkpoint counter")
            stopping=metric_early_stopping_state(history,cli.early_stop_patience,ck.get("early_stopping"))
            random.setstate(ck["rng_python"]);np.random.set_state(ck["rng_numpy"]);torch.set_rng_state(ck["rng_torch"]);torch.cuda.set_rng_state_all(ck["rng_cuda"])
        if jpeg_training and not cli.resume:
            jpeg_steps['0'] = record_step(out, ema, cfg, -1, 0, 0, 0., atomic_save)
        train=hooks.dataset("train",cfg["size"],True,normalize=cli.model!="rtdetr");val=hooks.dataset("val",cfg["size"],False,normalize=cli.model!="rtdetr")
        training_dataset = train
        if cli.max_train_batches:
            count=min(len(train),cli.max_train_batches*cfg["batch_size"])
            dense=sorted(range(len(train)),key=lambda i:len(train.annotations.get(train.images[i]["id"],[])),reverse=True)[:min(12,count)]
            remaining=[i for i in range(len(train)) if i not in dense]
            selected=dense+random.Random(cfg["seed"]).sample(remaining,count-len(dense))
            train=Subset(train,selected)
            report["smoke_selection"]={"images":count,"densest_images_included":len(dense)}
        # Each PA18 epoch reconstructs its workers from the same seed across arms and restarts.
        # A separate validation generator also keeps evaluation out of the model's RNG stream.
        train_generator = torch.Generator() if pa18 else None
        val_generator = torch.Generator().manual_seed(cfg["seed"]) if pa18 else None
        loader=hooks.loader(train,batch_size=cfg["batch_size"],shuffle=True,num_workers=cfg["workers"],
                          pin_memory=True,drop_last=True,persistent_workers=cfg["workers"]>0 and not pa18,
                          prefetch_factor=2 if cfg["workers"] else None,worker_init_fn=seed_worker,
                          generator=train_generator,collate_fn=collate)
        vloader=hooks.loader(val,batch_size=cfg["val_batch_size"],shuffle=False,num_workers=cfg["val_workers"],pin_memory=True,
                           persistent_workers=cfg["val_workers"]>0 and not pa18,prefetch_factor=2 if cfg["val_workers"] else None,
                           generator=val_generator,collate_fn=collate)
        mon=subprocess.Popen([sys.executable,str(paths.root/"scripts/resource_monitor.py"),"--pid",str(os.getpid()),"--output",str(out/"resources.json")],stdin=subprocess.DEVNULL)
        if cli.eval_only:
            if not cli.resume:raise ValueError("--eval-only requires --resume")
            metrics,nval=hooks.evaluate(cli.model,ema,post,vloader,args,out,cli.max_val_images)
            report.update(metrics=metrics,val_images=nval)
        else:
            if pending_epoch is not None:
                print('RESUME_PENDING_EVALUATION',pending_epoch['epoch']+1,flush=True)
                pending_epoch['early_stopping']=stopping
                best=finalize_epoch(pending_epoch,cli,ema,post,vloader,args,out,best,evaluator=hooks.evaluate)
                stopping=pending_epoch['early_stopping'];completed_epochs=pending_epoch['epoch']+1
            for epoch in range(start_epoch,cfg["epochs"]):
                if jpeg_training and updates == JPEG_STEPS[-1]:
                    break
                if stopping["should_stop"]:
                    print("EARLY_STOP",json.dumps(stopping),flush=True);break
                model.train();criterion.train();optimizer.zero_grad(set_to_none=True)
                if pa18:
                    train_generator.manual_seed(cfg["seed"] + epoch)
                if jpeg_training:
                    training_dataset.epoch = epoch
                nsteps=len(loader)-(len(loader)%accum)
                if cli.max_train_batches:nsteps=min(nsteps,cli.max_train_batches-(cli.max_train_batches%accum))
                assert nsteps>0
                loss_sum=0.;steps_updated=0
                for step,(images,targets) in enumerate(loader):
                    if step>=nsteps:break
                    if jpeg_training:
                        views = torch.stack([target.pop('jpeg_view') for target in targets])
                        jpeg_counts['images'] += len(targets)
                        jpeg_counts['draft'] += int(views[:, 0].sum())
                        jpeg_counts['reduced'] += int(views[:, 1].sum())
                    assert images.is_pinned() and images.shape[1:]==(3,cfg["size"],cfg["size"])
                    images=images.cuda(non_blocking=True);targets=[{k:v.cuda(non_blocking=True) for k,v in t.items()} for t in targets]
                    with torch.cuda.amp.autocast(enabled=True):
                        outputs,extra=hooks.forward(cli.model,model,images,targets,args,True)
                    losses=hooks.loss_for(cli.model,criterion,outputs,targets,extra)
                    loss=training_loss(cli.model,criterion,losses)
                    if not torch.isfinite(loss):raise RuntimeError("Non-finite training loss")
                    loss_sum+=float(loss.detach())
                    smoke_check = pa18 and cli.max_train_batches and updates == 0 and (step+1)%accum == 0
                    hybrid_grad = None
                    if smoke_check and cfg["pa18"]["method"] == "hybrid":
                        hybrid_grad = hybrid_aux_gradient(model, losses)
                    scaler.scale(loss/accum).backward()
                    if (step+1)%accum==0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["clip_max_norm"])
                        old_updates = updates
                        updates = hooks.amp_step_with_ema(optimizer, scaler, model, ema, updates, cfg)
                        if jpeg_training and updates == old_updates:
                            jpeg_counts['skipped_amp'] += 1
                        if updates > old_updates:
                            steps_updated += 1
                            if jpeg_training and updates == 100:
                                projection = {'optimizer_updates': updates, 'images': jpeg_counts['images'],
                                              'elapsed_seconds': previous_elapsed + time.monotonic() - start,
                                              'disk_free_bytes': shutil.disk_usage(out).free}
                                projection['estimated_total_seconds'] = projection['elapsed_seconds'] * JPEG_STEPS[-1] / updates
                                (out/'jpeg_first100.json').write_text(json.dumps(projection))
                            if jpeg_training and updates in JPEG_STEPS:
                                jpeg_steps[str(updates)] = record_step(out, ema, cfg, epoch, step + 1, updates,
                                                                       previous_elapsed + time.monotonic() - start, atomic_save)
                            if smoke_check:
                                evidence = smoke_gradients(model, hooks.forward.pa18_teacher(), losses, cfg["pa18"]["method"], hybrid_grad)
                                evidence.update(optimizer_updates=updates, epoch=epoch, microbatch_in_epoch=step+1)
                                (out/"pa18_smoke_gradients.json").write_text(json.dumps(evidence, indent=2))
                                if not evidence["passed"]:
                                    raise ValueError("PA18 smoke gradient/loss check failed; see pa18_smoke_gradients.json")
                            if pa18 and updates == PA18_STEP:
                                step_receipt = record_step(out, ema, cfg, epoch, step + 1, updates,
                                                           previous_elapsed + time.monotonic() - start, atomic_save)
                                print("PA18_EQUAL_BUDGET_EMA", json.dumps(step_receipt), flush=True)
                        optimizer.zero_grad(set_to_none=True)
                        if jpeg_training and updates == JPEG_STEPS[-1]:
                            nsteps = step + 1
                            break
                    if step%10==0 or step+1==nsteps:print("TRAIN",epoch+1,step+1,nsteps,"loss",float(loss.detach()),"peak_mib",torch.cuda.max_memory_allocated()/2**20,flush=True)
                scheduler.step()
                checkpoint=make_checkpoint(epoch,model,ema,optimizer,scheduler,scaler,updates,best,cfg)
                if pa18:
                    checkpoint.update(pa18_step=step_receipt, pa18_elapsed_seconds=previous_elapsed + time.monotonic() - start)
                if jpeg_training:
                    checkpoint.update(jpeg_steps=jpeg_steps.copy(), jpeg_counts=jpeg_counts.copy())
                checkpoint.update(early_stopping=dict(stopping),evaluation_pending=True,training_stats={"train_loss":loss_sum/nsteps,"train_images":nsteps*cfg["batch_size"],"train_batches":nsteps,"optimizer_updates":steps_updated,"total_updates":updates})
                if pa18 and hasattr(hooks.loss_for, 'pop_counts'):
                    checkpoint['training_stats']['pa18_counts'] = hooks.loss_for.pop_counts()
                atomic_save(checkpoint,out/"training_pending.pth")
                print("TRAINING_STATE_SAVED_BEFORE_EVALUATION",epoch+1,flush=True)
                best=finalize_epoch(checkpoint,cli,ema,post,vloader,args,out,best,evaluator=hooks.evaluate)
                stopping=checkpoint["early_stopping"];completed_epochs=epoch+1
            torch.cuda.synchronize()
            assert updates>0
            ck=torch.load(out/"best.pth",map_location="cpu")
            model.load_state_dict(ck["model"],strict=True)
            assert all(torch.isfinite(v).all() for v in ck["model"].values() if torch.is_floating_point(v))
            early_stopped=stopping["should_stop"] and completed_epochs<cfg["epochs"]
            report.update(last_epoch=completed_epochs,epochs_completed=completed_epochs,requested_epochs=cfg["epochs"],
                          best_ap=best,best_epoch=stopping["best_epoch"],checkpoint_strict_reload=True,optimizer_updates=updates,
                          training_completed=True,early_stopped=early_stopped,early_stopping=stopping,
                          stop_reason="early_stopping" if early_stopped else "max_epochs")
            if jpeg_training:
                if not cli.max_train_batches and updates != JPEG_STEPS[-1]:
                    raise RuntimeError('JPEG adaptation ended before the registered 3000-update endpoint')
                report.update(jpeg_steps=jpeg_steps, jpeg_counts=jpeg_counts,
                              stop_reason='fixed_updates' if updates == JPEG_STEPS[-1] else 'smoke')
        report["status"]="success"
        if pa18:
            report.update(optimizer_updates=updates, pa18_step=step_receipt,
                          pa18_total_elapsed_seconds=previous_elapsed + time.monotonic() - start)
    except BaseException as e:
        report.update(status="failed",error=repr(e),traceback=traceback.format_exc());raise
    finally:
        if mon:
            mon.terminate()
            try:mon.wait(timeout=15)
            except subprocess.TimeoutExpired:mon.kill();mon.wait()
        report.update(elapsed_seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        if (out/"resources.json").exists():report["resources"]=json.loads((out/"resources.json").read_text())
        (out/"run_report.json").write_text(json.dumps(report,indent=2))
        print("RUN_REPORT",json.dumps({k:v for k,v in report.items() if k not in ["resources","traceback","config"]}),flush=True)
if __name__=="__main__":
    def interrupted(signum,frame):raise KeyboardInterrupt(f"Signal {signum}")
    signal.signal(signal.SIGTERM,interrupted)
    main()
