from pathlib import Path
import ast,json
b=Path(__file__).resolve().parent;p=b/'train.py';s=p.read_text()
def replace(old,new):
 global s
 if s.count(old)!=1:raise RuntimeError('Patch anchor count: '+old[:100])
 s=s.replace(old,new,1)
replace('import json, math, os, random, re, subprocess, sys, time, traceback','import json, math, os, random, re, subprocess, sys, time, traceback, signal\nfrom early_stopping import metric_early_stopping_state')
a=s.index('def finalize_epoch(');z=s.index('\ndef preflight_output(',a)
s=s[:a]+'''def finalize_epoch(checkpoint,cli,ema,post,vloader,args,out,best):
    metrics,nval=evaluate(cli.model,ema,post,vloader,args,out,cli.max_val_images)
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
    atomic_save(checkpoint,out/'checkpoint.pth')
    if improved:atomic_save(checkpoint,out/'best.pth')
    if (epoch+1)%10==0:atomic_save(checkpoint,out/('checkpoint_%04d.pth'%(epoch+1)))
    if not duplicate:
        with path.open('a') as f:f.write(json.dumps(row)+'\\n')
    (out/'training_pending.pth').unlink(missing_ok=True)
    print('EPOCH_COMPLETE',json.dumps(row),flush=True)
    return best
''' + s[z:]
replace('    p.add_argument("--epochs",type=int)','    p.add_argument("--epochs",type=int)\n    p.add_argument("--early-stop-patience",type=int)')
replace('    if cli.epochs is not None:cfg["epochs"]=cli.epochs','    if cli.epochs is not None:cfg["epochs"]=cli.epochs\n    cfg.setdefault("early_stop_patience",20)\n    if cli.early_stop_patience is not None:cfg["early_stop_patience"]=cli.early_stop_patience\n    if cfg["early_stop_patience"]<0:raise ValueError("Early stopping patience must be nonnegative")\n    cli.early_stop_patience=int(cfg["early_stop_patience"])\n    cfg["early_stopping_metric"]="validation_COCO_mAP50_95"')
replace('        updates=0;best=-1.0;start_epoch=0;pending_epoch=None','        updates=0;best=-1.0;start_epoch=0;pending_epoch=None\n        stopping=metric_early_stopping_state([],cli.early_stop_patience);completed_epochs=0')
replace('            if ck.get("evaluation_pending",False):pending_epoch=ck','            if ck.get("evaluation_pending",False):pending_epoch=ck\n            completed_epochs=ck["epoch"]+(0 if pending_epoch is not None else 1)\n            history_path=out/"metrics.jsonl"\n            if not history_path.exists():history_path=resume_path.parent/"metrics.jsonl"\n            history=[json.loads(line) for line in history_path.read_text().splitlines() if line.strip()] if history_path.exists() else []\n            if history and history_path.parent==out and history[-1]["epoch"]>completed_epochs:\n                raise ValueError("Resume checkpoint is older than existing validation history")\n            history=[row for row in history if row["epoch"]<=completed_epochs]\n            if completed_epochs and not history and not ck.get("early_stopping"):\n                raise ValueError("Early stopping resume requires validation history or checkpoint counter")\n            stopping=metric_early_stopping_state(history,cli.early_stop_patience,ck.get("early_stopping"))')
replace("                best=finalize_epoch(pending_epoch,cli,ema,post,vloader,args,out,best)","                pending_epoch['early_stopping']=stopping\n                best=finalize_epoch(pending_epoch,cli,ema,post,vloader,args,out,best)\n                stopping=pending_epoch['early_stopping'];completed_epochs=pending_epoch['epoch']+1")
replace('            for epoch in range(start_epoch,cfg["epochs"]):','            for epoch in range(start_epoch,cfg["epochs"]):\n                if stopping["should_stop"]:\n                    print("EARLY_STOP",json.dumps(stopping),flush=True);break')
replace('                checkpoint.update(evaluation_pending=True,training_stats={','                checkpoint.update(early_stopping=dict(stopping),evaluation_pending=True,training_stats={')
replace('                best=finalize_epoch(checkpoint,cli,ema,post,vloader,args,out,best)','                best=finalize_epoch(checkpoint,cli,ema,post,vloader,args,out,best)\n                stopping=checkpoint["early_stopping"];completed_epochs=epoch+1')
replace('            report.update(last_epoch=cfg["epochs"],best_ap=best,checkpoint_strict_reload=True,optimizer_updates=updates)','            early_stopped=stopping["should_stop"] and completed_epochs<cfg["epochs"]\n            report.update(last_epoch=completed_epochs,epochs_completed=completed_epochs,requested_epochs=cfg["epochs"],\n                          best_ap=best,best_epoch=stopping["best_epoch"],checkpoint_strict_reload=True,optimizer_updates=updates,\n                          training_completed=True,early_stopped=early_stopped,early_stopping=stopping,\n                          stop_reason="early_stopping" if early_stopped else "max_epochs")')
replace('if __name__=="__main__":main()','if __name__=="__main__":\n    def interrupted(signum,frame):raise KeyboardInterrupt(f"Signal {signum}")\n    signal.signal(signal.SIGTERM,interrupted)\n    main()')
ast.parse(s);p.write_text(s)
for name in ['rtdetr','detr','deformable_detr','dab_detr','dn_detr','dino']:
 p=b/'configs'/f'{name}.json';d=json.loads(p.read_text());d.update(early_stop_patience=20,early_stopping_metric='validation_COCO_mAP50_95');p.write_text(json.dumps(d,indent=2))
print('TRAIN_AND_SIX_CONFIGS_PATCHED')
