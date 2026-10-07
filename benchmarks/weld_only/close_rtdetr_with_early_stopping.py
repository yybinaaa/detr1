from pathlib import Path
import datetime,json,re,hashlib
import torch
from early_stopping import metric_early_stopping_state
r=Path('/home/seu/Desktop/detr');o=r/'outputs/weld_only/rtdetr_r50_1280_120ep';b=r/'reports/weld_only/early_stopping_change_20261001'
torch.set_num_threads(4)
rows=[json.loads(x) for x in (o/'metrics.jsonl').read_text().splitlines() if x.strip()];state=metric_early_stopping_state(rows,20);assert state['should_stop']
assert not (o/'training_pending.pth').exists(),'Complete pending evaluation before closure'
ck=torch.load(o/'checkpoint.pth',map_location='cpu');best=torch.load(o/'best.pth',map_location='cpu')
assert ck['epoch']+1==rows[-1]['epoch'];assert best['epoch']+1==state['best_epoch'];assert best['best_ap']==state['best_value']
assert ck['config']['classes']==['overlap','porosity','slag','spatter','undercut','weld']
for key in ['model','ema']:
 assert best[key]['decoder.enc_score_head.weight'].shape[0]==6
 assert all(torch.isfinite(v).all() for v in best[key].values() if torch.is_floating_point(v))
q=json.loads((r/'reports/weld_only/queue_status.json').read_text());assert q['status']=='stopped'
stopped_at=q['finished_at'];report=json.loads((o/'run_report.json').read_text())
report.update(status='success',training_completed=True,early_stopped=True,stop_reason='early_stopping',
              last_epoch=rows[-1]['epoch'],epochs_completed=rows[-1]['epoch'],requested_epochs=120,
              best_ap=state['best_value'],best_epoch=state['best_epoch'],optimizer_updates=ck['updates'],
              early_stopping=state,early_stopping_applied_at_epoch=rows[-1]['epoch'],
              closure_method='Stopped pre-policy process; preserved and verified complete checkpoints and validation history',
              best_checkpoint_cpu_verified=True,best_checkpoint_sha256=hashlib.sha256((o/'best.pth').read_bytes()).hexdigest(),
              finished_at=stopped_at,elapsed_seconds=(datetime.datetime.fromisoformat(stopped_at)-datetime.datetime.fromisoformat(report['started_at'])).total_seconds())
report['config']['early_stop_patience']=20;report['config']['early_stopping_metric']='validation_COCO_mAP50_95'
log=(r/'logs/weld_only_rtdetr_1280_120ep.log').read_text();peaks=[float(x) for x in re.findall(r'peak_mib ([0-9.]+)',log)]
report['peak_allocated_mib']=max(peaks) if peaks else None
report['peak_allocated_mib_source']='Cumulative PyTorch peak values recorded in original training log'
report['peak_reserved_mib']=None;report['peak_reserved_mib_missing_reason']='Original process did not persist its allocator-reserved peak before policy change termination'
if (o/'resources.json').exists():report['resources']=json.loads((o/'resources.json').read_text())
(o/'run_report.json').write_text(json.dumps(report,indent=2))
record={'requested_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'criterion':state,'completed_checkpoint_epoch':ck['epoch']+1,'best_checkpoint_epoch':best['epoch']+1,'best_checkpoint_sha256':report['best_checkpoint_sha256'],'original_queue_pid':q['pid'],'stopped_at':stopped_at,'discarded_partial_epoch':rows[-1]['epoch']+1}
(b/'rtdetr_early_stopping_applied.json').write_text(json.dumps(record,indent=2))
with (r/'logs/weld_only_rtdetr_1280_120ep.log').open('a') as f:f.write('\nUSER_EARLY_STOP '+json.dumps(record)+'\n')
print('RT_EARLY_STOPPED',state)
