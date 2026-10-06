#!/usr/bin/env python
from pathlib import Path
import argparse,datetime,fcntl,json,os,signal,subprocess,sys,traceback,hashlib
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'benchmarks/weld_only';REPORTS=ROOT/'reports/weld_only';REPORTS.mkdir(exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--models',nargs='+',choices=['yolo','rtdetr','detr','deformable_detr','dab_detr','dn_detr','dino'],default=['yolo','rtdetr','detr','deformable_detr','dab_detr','dn_detr','dino']);a=p.parse_args()
lock=(BASE/'.queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
state={'pid':os.getpid(),'status':'running','dataset':str(ROOT/'data/weld_only'),'classes':['overlap','porosity','slag','spatter','undercut','weld'],'epochs':120,'models':a.models,'runs':[],'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat()};status=REPORTS/'queue_status.json';active=None

AUTOGIT=[sys.executable,str(ROOT/'scripts/autogit.py')];os.environ['AUTOGIT_MANAGED']='1'
ARCHIVE='results/weld_only_queue_'+state['started_at'][:10]
def autogit(*args):subprocess.call(AUTOGIT+list(args),cwd=ROOT)
def save():
 tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(status)
def stop(signum,frame):raise KeyboardInterrupt('Training queue stopped by signal')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
def execute(command,log,stage,name):
 global active
 with log.open('a') as f:
  active=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  state['current']={'model':name,'stage':stage,'pid':active.pid,'log':str(log),'command':command};save()
  code=active.wait();active=None;return code
state['max_epochs']=120
state['early_stopping']={'metric':'validation_COCO_mAP50_95','patience':20,'min_delta':0.0,'scope':'running_and_pending_DETR_models','after_stop':'profile_best_checkpoint_then_next_model'}
save()
try:
 manifest=json.loads((ROOT/'data/weld_only/dataset_manifest.json').read_text());assert manifest['num_classes']==6;assert manifest['splits']['train']['images']==1865 and manifest['splits']['val']['images']==349
 assert manifest['exact_train_val_duplicate_images_after_filter']==0
 for name in a.models:
  out=ROOT/'outputs/weld_only'/('yolo26n_1280_120ep' if name=='yolo' else f'{name}_r50_1280_120ep');out.mkdir(parents=True,exist_ok=True)
  reportpath=out/'run_report.json';old=json.loads(reportpath.read_text()) if reportpath.exists() else {}
  complete=a.resume and old.get('status') in {'success','completed'} and (old.get('training_completed',False) or old.get('early_stopped',False) or int(old.get('last_epoch') or old.get('epochs_completed') or 0)>=120)
  log=ROOT/'logs'/f'weld_only_{name}_1280_120ep.log'
  autogit('snapshot','--label',name,'--output',str(out))
  command=['bash',str(BASE/('yolo_run.sh' if name=='yolo' else 'run.sh'))]
  if name!='yolo':command.append(name)
  command+=['--output',str(out)]
  if a.resume and not complete:
   checkpoints=[out/'weights/last.pt'] if name=='yolo' else [out/'training_pending.pth',out/'checkpoint.pth']
   ck=next((x for x in checkpoints if x.exists()),None)
   if ck:command+=['--resume',str(ck)]
  if complete:print('SKIP_COMPLETED',name,flush=True)
  else:
   print('TRAIN_START',name,flush=True);code=execute(command,log,'training',name)
   if code:raise RuntimeError(f'{name} training failed with exit {code}: {log}')
  finished=json.loads(reportpath.read_text())
  run={'model':name,'output':str(out),'training_status':'early_stopped' if finished.get('early_stopped') else ('already_complete' if complete else 'success'),'last_epoch':finished.get('last_epoch'),'best_epoch':finished.get('best_epoch'),'best_ap':finished.get('best_ap'),'early_stopped':finished.get('early_stopped',False)};state['runs'].append(run);save()
  best=out/'weights/best.pt' if name=='yolo' else out/'best.pth';assert best.is_file(),best
  profile_log=ROOT/'logs'/f'weld_only_{name}_performance.log';profile=['bash',str(BASE/'profile_run.sh'),name,'--checkpoint',str(best)]
  if name=='rtdetr':profile+=['--config',str(BASE/'configs/rtdetr_native.yml')]
  profile_report=REPORTS/'performance'/f'{name}.json'
  previous_profile=json.loads(profile_report.read_text()) if profile_report.exists() else {}
  reuse=False
  if a.resume and previous_profile.get('status')=='success':
   best_sha=hashlib.sha256(best.read_bytes()).hexdigest()
   precisions=previous_profile.get('precisions',[])
   reuse=len(precisions)==2 and all(x.get('status')=='success' and x.get('model_metadata',{}).get('checkpoint_sha256')==best_sha for x in precisions)
  if reuse:print('SKIP_PROFILE_EXISTING',name,flush=True);code=0;run['performance_reused']=True
  else:code=execute(profile,profile_log,'performance',name)
  if code:
   print('PROFILE_RETRY',name,flush=True);code=execute(profile,profile_log,'performance_retry',name)
  run['performance_status']='success' if code==0 else 'failed';run['performance_log']=str(profile_log);save()
  summary_code=subprocess.call([sys.executable,str(BASE/'perf_training_summary.py')],cwd=ROOT)
  run['summary_exit_code']=summary_code;save()
  autogit('publish','--dest',ARCHIVE,'--source',f'{out}={out.name}','--source',f'{profile_log}={out.name}/performance.log','--source',f'{profile_report}=performance/{name}.json',
          *[x for f in ['experiment_metrics_summary.json','experiment_metrics_summary.csv','training_resources_summary.json','training_resources_summary.csv'] for x in ('--source',f'{REPORTS/f}=summary/{f}')],
          '--message',f"exp({name}): 归档 {out.name} 训练结果，best_ap={run['best_ap']}")
  if code:print('PROFILE_FAILED',name,'continuing training; failure retained',flush=True)
 state['status']='success' if all(x['performance_status']=='success' for x in state['runs']) else 'training_complete_with_profile_failures'
except BaseException as error:
 state.update(status='stopped' if isinstance(error,KeyboardInterrupt) else 'failed',error=repr(error),traceback=traceback.format_exc());raise
finally:
 if active and active.poll() is None:
  os.killpg(active.pid,signal.SIGTERM)
  try:active.wait(timeout=20)
  except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait()
 state['finished_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
 autogit('publish','--dest',ARCHIVE,'--source',f'{status}=queue_status.json','--message',f"exp(queue): 训练队列结束，状态 {state['status']}")
