from pathlib import Path
import ast
p=Path(__file__).resolve().parent/'run_queue.py';s=p.read_text()
s=s.replace('import argparse,datetime,fcntl,json,os,signal,subprocess,sys,traceback','import argparse,datetime,fcntl,json,os,signal,subprocess,sys,traceback,hashlib')
old="complete=a.resume and old.get('status') in {'success','completed'} and int(old.get('last_epoch') or old.get('epochs_completed') or 0)>=120"
new="complete=a.resume and old.get('status') in {'success','completed'} and (old.get('training_completed',False) or old.get('early_stopped',False) or int(old.get('last_epoch') or old.get('epochs_completed') or 0)>=120)"
assert s.count(old)==1;s=s.replace(old,new)
old="  run={'model':name,'output':str(out),'training_status':'success' if not complete else 'already_complete'};state['runs'].append(run);save()"
new="  finished=json.loads(reportpath.read_text())\n  run={'model':name,'output':str(out),'training_status':'early_stopped' if finished.get('early_stopped') else ('already_complete' if complete else 'success'),'last_epoch':finished.get('last_epoch'),'best_epoch':finished.get('best_epoch'),'best_ap':finished.get('best_ap'),'early_stopped':finished.get('early_stopped',False)};state['runs'].append(run);save()"
assert s.count(old)==1;s=s.replace(old,new)
old="  code=execute(profile,profile_log,'performance',name)\n  if code:"
new="  profile_report=REPORTS/'performance'/f'{name}.json'\n  previous_profile=json.loads(profile_report.read_text()) if profile_report.exists() else {}\n  reuse=False\n  if a.resume and previous_profile.get('status')=='success':\n   best_sha=hashlib.sha256(best.read_bytes()).hexdigest()\n   precisions=previous_profile.get('precisions',[])\n   reuse=len(precisions)==2 and all(x.get('status')=='success' and x.get('model_metadata',{}).get('checkpoint_sha256')==best_sha for x in precisions)\n  if reuse:print('SKIP_PROFILE_EXISTING',name,flush=True);code=0;run['performance_reused']=True\n  else:code=execute(profile,profile_log,'performance',name)\n  if code:"
assert s.count(old)==1;s=s.replace(old,new)
old='save()\ntry:\n'
new="state['max_epochs']=120\nstate['early_stopping']={'metric':'validation_COCO_mAP50_95','patience':20,'min_delta':0.0,'scope':'running_and_pending_DETR_models','after_stop':'profile_best_checkpoint_then_next_model'}\nsave()\ntry:\n"
assert s.count(old)==1;s=s.replace(old,new)
ast.parse(s);p.write_text(s);print('QUEUE_PATCHED')
