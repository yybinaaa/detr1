from pathlib import Path
import ast,copy,json,tempfile,types,random
from early_stopping import metric_early_stopping_state as state

def rows(values,start=1):return [{'epoch':i,'coco_metrics':[v]} for i,v in enumerate(values,start)]
checks=[]
def check(name,condition):
 assert condition,name
 checks.append(name)
flat=rows([.5]*21)
check('19 stalls continue',not state(flat[:20])['should_stop'])
check('20 stalls stop',state(flat)['should_stop'] and state(flat)['epochs_without_improvement']==20)
check('ties do not reset',state(flat)['best_epoch']==1)
improved=rows([.5]*20+[.6]+[.6]*19)
check('improvement resets counter',state(improved)['best_epoch']==21 and not state(improved)['should_stop'])
check('20 after new best stop',state(improved+rows([.6],41))['should_stop'])
check('disabled option',not state(rows([.5]*100),0)['should_stop'])
seed=json.loads(json.dumps(state(flat[:18])))
check('full-history resume counts once',state(flat,20,seed)==state(flat))
check('counter-only resume',state(flat[18:],20,seed)==state(flat))
for name,bad in [('nonfinite',rows([float('nan')])),('duplicate',[flat[0],flat[0]])]:
 try:state(bad)
 except ValueError:checks.append('reject '+name)
 else:raise AssertionError(name)
source=Path(__file__).with_name('train.py');tree=ast.parse(source.read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='finalize_epoch')
with tempfile.TemporaryDirectory(prefix='early_stop_test_') as tmp:
 out=Path(tmp);history=rows([.5]*20);(out/'metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in history));(out/'best.pth').write_text('best-preserved');(out/'training_pending.pth').write_text('pending')
 writes=[]
 def save(obj,path):writes.append((path.name,copy.deepcopy(obj)))
 fake_torch=types.SimpleNamespace(get_rng_state=lambda:0,cuda=types.SimpleNamespace(get_rng_state_all=lambda:[]))
 ns={'evaluate':lambda *args:([.5]*12,349),'json':json,'random':random,'np':types.SimpleNamespace(random=types.SimpleNamespace(get_state=lambda:0)),'torch':fake_torch,'atomic_save':save,'metric_early_stopping_state':state}
 exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),ns)
 ck={'epoch':20,'config':{'early_stop_patience':20},'training_stats':{'train_images':1860},'early_stopping':state(history)}
 cli=types.SimpleNamespace(model='detr',max_val_images=0,early_stop_patience=20)
 ns['finalize_epoch'](ck,cli,None,None,None,None,out,.5)
 check('checkpoint carries stop counter',ck['early_stopping']['should_stop'] and ck['early_stopping']['epochs_without_improvement']==20)
 check('best preserved',(out/'best.pth').read_text()=='best-preserved' and not any(p=='best.pth' for p,_ in writes))
 check('pending removed',not (out/'training_pending.pth').exists())
 ns['finalize_epoch'](ck,cli,None,None,None,None,out,.5)
 check('pending replay idempotent',len((out/'metrics.jsonl').read_text().splitlines())==21 and ck['early_stopping']['epochs_without_improvement']==20)
for f in ['train.py','run_queue.py','early_stopping.py']:ast.parse(source.with_name(f).read_text())
report={'status':'success','checks':checks,'count':len(checks),'gpu_used':False}
p=source.parents[2]/'reports/weld_only/early_stopping_change_20261001/cpu_validation.json';p.write_text(json.dumps(report,indent=2));print('CPU_EARLY_STOP_TESTS',report)
