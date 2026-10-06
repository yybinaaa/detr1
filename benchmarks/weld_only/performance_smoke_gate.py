from pathlib import Path
import subprocess,json,datetime
root=Path('/home/seu/Desktop/detr');out=root/'reports/weld_only/performance_smoke';out.mkdir(exist_ok=True)
status={'status':'running','started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'runs':[{'model':'rtdetr','exit_code':0,'report':'rtdetr.json'}]}
def save(): (out/'gate_status.json').write_text(json.dumps(status,indent=2))
save()
for name,ck in [('dino','smoke_dino_6class_v1/best.pth'),('yolo','smoke_yolo26n_1280_v2/weights/best.pt')]:
 cmd=['bash',str(root/'benchmarks/weld_only/profile_run.sh'),name,'--checkpoint',str(root/'outputs/weld_only'/ck),'--output-dir',str(out),'--warmup','20','--samples','100']
 if name=='rtdetr':cmd+=['--config',str(root/'benchmarks/weld_only/configs/rtdetr_native.yml')]
 status['current']=name;save()
 with (out/f'{name}.log').open('w') as log: code=subprocess.call(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT)
 status['runs'].append({'model':name,'exit_code':code});save()
 if code:status['status']='failed';save();raise SystemExit(code)
status['status']='success';status.pop('current',None);save()
