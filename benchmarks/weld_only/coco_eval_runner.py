"""Bounded fresh-process retries for COCO evaluation, using identical predictions.

The evaluator process on the training server has lately crashed on about one epoch in seven (SIGSEGV, or Python errors
such as "'int' object is not callable" that the code cannot raise), and the same file scores on the next try.
Three failures in a row stopped N1 at epoch 67 and V4 at epoch 24, so the default is 8 attempts
(COCO_EVAL_MAX_ATTEMPTS overrides it). Retrying never changes the metrics: every attempt reads the same file.
"""
import datetime,json,math,os,subprocess,sys
from pathlib import Path

def run_metrics(prediction_path,metric_path,expected_images,command=None,max_attempts=None):
    if max_attempts is None:max_attempts=int(os.environ.get('COCO_EVAL_MAX_ATTEMPTS',8))
    assert max_attempts>=1,max_attempts
    metric_path=Path(metric_path)
    if command is None:
        command=[sys.executable,str(Path(__file__).with_name('evaluate_coco_cpu.py')),
                 '--input',str(prediction_path),'--output',str(metric_path)]
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for attempt in range(1,max_attempts+1):
        metric_path.unlink(missing_ok=True)
        try:
            proc=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                text=True,timeout=300,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
            output=proc.stdout;returncode=proc.returncode
        except subprocess.TimeoutExpired as error:
            output=error.stdout or '';output=output.decode(errors='replace') if isinstance(output,bytes) else output
            output+='\nCOCO evaluation timed out after 300 seconds\n';returncode=-1
        log=metric_path.parent/f'coco_eval_{stamp}_attempt{attempt}.log'
        log.write_text(output)
        print(output,flush=True)
        if returncode==0:
            evaluation=json.loads(metric_path.read_text())
            metrics=evaluation['metrics']
            assert evaluation['images']==expected_images
            assert len(metrics)==12 and all(math.isfinite(x) for x in metrics)
            if attempt>1:print('COCO_EVAL_RECOVERED',attempt,'log',log,flush=True)
            return evaluation
        print('COCO_EVAL_FAILED_ATTEMPT',attempt,'of',max_attempts,'returncode',returncode,'log',log,flush=True)
        if attempt==max_attempts:
            raise RuntimeError(f'COCO evaluation failed after {max_attempts} fresh-process attempts; see {log}')
