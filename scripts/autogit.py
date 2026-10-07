#!/usr/bin/env python
"""训练前后自动提交到 Git。

snapshot：训练开始前提交工作区内未提交的代码改动，并记录本次训练对应的 commit。
publish ：训练结束后把输出目录中的小体积结果文件复制到 results/ 并提交、推送。

Git 出错只打印警告，不影响训练。设置 AUTOGIT=0 可整体关闭；AUTOGIT_PUSH=0 只提交不推送。
"""
from pathlib import Path
import argparse,collections,datetime,json,os,shutil,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[1]
SUFFIXES={'.json','.jsonl','.csv','.md','.txt','.yaml','.yml','.log','.png'}
MAX_BYTES=int(os.environ.get('AUTOGIT_MAX_MB','20'))*1024*1024
SKIP_NAMES={'validation_predictions.json'}
LOG_HEAD=int(os.environ.get('AUTOGIT_LOG_HEAD','200'))
LOG_TAIL=int(os.environ.get('AUTOGIT_LOG_TAIL','5000'))

def warn(*args):print('AUTOGIT_WARN',*args,file=sys.stderr,flush=True)
def git(*args,check=True):
    r=subprocess.run(['git','-C',str(ROOT),*args],capture_output=True,text=True)
    if check and r.returncode:raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.strip()
def enabled():
    if os.environ.get('AUTOGIT','1')=='0':return False
    if subprocess.run(['git','-C',str(ROOT),'rev-parse','--is-inside-work-tree'],capture_output=True).returncode:
        warn(f'{ROOT} 不是 Git 仓库，跳过自动提交');return False
    return True
def commit(message,paths=None):
    git('add','-A',*(['--',*map(str,paths)] if paths else []))
    if not git('diff','--cached','--name-only'):return False
    git('commit','-q','-m',message);return True
def push():
    if os.environ.get('AUTOGIT_PUSH','1')=='0':return
    branch=git('rev-parse','--abbrev-ref','HEAD')
    for delay in (0,2,4,8,16):
        time.sleep(delay)
        if subprocess.run(['git','-C',str(ROOT),'push','-q','origin',branch],capture_output=True).returncode==0:return
    warn(f'推送 {branch} 失败，提交已保留在本地，联网后执行 git push')
def run_name(model,output):
    """训练输出目录的绝对路径；相对路径按仓库根目录解析。"""
    if output:return ROOT/output
    return ROOT/'outputs/weld_only'/('yolo26n_1280_120ep' if model=='yolo' else f'{model}_r50_1280_120ep')

def snapshot(a):
    entries=subprocess.run(['git','-C',str(ROOT),'status','--porcelain','-z','--untracked-files=all'],capture_output=True,text=True,check=True).stdout.split('\0')
    files=[e[3:] for e in entries if len(e)>3 and e[2]==' ']
    if files:
        large=[f for f in files if (ROOT/f).is_file() and (ROOT/f).stat().st_size>MAX_BYTES]
        if large:raise RuntimeError('未提交改动中有大文件，请加入 .gitignore 或手动处理后再训练：'+', '.join(large))
        body='\n'.join(f'- {f}' for f in files[:50])+('\n- ...' if len(files)>50 else '')
        commit(f'chore(snapshot): 训练 {a.label} 前自动提交未提交改动\n\n{body}')
        print('AUTOGIT_SNAPSHOT',git('rev-parse','--short','HEAD'),flush=True)
        push()
    if a.output:
        out=(ROOT/a.output);out.mkdir(parents=True,exist_ok=True)
        with (out/'git_commits.jsonl').open('a') as f:
            f.write(json.dumps({'commit':git('rev-parse','HEAD'),'branch':git('rev-parse','--abbrev-ref','HEAD'),
                'label':a.label,'recorded_at':datetime.datetime.now(datetime.timezone.utc).isoformat()},ensure_ascii=False)+'\n')

def copy_log(src,target):
    """日志去掉进度条的回车刷新，过长时只保留开头和结尾。"""
    head,tail,total=[],collections.deque(maxlen=LOG_TAIL),0
    with src.open(errors='replace',newline='\n') as f:
        for line in f:
            line=line.rstrip('\n').split('\r')[-1];total+=1
            if len(head)<LOG_HEAD:head.append(line)
            else:tail.append(line)
    omitted=total-len(head)-len(tail)
    marker=[f'... [autogit 省略中间 {omitted} 行，完整日志见服务器 {src}] ...'] if omitted else []
    target.write_text('\n'.join(head+marker+list(tail))+'\n')

def copy_file(src,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if src.suffix=='.log':copy_log(src,target)
    else:shutil.copy2(src,target)
    if target.stat().st_size>MAX_BYTES:target.unlink();warn(f'跳过超过 {MAX_BYTES>>20} MB 的文件 {src}');return False
    return True

def collect(src,dest):
    copied=[]
    for f in sorted(src.rglob('*')):
        rel=f.relative_to(src)
        if not f.is_file() or f.suffix not in SUFFIXES or f.name in SKIP_NAMES or f.name.endswith('_predictions.json'):continue
        if any(part.startswith('.') for part in rel.parts):continue  # 隐藏文件和 .aborted_<n> 等隐藏目录
        if f.suffix!='.log' and f.stat().st_size>MAX_BYTES:warn(f'跳过超过 {MAX_BYTES>>20} MB 的文件 {f}');continue
        target=dest/rel
        if copy_file(f,target):copied.append(target)
    return copied

def publish(a):
    dest=ROOT/a.dest;copied=[]
    for spec in a.source:
        src,_,sub=spec.partition('=');src=(ROOT/src) if not Path(src).is_absolute() else Path(src)
        if src.is_file():
            target=dest/(sub or src.name)
            if copy_file(src,target):copied.append(target)
        elif src.is_dir():copied+=collect(src,dest/sub if sub else dest)
        else:warn(f'结果来源不存在：{src}')
    if not copied:warn('没有可提交的结果文件');return
    (dest/'autogit_manifest.json').write_text(json.dumps({'code_commit':git('rev-parse','HEAD'),'published_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'sources':a.source,'files':sorted(str(p.relative_to(dest)) for p in copied)},indent=2,ensure_ascii=False))
    if commit(a.message,[dest]):print('AUTOGIT_PUBLISH',git('rev-parse','--short','HEAD'),a.dest,flush=True);push()

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('snapshot');s.add_argument('--label',required=True);s.add_argument('--output',help='追加写入 git_commits.jsonl 的输出目录')
    s.set_defaults(func=snapshot)
    q=sub.add_parser('publish');q.add_argument('--dest',required=True,help='results/ 下的目标目录')
    q.add_argument('--source',action='append',required=True,help='来源文件或目录，可写成 路径=子目录');q.add_argument('--message',required=True);q.set_defaults(func=publish)
    r=sub.add_parser('run-args',help='供 run.sh 使用：从训练参数解析出模型和输出目录');r.add_argument('model');r.add_argument('rest',nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.cmd=='run-args':
        output=next((a.rest[i+1] for i,x in enumerate(a.rest[:-1]) if x=='--output'),None)
        print(run_name(a.model,output));return
    if not enabled():return
    try:a.func(a)
    except Exception as error:warn(error)

if __name__=='__main__':main()
