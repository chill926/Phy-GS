#!/usr/bin/env python3
"""Evaluate saved final30k renders with AlexNet LPIPS, waiting for an available GPU."""
import argparse
from collections import deque
import os
import json
import shlex
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


def wait_for_gpu(index,timeout):
    from tools.train_rgbt_scene import gpu_selection
    start=time.monotonic();next_message=0.
    while True:
        try:
            info=gpu_selection(index)
        except RuntimeError as error:
            if str(error)!='GPU {} is busy; choose another --gpu'.format(index):raise
            elapsed=time.monotonic()-start
            if elapsed>=timeout:raise RuntimeError('GPU {} stayed busy for {} seconds; existing results are retained. Rerun when available.'.format(index,timeout)) from error
            if elapsed>=next_message:
                print('[GPU WAIT] GPU{} is busy; waiting without starting a GPU task ({:.0f}/{}s)'.format(index,elapsed,timeout),flush=True)
                next_message=elapsed+30
            time.sleep(min(5.,timeout-elapsed))
        else:
            print('[GPU READY] GPU{} memory={}MiB utilization={}%'.format(index,info['memory_MiB'],info['utilization']),flush=True)
            return


def evaluate_once(command):
    tail=deque(maxlen=30)
    child=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in child.stdout:
        print(line,end='',flush=True);tail.append(line.rstrip())
    return child.wait(),list(tail)


def run(command,gpu,timeout):
    expected='RuntimeError: GPU {} is busy; choose another --gpu'.format(gpu)
    while True:
        wait_for_gpu(gpu,timeout)
        code,tail=evaluate_once(command)
        if code==0:return 0
        # Retry exactly the inherited idle guard, not OOM, hash errors, locks,
        # invalid paths, rendering failures, or any other exception.
        last=next((line.strip() for line in reversed(tail) if line.strip()),'')
        if last!=expected:return code
        print('[RESUME] Evaluator stopped at the GPU idle guard; waiting, then rechecking completed-scene caches.',flush=True)


def main():
    default_manifest=ROOT/'outputs/render_plan_30k.json'
    if not default_manifest.exists():default_manifest=ROOT/'outputs/evaluation_30k_ten/eval_30k/selection.json'
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',type=int,default=0);p.add_argument('--output',type=Path,default=ROOT/'outputs/evaluation_30k_alex');p.add_argument('--gpu-wait-seconds',type=int,default=600);p.add_argument('--dry-run',action='store_true');p.add_argument('--rerender',action='store_true',help='Regenerate all test images; missing images are regenerated automatically');p.add_argument('--manifest',type=Path,default=default_manifest);a=p.parse_args()
    if a.gpu_wait_seconds<1:p.error('--gpu-wait-seconds must be positive')
    if a.output.expanduser().resolve().exists():p.error('Use a new --output directory to preserve previous metrics')
    manifest=json.loads(a.manifest.expanduser().read_text())
    render_commands=[]
    if manifest.get('render_plan'):
        from metrics import manifest_models
        manifest_models(a.manifest.expanduser().resolve(),30000)
        for record in manifest['selection']:
            folder=Path(record['model'])/'test/ours_30000';expected=set(record['frame_index'])
            complete=all({p.name for p in (folder/sub).glob('*.png')}==expected for sub in ('renders','gt','renders_rgb','gt_rgb'))
            if a.rerender or not complete:
                render_commands.append([sys.executable,'-B','-u',str(ROOT/'render.py'),'-m',record['model'],
                    '-s',record['source'],'--iteration','30000','--data_branch','rgbt','--mode','render',
                    '--skip_train','--load2gpu_on_the_fly','--skip_temporal_residual_postprocess',
                    '--keep_all_render_methods','--rgbt_disable_best_checkpoint_selection'])
    elif a.rerender:p.error('--rerender requires outputs/render_plan_30k.json')
    command=[sys.executable,'-B','-u',str(ROOT/'metrics.py'),'--gpu',str(a.gpu),'--output',str(a.output.expanduser().resolve())]
    command.extend(["--manifest",str(a.manifest.expanduser().resolve()),"--iteration","30000"])
    if a.dry_run:
        for cmd in render_commands:print('[RENDER] '+shlex.join(cmd),flush=True)
        print('[EVALUATE] '+shlex.join(command),flush=True)
        if render_commands:
            print('DRY RUN PASSED: pending renders=%d; no GPU initialized, no files written'%len(render_commands),flush=True);return 0
        return subprocess.call(command+['--dry-run'],cwd=ROOT)
    for cmd in render_commands:
        wait_for_gpu(a.gpu,a.gpu_wait_seconds)
        from tools.train_rgbt_scene import gpu_selection
        gpu=gpu_selection(a.gpu)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu['cuda_ordinal']),CUDA_DEVICE_ORDER='PCI_BUS_ID',
                 PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        print('[RENDER] '+shlex.join(cmd),flush=True)
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    return run(command,a.gpu,a.gpu_wait_seconds)


if __name__=='__main__':sys.exit(main())
