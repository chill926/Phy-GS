# Copyright (C) 2023, Inria. See LICENSE.md for research-use terms.
"""Evaluate saved test renders with AlexNet LPIPS and RGB01 normalization.

This entry point never renders, trains, selects a best checkpoint, or deletes images.
Historical tools/evaluate_rgbt_* scripts remain unchanged for VGG cache provenance.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

PROTOCOL = dict(lpips_backbone='alex', lpips_version='0.1', lpips_normalize=True,
    image_domain='saved 8-bit PNG / 255; first three RGB channels',
    psnr='mean of per-view PSNR', ssim='repository default 11-pixel Gaussian window',
    aggregation='per-view mean within scene; unweighted scene mean across scenes',
    best_checkpoint_selection=False, gt_color_correction=False)

def make_lpips(device):
    import lpips
    return lpips.LPIPS(net='alex', version='0.1', verbose=False).to(device).eval().requires_grad_(False)

def metric_values(prediction, target, perceptual):
    import torch
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    with torch.inference_mode():
        result = dict(PSNR=float(psnr(prediction, target).mean()),
                      SSIM=float(ssim(prediction, target)),
                      LPIPS=float(perceptual(prediction, target, normalize=True).mean()))
    if not all(math.isfinite(x) for x in result.values()):
        raise ValueError('Nonfinite metric: '+str(result))
    return result

def read_pair(pred, gt, device):
    import torch
    import torchvision.transforms.functional as tf
    from PIL import Image
    result=[]
    for path in (pred,gt):
        with Image.open(path) as im:
            if im.mode not in ('RGB','RGBA'):
                raise ValueError('Expected RGB/RGBA saved PNG: '+str(path))
            result.append(tf.to_tensor(im).unsqueeze(0)[:,:3].to(device))
    if result[0].shape!=result[1].shape:raise ValueError('GT/render dimensions differ')
    return result

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False));temp.replace(path)

def manifest_models(path,iteration):
    d=json.loads(path.read_text());out=[];seen=set()
    if d.get('render_plan') is True:
        if d.get('iteration')!=iteration or d.get('split')!='test':raise ValueError('Unexpected render plan')
        for r in d['selection']:
            if r['scene'] in seen:raise ValueError('Duplicate scene in render plan')
            seen.add(r['scene'])
            for image,digest in r['asset_hashes'].items():
                if sha(Path(image))!=digest:raise ValueError('Source/model asset changed: '+image)
            out.append(dict(scene=r['scene'],model=Path(r['model']).resolve(),expected=set(r['frame_index']),
                            frame_index=r['frame_index'],source=Path(r['source'])))
        return out
    if d['protocol']['iteration']!=iteration:raise ValueError('Manifest iteration differs')
    records=list(d['selection'])
    for scene,receipt in d.get('reused_eight',{}).get('scenes',{}).items():
        metric_path=Path(receipt['metrics_json'])
        if sha(metric_path)!=receipt['sha256']:raise ValueError('Changed historical metric receipt')
        records.append(dict(scene=scene,model=receipt['source_model'],metrics_json=str(metric_path)))
    for r in records:
        if r['scene'] in seen:raise ValueError('Duplicate scene in manifest')
        seen.add(r['scene'])
        mp=Path(r['metrics_json']) if 'metrics_json' in r else Path(d['evaluation_dir'])/r['scene']/'metrics.json'
        historical=json.loads(mp.read_text())
        if historical.get('split')!='test' or historical['iteration']!=iteration:raise ValueError('Unexpected split/iteration')
        if Path(historical['source_model']).resolve()!=Path(r['model']).resolve():raise ValueError('Model mismatch')
        for image,digest in historical['png_hashes'].items():
            if sha(image)!=digest:raise ValueError('Historical render changed: '+image)
        out.append(dict(scene=r['scene'],model=Path(r['model']).resolve(),expected=set(historical['frame_index'])))
    return out

def pairs(folder,pred_name,gt_name,expected=None):
    pred_dir=folder/pred_name;gt_dir=folder/gt_name
    if not pred_dir.exists() and not gt_dir.exists():return None
    pred={p.name:p for p in pred_dir.glob('*.png')};gt={p.name:p for p in gt_dir.glob('*.png')}
    if not pred or set(pred)!=set(gt):raise ValueError('Missing/unmatched PNG pairs: '+str(folder))
    if expected is not None and set(pred)!=expected:raise ValueError('Test frame coverage differs from manifest')
    return [(name,pred[name],gt[name]) for name in sorted(pred)]

def evaluate(records,iteration,device,output=None,dry_run=False):
    prepared=[]
    for r in records:
        folder=r['model']/'test'/('ours_'+str(iteration))
        modalities={}
        for mod,pred,gt in [('IR','renders','gt'),('RGB','renders_rgb','gt_rgb')]:
            found=pairs(folder,pred,gt,r.get('expected'))
            if found is not None:
                if 'frame_index' in r:
                    from PIL import Image,ImageChops
                    for name,_,saved in found:
                        directory=r['source']/('thermal' if mod=='IR' else 'rgb')/'test'
                        originals=[p for p in directory.iterdir() if p.stem==r['frame_index'][name]]
                        if len(originals)!=1:raise ValueError('Ambiguous original test image')
                        with Image.open(saved) as actual,Image.open(originals[0]) as wanted:
                            if actual.size!=wanted.size or ImageChops.difference(actual.convert('RGB'),wanted.convert('RGB')).getbbox():
                                raise ValueError('Saved GT differs from original test view: '+str(saved))
                modalities[mod]=found
        if 'frame_index' in r and set(modalities)!={'IR','RGB'}:raise ValueError('Incomplete RGBT renders')
        if not modalities:raise ValueError('No test renders: '+str(folder))
        prepared.append((r,modalities))
        print('[INPUT] '+r['scene']+' '+str({m:len(v) for m,v in modalities.items()}),flush=True)
    if dry_run:
        print('DRY RUN PASSED; no models loaded, no GPU initialized, no files written',flush=True);return
    import torch
    model=make_lpips(device);scene_rows=[]
    for record,modalities in prepared:
        values={};per_view={};png_hashes={}
        for mod,items in modalities.items():
            scores={}
            for i,(name,pred,gt) in enumerate(items):
                before={str(p):sha(p) for p in (pred,gt)}
                scores[name]=metric_values(*read_pair(pred,gt,device),model)
                if any(sha(p)!=digest for p,digest in before.items()):raise RuntimeError('Image changed during evaluation')
                png_hashes.update(before)
                print('[%s %s %d/%d] %s'%(record['scene'],mod,i+1,len(items),json.dumps(scores[name])),flush=True)
            values[mod]={key:sum(v[key] for v in scores.values())/len(scores) for key in ('PSNR','SSIM','LPIPS')}
            per_view[mod]=scores
            scene_rows.append(dict(scene=record['scene'],modality=mod,views=len(items),**values[mod]))
        # Keep the original IR keys available to consumers of metrics.py results.
        primary='IR' if 'IR' in values else 'RGB'
        flat=dict(values[primary]);view_flat={k:{n:v[k] for n,v in per_view[primary].items()} for k in ('PSNR','SSIM','LPIPS')}
        if 'RGB' in values and primary=='IR':
            flat.update({'RGB_'+k:v for k,v in values['RGB'].items()})
            view_flat.update({'RGB_'+k:{n:v[k] for n,v in per_view['RGB'].items()} for k in ('PSNR','SSIM','LPIPS')})
        dest=output/record['scene'] if output else record['model']
        write_json(dest/'results.json',{'ours_'+str(iteration):flat})
        write_json(dest/'per_view.json',{'ours_'+str(iteration):view_flat})
        write_json(dest/'evaluation_protocol.json',dict(PROTOCOL,iteration=iteration,source_model=str(record['model']),
            script_sha256=sha(__file__),torch=torch.__version__,png_hashes=png_hashes,metrics=values))
    if output:
        output.mkdir(parents=True,exist_ok=True)
        with (output/'per_scene.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(scene_rows[0]));w.writeheader();w.writerows(scene_rows)
        means=[]
        for mod in ('IR','RGB'):
            subset=[r for r in scene_rows if r['modality']==mod]
            if subset:means.append(dict(modality=mod,scenes=len(subset),**{k:sum(r[k] for r in subset)/len(subset) for k in ('PSNR','SSIM','LPIPS')}))
        write_json(output/'summary.json',dict(protocol=PROTOCOL,iteration=iteration,scene_equal_means=means))
        for row in means:print('[MEAN] '+json.dumps(row),flush=True)
    print('COMPLETED',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--model_paths','-m',nargs='+',type=Path)
    group.add_argument('--manifest',type=Path,help='Existing completed batch evaluation selection.json; reuse its saved PNGs')
    p.add_argument('--iteration',type=int,default=30000)
    p.add_argument('--gpu',type=int,default=0);p.add_argument('--cpu',action='store_true')
    p.add_argument('--threads',type=int,default=4);p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--keep_all_methods',action='store_true',help='Compatibility option; images are always preserved')
    a=p.parse_args()
    if a.iteration<1 or a.threads<1 or a.gpu<0:p.error('Invalid iteration, threads or GPU index')
    if a.manifest:
        if a.output is None:p.error('--manifest requires a separate --output directory')
        records=manifest_models(a.manifest.expanduser().resolve(),a.iteration)
    else:
        records=[dict(scene=path.parent.name if path.name.startswith('iteration_') else path.name,model=path)
                 for path in (p.expanduser().resolve() for p in a.model_paths)]
    if len({r['scene'] for r in records})!=len(records):p.error('Scene names must be unique; evaluate duplicate names separately')
    output=a.output.expanduser().resolve() if a.output else None
    if output is not None:
        if output.exists():p.error('Use a new output directory to keep previous metrics intact')
        if any(output==r['model'] or output in r['model'].parents or r['model'] in output.parents for r in records):p.error('Output must be separate from source model directories')
        if a.manifest and (output==a.manifest.resolve().parent or output in a.manifest.resolve().parents):p.error('Output would overlap historical evaluation')
    if a.dry_run:return evaluate(records,a.iteration,None,output,True)
    os.environ.setdefault('OMP_NUM_THREADS',str(a.threads))
    import torch
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    device=torch.device('cpu' if a.cpu else 'cuda:%d'%a.gpu)
    if not a.cpu and (not torch.cuda.is_available() or a.gpu>=torch.cuda.device_count()):raise RuntimeError('GPU unavailable; use --cpu or another --gpu')
    evaluate(records,a.iteration,device,output)

if __name__=='__main__':main()
