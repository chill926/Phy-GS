#!/usr/bin/env python3
"""Train the mask-free prefix of the existing C profile; leave train.py unchanged."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def instrument(source):
    replacements = (
        ('        validate_profile(dataset, opt)\n',
         '        prefix_validate(dataset, opt, pipe)\n'),
        ('        validate_attribute_inputs(dataset, opt)\n',
         '        pass  # Mapping and masks are deliberately deferred until after the prefix.\n'),
        ('    for iteration in range(start_iteration + 1, opt.iterations + 1):\n',
         '    for iteration in range(start_iteration + 1, prefix_stop + 1):\n'),
        ('    def run_material_probe(probe_iteration, probe_time_interval):\n',
         '    def run_material_probe(probe_iteration, probe_time_interval):\n'
         '        if probe_iteration <= prefix_stop:\n            return None\n'),
        ('            if iteration == BOUNDARY:\n',
         '            if iteration == prefix_stop:\n'
         '                prefix_finish(locals(), iteration)\n                break\n'
         '            if iteration == BOUNDARY:\n'),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError('train.py changed; cannot safely locate prefix hook: ' + repr(old))
        source = source.replace(old, new, 1)
    ast.parse(source)
    return source


def prefix_validate(dataset, opt, pipe):
    if (dataset.data_branch != 'rgbt' or not dataset.eval or dataset.sh_degree != 3
            or opt.iterations != 30000 or getattr(dataset, 'load_iteration', 0)
            or not opt.roadblock_c or opt.phys_aux_start_iter != 20000
            or opt.phys_probe_mode != 'full_sh_radiometric_attributes'
            or abs(pipe.ir_scale_log_bound - math.log(2)) > 1e-12):
        raise ValueError('Prefix must retain the fresh C profile and 30000-step schedules')


def prefix_finish(context, iteration):
    import torch
    from tools.full_training_state import capture_state, digest, file_sha, rng_state, semantic_parts, write_json
    live = context['live_feedback']
    if live is None or live.problem is not None or live.optimizer is not None or live.updates:
        raise RuntimeError('Mask-free prefix unexpectedly initialized/updated the Probe')
    torch.cuda.synchronize()
    before = digest(rng_state())
    # Ordinary production snapshots are before the last update. Refresh this
    # prefix endpoint so PLY/network weights agree with the full after-update state.
    context['save_training_state'](iteration)
    state = capture_state(context, iteration)
    expected = semantic_parts(state, portable=True)
    if not state['wrappers']['gaussians']['optimizer']['state_dict']['state']:
        raise RuntimeError('Main Adam state is missing')
    root = Path(context['model_path'])
    assets = {}
    for name in ('point_cloud', 'Geometry', 'GeometryRGB', 'Atmos', 'Planck', 'Radiometric'):
        folder = root/name/('iteration_%d' % iteration)
        assets.update({str(p.relative_to(root)): file_sha(p) for p in sorted(folder.rglob('*')) if p.is_file()})
    state['prefix_protocol'] = dict(kind='mask_free_c_prefix_v1', training_budget=30000,
        optimizer_updates=iteration, probe_updates=0, masks_and_mapping_pending=True,
        endpoint_assets_after_update=True, endpoint_asset_sha256=assets)
    path = root/('complete_prefix_%d.pt' % iteration)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(state, temporary)
    loaded = torch.load(temporary, map_location='cpu')
    if semantic_parts(loaded, portable=True) != expected:
        raise RuntimeError('Prefix full-state serialization mismatch')
    del loaded
    if (semantic_parts(capture_state(context, iteration), portable=True) != expected
            or digest(rng_state()) != before):
        raise RuntimeError('Saving changed the live training state')
    temporary.replace(path)
    write_json(root/'prefix_complete.json', dict(status='complete', iteration=iteration,
        training_budget=30000, complete_checkpoint=str(path), main_Adam_RNG_saved=True,
        camera_stack_and_DropGaussian_saved=True, portable_roundtrip_verified=True,
        probe_updates=0, mask_required=False, mapping_required=False,
        note='Resume through the full-state codec with explicit pending-mask/mapping setup; '
             'plain train.py --load_iteration does not restore Adam/RNG.'))
    print('[PREFIX COMPLETE] %d updates; full model/Adam/RNG/camera/DropGaussian state: %s'
          % (iteration, path), flush=True)


def worker(plan):
    import torch
    from tools.train_rgbt_scene import check_hashes
    torch.set_num_threads(plan['threads'])
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected exactly one selected GPU')
    check_hashes(plan['source_hashes'])
    sys.argv = plan['command'][2:]
    namespace = dict(__name__='__main__', __file__=str(ROOT/'train.py'),
        prefix_stop=plan['stop'], prefix_validate=prefix_validate, prefix_finish=prefix_finish)
    exec(compile(instrument((ROOT/'train.py').read_text()), str(ROOT/'train.py'), 'exec'), namespace)
    check_hashes(plan['source_hashes'])
    if json.loads((Path(plan['output'])/'prefix_complete.json').read_text())['status'] != 'complete':
        raise RuntimeError('Prefix checkpoint was not completed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-s', '--scene')
    p.add_argument('-m', '--model-path')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--global-seed', type=int, default=0)
    p.add_argument('--ir-dropgaussian-seed', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--smoke', action='store_true', help='Only 12 updates; no formal training')
    p.add_argument('--self-check', action='store_true', help='CPU source-hook and schedule checks only')
    p.add_argument('--_worker', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a._worker:
        return worker(json.loads(Path(a._worker).read_text()))
    from tools.train_rgbt_scene import scene_path, resolve, training_command, gpu_selection
    from tools.full_training_state import file_sha, write_json
    instrument((ROOT/'train.py').read_text())
    if a.self_check:
        import torch
        from utils.dropgaussian import ProgressiveIRDropGaussian
        assert abs(ProgressiveIRDropGaussian(30000).rate(20000) - .2*2/3) < 1e-12
        fake = 'def loop(opt):\n    dataset = pipe = None\n    if True:\n        validate_profile(dataset, opt)\n    if True:\n        validate_attribute_inputs(dataset, opt)\n    start_iteration=0\n    def run_material_probe(probe_iteration, probe_time_interval):\n        raise AssertionError("Probe must not run")\n    updates=0\n    for iteration in range(start_iteration + 1, opt.iterations + 1):\n        run_material_probe(iteration, 0)\n        if iteration < opt.iterations:\n            updates+=1\n            if iteration == BOUNDARY:\n                raise AssertionError("Probe handoff must not run")\n    return updates\n'
        result=[]
        ns=dict(prefix_stop=20000, BOUNDARY=20000,
            prefix_validate=lambda *args: None,
            prefix_finish=lambda state, it: result.append((state['updates'], it)))
        exec(instrument(fake), ns)
        assert ns['loop'](SimpleNamespace(iterations=30000)) == 20000 and result == [(20000,20000)]
        assert not torch.cuda.is_initialized()
        print('SELF CHECK PASSED: safe hooks; 20000 actual updates; unchanged 30k DropGaussian schedule; no Probe/GPU')
        return
    if not a.scene:
        p.error('--scene is required')
    if a.threads < 1 or not 0 <= a.global_seed < 2**32 or not 0 <= a.ir_dropgaussian_seed < 2**32:
        p.error('Invalid threads or seed')
    source = scene_path(a.scene)
    pairs = {}
    from PIL import Image
    for split in ('train','test'):
        rgb = {x.stem:x for x in (source/'rgb'/split).glob('*.jpg')}
        ir = {x.stem:x for x in (source/'thermal'/split).glob('*.jpg')}
        if not rgb or set(rgb) != set(ir):
            raise ValueError('RGB/IR names differ or are empty: '+split)
        pairs[split] = set(rgb)
        for path in list(rgb.values())+list(ir.values()):
            with Image.open(path) as image:
                if image.size != (640,480):
                    raise ValueError('Expected 640x480: '+str(path))
    if pairs['train'] & pairs['test']:
        raise ValueError('Train/test image names overlap')
    sparse = source/'sparse/0'
    if not sparse.is_dir():
        sparse = source/'colmap/sparse/0'
    for name in ('cameras.bin','images.bin','points3D.bin'):
        if not (sparse/name).is_file():
            raise FileNotFoundError(sparse/name)
    if not (sparse/'points3D.ply').is_file():
        print('[COLMAP] points3D.ply is not cached; the production reader will generate it '
              'from points3D.bin when training starts.', flush=True)
    output = resolve(a.model_path) if a.model_path else ROOT/'outputs'/(
        source.name+'_C_prefix20k_'+time.strftime('%Y%m%d_%H%M%S'))
    if output == source or source in output.parents or output in source.parents:
        raise ValueError('Output and dataset must be separate')
    if output.exists():
        raise FileExistsError(output)
    options = SimpleNamespace(iterations=30000, profile='c', ir_scale_log_bound=math.log(2),
        global_seed=a.global_seed, ir_dropgaussian_seed=a.ir_dropgaussian_seed, material_manifest='')
    command = training_command(options, source, output/'pending_material_config.json',
                               output, output/'dn_mapping/mapping.json')
    stop = 12 if a.smoke else 20000
    tests = [12] if a.smoke else list(range(1000,20001,1000))
    saves = [12] if a.smoke else [7000,10000,20000]
    command += ['--test_iterations']+list(map(str,tests))+['--save_iterations']+list(map(str,saves))
    if a.smoke:
        command += ['--warm_up','3','--densify_from_iter','2','--densification_interval','5']
    print('[PREFIX] scene=%s train=%d test=%d updates=%d schedule_budget=30000 masks=not_required'
          % (source.name,len(pairs['train']),len(pairs['test']),stop), flush=True)
    print('[OUTPUT] '+str(output), flush=True)
    if a.dry_run:
        print('[DRY RUN PASSED] no GPU, training or output writes')
        return
    gpu = gpu_selection(a.gpu)
    sources = [Path(__file__), ROOT/'train.py', ROOT/'tools/full_training_state.py', ROOT/'tools/train_rgbt_scene.py']
    for directory in ('arguments','scene','utils','gaussian_renderer'):
        sources.extend((ROOT/directory).rglob('*.py'))
    hashes = {str(x):file_sha(x) for x in sources if not x.name.startswith('._')}
    plan = dict(command=command, threads=a.threads, stop=stop, output=str(output),
        source_hashes=hashes, gpu=gpu, masks_and_mapping_pending=True)
    output.mkdir(parents=True)
    write_json(output/'prefix_launch.json', plan)
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu['cuda_ordinal']),
        OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads),
        NUMEXPR_NUM_THREADS=str(a.threads), PYTHONHASHSEED='0', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    # Inherit the terminal so progress and evaluation logs are visible immediately.
    subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--_worker',
                    str(output/'prefix_launch.json')], cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
