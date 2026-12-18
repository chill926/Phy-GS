#!/usr/bin/env python3
"""Continue a mask-free C prefix with full Adam/camera/RNG restoration."""
import argparse
import ast
from contextlib import contextmanager
import gc
import hashlib
import json
import marshal
import os
from pathlib import Path
import subprocess
import sys
import time
from types import CodeType, FunctionType, MethodType, ModuleType, SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from tools import full_training_state as codec
from tools import train_rgbt_scene as base

# Exact compatibility for audited launcher/preflight and hash-guard updates.
# Saved checkpoint model, optimizer and training numerics remain unchanged.
MEMORY_SOURCE_COMPATIBILITY = {
    'tools/train_rgbt_prefix.py': {
        '6f5d59fbceaa06d19cfe3ce7ed46290fb6b2a9e8deeb902a6492adef32a90158': 'f9108043bd9fab03b19c6087c563c1e60353c6132351822e9fe66c23a35c9da4',
    },
    'utils/priornorm_probe.py': {
        '0a605140d4420d610c6200581621b388603920cebfa087567bc8667c9194fb5d': 'fe5022c873c20c20f61e0f9ee7b77fb1964e221e54d6f0792208873c409d4437',
    },
}

LOOP='    for iteration in range(start_iteration + 1, opt.iterations + 1):\n'

def instrument(source):
    if source.count(LOOP)!=1:raise RuntimeError('Cannot locate the unique production training loop')
    names=list(codec.SCALARS)+['viewpoint_stack','start_time']
    hook='    _resumed = resume_complete_boundary(locals())\n'
    hook+=''.join('    {0} = _resumed[{0!r}]\n'.format(n) for n in names)
    source=source.replace(LOOP,hook+LOOP,1)
    marker='            if iteration == BOUNDARY:\n'
    if source.count(marker)!=1:raise RuntimeError('Cannot locate the after-optimizer verification boundary')
    source=source.replace(marker,'            resume_after_step(iteration, locals())\n'+marker,1)
    ast.parse(source)
    return source

def canonical_optimizer(value):
    if value is None:return None
    state=value['state_dict']
    groups=[dict(g,betas=repr(g['betas'])) if 'betas' in g else g for g in state['param_groups']]
    defaults=dict(value['defaults'])
    if 'betas' in defaults:defaults['betas']=repr(defaults['betas'])
    return dict(value,defaults=defaults,state_dict=dict(state,param_groups=groups))

def canonical_wrapper(value):
    return None if value is None else dict(value,optimizer=canonical_optimizer(value['optimizer']))

def code_tree(code):
    yield code
    for item in code.co_consts:
        if isinstance(item,CodeType):yield from code_tree(item)

@contextmanager
def verified_codec(state, source_hashes):
    """Allow verified source relocation and immutable Adam beta tuple aliases only."""
    descriptor,digest=codec.callable_descriptor,codec.digest
    originals=[state['pure_smooth_function']]
    for w in state['wrappers'].values():
        if w is None:continue
        originals.extend(w['functions'].values())
        for module in w['modules'].values():
            for part in module.values():originals.extend(part['functions'].values())
    compiled={};normalized=set();memo={}
    def relocated_code(code):
        path=Path(code.co_filename)
        for old_name,sha in source_hashes.items():
            old=Path(old_name)
            if not old.is_file() or old.resolve()!=path.resolve():continue
            if codec.file_sha(path)!=sha:raise RuntimeError('Changed function source: '+str(path))
            for filename in {str(old),code.co_filename}:
                key=(str(path),filename)
                if key not in compiled:
                    compiled[key]=list(code_tree(compile(path.read_bytes(),filename,'exec')))
            current=compiled[(str(path),code.co_filename)]
            matching=[i for i,c in enumerate(current) if marshal.dumps(c,2)==marshal.dumps(code,2)]
            if len(matching)!=1:raise RuntimeError('Runtime callable differs from unchanged source')
            return compiled[(str(path),str(old))][matching[0]]
        return code
    def cell(value):return (lambda x:lambda:x)(value).__closure__[0]
    def relocate_constants(value):
        # No numerical values are normalized. Rebuild only verified project
        # code paths, including nested positional-encoding lambda defaults.
        import torch
        import numpy as np
        if isinstance(value,(str,int,float,bool,bytes,type(None),type,torch.device,ModuleType)) or torch.is_tensor(value) or isinstance(value,np.ndarray):
            return value
        if id(value) in memo:return memo[id(value)][1]
        if isinstance(value,FunctionType):
            closure=None if value.__closure__ is None else tuple(cell(relocate_constants(c.cell_contents)) for c in value.__closure__)
            result=FunctionType(relocated_code(value.__code__),value.__globals__,value.__name__,None,closure)
            memo[id(value)]=(value,result)
            result.__defaults__=relocate_constants(value.__defaults__)
            result.__kwdefaults__=relocate_constants(value.__kwdefaults__)
            result.__module__=value.__module__;result.__qualname__=value.__qualname__
            return result
        if isinstance(value,MethodType):
            result=MethodType(relocate_constants(value.__func__),relocate_constants(value.__self__))
            memo[id(value)]=(value,result);return result
        if isinstance(value,dict):
            result=type(value)();memo[id(value)]=(value,result)
            for k,v in value.items():result[relocate_constants(k)]=relocate_constants(v)
            return result
        if isinstance(value,list):
            result=[];memo[id(value)]=(value,result);result.extend(relocate_constants(v) for v in value);return result
        if isinstance(value,tuple):
            result=tuple(relocate_constants(v) for v in value);memo[id(value)]=(value,result);return result
        if isinstance(value,(set,frozenset)):
            result=type(value)(relocate_constants(v) for v in value);memo[id(value)]=(value,result);return result
        if callable(value):return value
        if hasattr(value,'__dict__'):
            result=type(value).__new__(type(value));memo[id(value)]=(value,result)
            result.__dict__.update({k:relocate_constants(v) for k,v in vars(value).items()})
            return result
        return value
    def stable_descriptor(value):
        actual=descriptor(value)
        if actual in originals or 'code_sha256' not in actual:return actual
        rebuilt=descriptor(relocate_constants(value))
        if rebuilt not in originals:
            if os.environ.get('PHY_RESUME_TRACE'):
                print('[CALLABLE TRACE]', actual, rebuilt, [r for r in originals if r.get('name')==actual.get('name')],flush=True)
            return actual
        normalized.add(actual['module']+':'+actual['name'])
        return rebuilt
    def stable_digest(value,*,portable=False):
        if isinstance(value,dict):
            if set(value)==set(codec.WRAPPERS):value={k:canonical_wrapper(v) for k,v in value.items()}
            elif set(value)=={'type','state_dict','defaults','extra'}:value=canonical_optimizer(value)
            elif set(value)=={'type','attrs','functions','modules','parameters','optimizer'}:value=canonical_wrapper(value)
        return digest(value,portable=portable)
    codec.callable_descriptor=stable_descriptor;codec.digest=stable_digest
    try:yield normalized
    finally:codec.callable_descriptor=descriptor;codec.digest=digest

def cpu_wrapper_check(state,source_hashes):
    """Exercise real model/Adam restoration on CPU without rendering or steps."""
    import torch
    from scene.gaussian_model import GaussianModel
    from scene.geometry_model import GeoRefineModel
    from scene.atmospheric_model import AtmosModel
    from scene.planck_model import PlanckModel
    from scene.radiometric_model import RadiometricModel
    opt=SimpleNamespace(**state['config']['opt']);ds=state['config']['dataset'];device=torch.device('cpu')
    # GaussianModel's constructor only captures this device in its covariance
    # closure; its initial tensors and every test parameter below stay on CPU.
    factories=dict(gaussians=lambda:GaussianModel(ds['sh_degree'],torch.device(ds['data_device'])),
        geo_model=lambda:GeoRefineModel(device,ds['is_blender'],ds['is_6dof'],
          None if opt.geometry_time_multires<0 else opt.geometry_time_multires,opt.ir_geometry_mode=='learned'),
        rgb_geo_model=lambda:GeoRefineModel(device,ds['is_blender'],ds['is_6dof'],
          None if opt.geometry_time_multires<0 else opt.geometry_time_multires),
        atmos_model=lambda:AtmosModel(device),planck_model=lambda:PlanckModel(device),radiometric_model=lambda:RadiometricModel(device))
    old_step=torch.optim.Adam.step;results={}
    def forbidden(*a,**k):raise RuntimeError('Optimizer updates are forbidden in CPU verification')
    torch.optim.Adam.step=forbidden
    try:
        with verified_codec(state,source_hashes):
            for name in codec.WRAPPERS:
                saved=state['wrappers'][name]
                if saved is None:continue
                obj=factories[name]()
                if name=='gaussians':
                    for key,value in saved['attrs'].items():setattr(obj,key,value)
                    for key,rec in saved['parameters'].items():
                        setattr(obj,key,torch.nn.Parameter(rec['data'].detach().clone(),requires_grad=rec['requires_grad']))
                    obj.training_setup(opt,device)
                else:obj.train_setting(opt)
                codec.restore_wrapper(obj,saved)
                if codec.digest(codec.dump_wrapper(obj),portable=True)!=codec.digest(saved,portable=True):
                    raise RuntimeError('Real CPU model/Adam roundtrip mismatch: '+name)
                results[name]=dict(status='passed',Adam_entries=len(obj.optimizer.state))
                del obj;gc.collect()
    finally:torch.optim.Adam.step=old_step
    if torch.cuda.is_initialized():raise RuntimeError('CPU check unexpectedly initialized CUDA')
    return results

def load_source(checkpoint):
    import torch
    checkpoint=checkpoint.resolve();folder=checkpoint.parent
    receipt=json.loads((folder/'prefix_complete.json').read_text())
    launch=json.loads((folder/'prefix_launch.json').read_text())
    retention=json.loads((folder/'retention_info.json').read_text()) if (folder/'retention_info.json').is_file() else {}
    sha=codec.file_sha(checkpoint)
    if retention.get('checkpoint_sha256',sha)!=sha:raise RuntimeError('Checkpoint hash differs from retention receipt')
    state=torch.load(checkpoint,map_location='cpu')
    protocol=state.get('prefix_protocol',{})
    if (state['schema']!=codec.SCHEMA or state['iteration']!=20000 or receipt['status']!='complete'
            or protocol.get('kind')!='mask_free_c_prefix_v1' or protocol.get('optimizer_updates')!=20000
            or not protocol.get('endpoint_assets_after_update') or not protocol.get('masks_and_mapping_pending')
            or state['feedback']['initialized'] or state['feedback']['updates'] or state['feedback']['optimizer'] is not None):
        raise RuntimeError('Expected a complete mask-free 20k C prefix with a deferred Probe')
    for name,value in protocol['endpoint_asset_sha256'].items():
        if codec.file_sha(folder/name)!=value:raise RuntimeError('Prefix endpoint asset changed: '+name)
    missing=[];compatible_sources=[]
    for name,value in launch['source_hashes'].items():
        p=Path(name)
        if not p.is_file():
            if p.name!='probe_maps.py':raise FileNotFoundError(p)
            missing.append(name);continue
        actual_source_sha=codec.file_sha(p)
        if actual_source_sha!=value:
            try:relative=str(p.resolve().relative_to(ROOT))
            except ValueError:relative=''
            if MEMORY_SOURCE_COMPATIBILITY.get(relative,{}).get(value)!=actual_source_sha:
                raise RuntimeError('Prefix training source changed: '+name)
            compatible_sources.append(dict(path=name,before_sha256=value,after_sha256=actual_source_sha,
                reason=('Prefix launcher preflight only: allow points3D.ply generation from points3D.bin; training hooks and optimizer unchanged'
                    if relative=='tools/train_rgbt_prefix.py' else
                    'Only the Probe file-hash guard recognizes the audited bounded-memory implementation; prior math unchanged')))
    if missing:
        # The removed rendering utility must not be imported by any retained production Python module.
        for directory in ('utils','scene','tools','arguments','gaussian_renderer'):
            for p in (ROOT/directory).rglob('*.py'):
                if p.resolve()==Path(__file__).resolve():continue
                if 'probe_maps' in p.read_text():raise RuntimeError('Removed probe_maps utility is still referenced: '+str(p))
    return state,launch,dict(checkpoint=str(checkpoint),checkpoint_sha256=sha,
        checkpoint_parts=codec.semantic_parts(state,portable=True),checkpoint_sources=launch['source_hashes'],
        removed_unused_sources=missing,audited_source_compatibility=compatible_sources,baseline_metrics=retention.get('metrics',{}))

def command_for(launch,source,config,output,mapping):
    command=list(launch['command']);command[0]=sys.executable;command[2]=str(ROOT/'train.py')
    for flag,value in [('-s',source),('-m',output),('--phys_material_config',config),('--phys_attribute_mapping',mapping)]:
        command[command.index(flag)+1]=str(value)
    return command

def parsed_config(command):
    import torch
    from arguments import ModelParams,OptimizationParams,PipelineParams
    from utils.full_sh_probe import configure_full_sh_probe
    p=argparse.ArgumentParser();mp=ModelParams(p,torch.device('cuda:0'));op=OptimizationParams(p);pp=PipelineParams(p)
    p.add_argument('--test_iterations',nargs='+',type=int);p.add_argument('--save_iterations',nargs='+',type=int)
    a=p.parse_args(command[3:]);dataset,opt,pipe=mp.extract(a),op.extract(a),pp.extract(a);configure_full_sh_probe(opt)
    return {n:vars(v) for n,v in [('dataset',dataset),('opt',opt),('pipe',pipe)]}

def adapted_state(state,command,source):
    current=parsed_config(command);config={k:dict(v) for k,v in state['config'].items()}
    allowed={'dataset':{'source_path','model_path'},'opt':{'phys_material_config','phys_attribute_mapping'},'pipe':set()}
    changes={}
    for group in config:
        if set(config[group])!=set(current[group]):raise RuntimeError('Config fields changed: '+group)
        changes[group]={k:dict(before=str(config[group][k]),after=str(v)) for k,v in current[group].items() if config[group][k]!=v}
        if set(changes[group])-allowed[group]:raise RuntimeError('Non-pending training settings changed: '+str(changes[group]))
        for k in allowed[group]:config[group][k]=current[group][k]
    return dict(state,config=config,scene=dict(state['scene'],source_path=str(source))),changes

def secondary_rgb_step(self, xyz, time_input, cam_pos, view_dir):
    """Run only the RGB residual MLP remotely; copies keep their autograd edges."""
    import torch
    destination=xyz.device
    target=self._execution_device
    with torch.cuda.device(target):
        outputs=type(self).step(self, xyz.to(target), time_input.to(target),
            None if cam_pos is None else cam_pos.to(target),
            None if view_dir is None else view_dir.to(target))
    return tuple(value.to(destination) for value in outputs)


def portable_rgb_save_weights(self, model_path, iteration, subdir="Geometry"):
    # A single-GPU renderer must be able to load this file with ordinary
    # torch.load(), even when the training network resides on logical cuda:1.
    import torch
    output=Path(model_path)/subdir/('iteration_'+str(iteration))
    output.mkdir(parents=True,exist_ok=True)
    torch.save({name:value.detach().cpu() for name,value in self.geometry.state_dict().items()},
        output/'geometry.pth')


def place_rgb_on_secondary(model):
    """Move the restored RGB MLP and Adam moments without replacing Parameters."""
    import torch
    if model is None:raise RuntimeError('The selected checkpoint has no RGB geometry model')
    if any(name in vars(model) for name in ('step','save_weights')):
        raise RuntimeError('RGB model already has an instance execution/save override')
    before_params=codec.tensor_hash(dict(model.geometry.named_parameters()))
    before_adam=codec.digest(codec.dump_optimizer(model.optimizer),portable=True)
    before_ids=[id(p) for p in model.geometry.parameters()]
    model.geometry.to(torch.device('cuda:1'))
    def move(value):
        # Scalar CPU Adam step counters remain on CPU, as in the original state.
        if torch.is_tensor(value):return value.to('cuda:1') if value.is_cuda else value
        if isinstance(value,dict):return {k:move(v) for k,v in value.items()}
        if isinstance(value,list):return [move(v) for v in value]
        if isinstance(value,tuple):return tuple(move(v) for v in value)
        return value
    for parameter,state in model.optimizer.state.items():
        model.optimizer.state[parameter]=move(state)
    if before_ids!=[id(p) for p in model.geometry.parameters()]:
        raise RuntimeError('RGB relocation replaced Parameter identities')
    owned=set(before_ids)
    if any(id(p) not in owned for group in model.optimizer.param_groups for p in group['params']):
        raise RuntimeError('RGB Adam no longer owns its model Parameters')
    if before_params!=codec.tensor_hash(dict(model.geometry.named_parameters())):
        raise RuntimeError('RGB relocation changed model values')
    if before_adam!=codec.digest(codec.dump_optimizer(model.optimizer),portable=True):
        raise RuntimeError('RGB relocation changed Adam values')
    model._execution_device=torch.device('cuda:1')
    model.step=MethodType(secondary_rgb_step,model)
    model.save_weights=MethodType(portable_rgb_save_weights,model)
    torch.cuda.empty_cache()
    return dict(status='passed',RGB_MLP='cuda:1',RGB_Adam='cuda:1',render_and_shared_Gaussians='cuda:0',
        weights_and_Adam_numerically_unchanged=True,Parameter_identity_preserved=True,
        differentiable_output_transfer=True,RGB_weight_files_portable_CPU=True,parameter_sha256=before_params,Adam_digest=before_adam)


class TrainingVerificationComplete(Exception):
    pass


class AfterStep:
    def __init__(self,plan):self.plan=plan
    def __call__(self,iteration,context):
        import torch
        count=iteration-20000
        if self.plan.get('rgb_gpu') is not None:
            if next(context['rgb_geo_model'].geometry.parameters()).device!=torch.device('cuda:1'):
                raise RuntimeError('RGB network left its secondary GPU')
        if self.plan.get('verify_steps',0) and (count==1 or count%50==0 or count==self.plan['verify_steps']):
            devices=[]
            for i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(i)
                devices.append(dict(logical_gpu=i,allocated_MiB=torch.cuda.memory_allocated(i)/2**20,
                    reserved_MiB=torch.cuda.memory_reserved(i)/2**20,
                    peak_allocated_MiB=torch.cuda.max_memory_allocated(i)/2**20,
                    peak_reserved_MiB=torch.cuda.max_memory_reserved(i)/2**20))
            report=dict(status='running',completed_training_steps=count,last_iteration=iteration,devices=devices,
                formal_training=False,checkpoint_sha256=self.plan['checkpoint_sha256'])
            codec.write_json(Path(self.plan['output'])/'training_verification.json',report)
            print('[DUAL GPU VERIFY] '+json.dumps(report),flush=True)
            if count==self.plan['verify_steps']:
                report['status']='passed'
                live=context['live_feedback']
                report['Probe_updates']=live.updates
                report['IR_SH_feedback_verified']=live.sh_verified
                codec.write_json(Path(self.plan['output'])/'training_verification.json',report)
                live.close()
                raise TrainingVerificationComplete()


class ProbeInitializationComplete(Exception):
    pass


class Boundary:
    def __init__(self,plan):self.plan=plan
    def __call__(self,L):
        import torch
        from utils import roadblock_c
        plan=self.plan
        # Keep CPU camera tensors and CPU RNG bytes on CPU; remap original CUDA tensors to the selected worker GPU.
        state=torch.load(plan['checkpoint'],map_location=lambda storage,loc:storage if loc=='cpu' else storage.cuda(0))
        if codec.semantic_parts(state,portable=True)!=plan['checkpoint_parts']:raise RuntimeError('Checkpoint semantic state changed')
        state,changes=adapted_state(state,plan['command'],Path(plan['source']))
        rng_extension=None
        if plan.get('rgb_gpu') is not None:
            saved_cuda=state['rng']['cuda']
            if len(saved_cuda)!=1:raise RuntimeError('Dual-GPU continuation expects an original single-GPU checkpoint')
            primary_before=codec.digest(saved_cuda[0],portable=True)
            state=dict(state,rng=dict(state['rng'],cuda=[saved_cuda[0],torch.cuda.get_rng_state(1)]))
            if codec.digest(state['rng']['cuda'][0],portable=True)!=primary_before:
                raise RuntimeError('Primary saved CUDA RNG changed')
            rng_extension=dict(primary_saved_RNG_preserved=True,secondary='New device RNG from deterministic training initialization',
                original_checkpoint_semantics_verified_before_extension=True)
        with verified_codec(state,plan['checkpoint_sources']) as normalized:
            values,parts=codec.restore_state(L,state)
        if L['live_feedback'].problem is not None or L['live_feedback'].updates:
            raise RuntimeError('Probe was initialized before the boundary restore')
        original_best=(values['best_iteration'],values['best_psnr'])
        values['start_iteration']=20000
        values['testing_iterations']=sorted(set(values['testing_iterations'])|set(range(21000,30001,1000)))
        values['saving_iterations']=sorted(set(values['saving_iterations'])|{30000})
        baseline=plan['baseline_metrics'].get('IR',{}).get('PSNR')
        if baseline is not None:values.update(best_psnr=float(baseline),best_iteration=20000)
        current=dict(L,**values)
        interval=(1./max(1,len(current['train_cameras'])) if current['fixed_time_interval'] is None
                  else current['fixed_time_interval']*L['opt'].temporal_jitter_scale)
        # Restoration has already been checked byte-for-byte. Release only the
        # serialized container; restored Parameters/Adam/cameras own their data.
        del state
        gc.collect()
        torch.cuda.empty_cache()
        if plan.get('probe_init_only', False):
            before_main = codec.digest({k:codec.dump_wrapper(current[k]) for k in codec.WRAPPERS},portable=True)
        roadblock_c.prepare_probe(current,interval)
        if plan.get('probe_init_only', False):
            after_main = codec.digest({k:codec.dump_wrapper(current[k]) for k in codec.WRAPPERS},portable=True)
            if before_main != after_main:
                raise RuntimeError('Probe initialization changed main model/Adam state')
        if L['opt'].rgbt_save_best_eval_checkpoint:current['save_training_state'](30001)
        placement=None
        if plan.get('rgb_gpu') is not None:
            placement=place_rgb_on_secondary(L['rgb_geo_model'])
            codec.write_json(Path(plan['output'])/'dual_gpu_placement.json',dict(placement,rng_extension=rng_extension,
                primary=plan['gpu'],secondary=plan['rgb_gpu']))
            print('[DUAL GPU] IR/Probe/render/shared Gaussians=cuda:0; RGB geometry/Adam=cuda:1; autograd copies enabled',flush=True)
        L['progress_bar'].reset(total=10000)
        codec.write_json(Path(plan['output'])/'restore_audit.json',dict(status='passed',first_iteration=20001,last_iteration=30000,
            checkpoint_sha256=plan['checkpoint_sha256'],restored_parts=parts,dual_gpu_placement=placement,RNG_device_extension=rng_extension,full_Adam_camera_stack_DropGaussian_RNG_restored=True,
            audited_source_compatibility=plan.get('audited_source_compatibility',[]),
            relocated_or_completed_pending_inputs=changes,verified_relocated_functions=sorted(normalized),
            historical_best=dict(iteration=original_best[0],PSNR=original_best[1]),baseline_test_metrics=plan['baseline_metrics'],
            reporting_only_changes=['Extend test evaluations to 30k','Track best saved model from the retained 20k baseline']))
        print('[FULL-STATE RESUME] next_iteration=20001 end=30000; Adam/cameras/RNG restored; C Probe initialized',flush=True)
        if plan.get('probe_init_only', False):
            live=L['live_feedback']
            if live.updates or live.last_step or live._varpro['solver_calls']:
                raise RuntimeError('Initialization-only check performed an optimization update')
            codec.write_json(Path(plan['output'])/'probe_initialization_check.json',dict(
                status='passed',training_iterations=0,optimizer_updates=0,
                main_model_and_Adam_unchanged=True,full_state_restore_passed=True,
                checkpoint_sha256=plan['checkpoint_sha256'],points=len(L['gaussians'].get_xyz),
                fit_views=len(live.problem.roles['fit']),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
            raise ProbeInitializationComplete()
        gc.collect()
        return values

def worker(path):
    import torch
    plan=json.loads(Path(path).read_text());os.chdir(ROOT)
    torch.set_num_threads(plan['threads']);torch.set_num_interop_threads(1)
    expected_devices=2 if plan.get('rgb_gpu') is not None else 1
    if torch.cuda.device_count()!=expected_devices:raise RuntimeError('Wrong number of explicitly selected GPUs')
    for i in range(expected_devices):
        with torch.cuda.device(i):
            torch.empty(1,device=torch.device('cuda',i))
            torch.cuda.reset_peak_memory_stats(i)
    base.check_hashes(plan['input_hashes']);base.check_hashes(plan['source_hashes'])
    sys.argv=plan['command'][2:]
    ns=dict(__name__='__main__',__file__=str(ROOT/'train.py'),resume_complete_boundary=Boundary(plan),resume_after_step=AfterStep(plan))
    original_step=torch.optim.Adam.step
    if plan.get('probe_init_only', False):
        def forbidden_step(*args, **kwargs):
            raise RuntimeError('Optimizer.step forbidden during initialization-only verification')
        torch.optim.Adam.step=forbidden_step
        torch.cuda.reset_peak_memory_stats()
    try:
        exec(compile(instrument((ROOT/'train.py').read_text()),str(ROOT/'train.py'),'exec'),ns)
    except TrainingVerificationComplete:
        if not plan.get('verify_steps'):raise
        base.check_hashes(plan['input_hashes']);base.check_hashes(plan['source_hashes'])
        print('[TRAINING VERIFICATION] PASSED: '+str(Path(plan['output'])/'training_verification.json'),flush=True)
        return
    except ProbeInitializationComplete:
        if not plan.get('probe_init_only', False):raise
        base.check_hashes(plan['input_hashes']);base.check_hashes(plan['source_hashes'])
        print('[PROBE INITIALIZATION CHECK] PASSED; training iterations=0; optimizer steps forbidden; '+str(Path(plan['output'])/'probe_initialization_check.json'),flush=True)
        return
    finally:
        torch.optim.Adam.step=original_step
    if plan.get('probe_init_only', False):raise RuntimeError('Initialization-only guard was not reached')
    base.check_hashes(plan['input_hashes']);base.check_hashes(plan['source_hashes'])
    output=Path(plan['output']);audit=json.loads((output/'restore_audit.json').read_text())
    cache=torch.load(output/'point_cloud/iteration_30000/radiometric_probe.pt',map_location='cpu')
    if audit['first_iteration']!=20001 or not all(cache.get(k) for k in ('main_loss_feedback','IR_SH_feedback_verified','slope_learnable')):
        raise RuntimeError('Final Probe/main feedback verification failed')
    for name in ('point_cloud/iteration_30000/point_cloud.ply','Geometry/iteration_30000/geometry.pth',
                 'GeometryRGB/iteration_30000/geometry.pth'):
        if not (output/name).is_file():raise RuntimeError('Missing final model: '+name)
    codec.write_json(output/'main_training_complete.json',dict(status='complete',first_iteration=20001,last_iteration=30000,
        checkpoint_sha256=plan['checkpoint_sha256'],profile='c',main_feedback_verified=True,slope_learnable=True))
    print('COMPLETED: '+str(output),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--material-config',type=Path)
    p.add_argument('-m','--model-path',type=Path);p.add_argument('--mapping',type=Path)
    p.add_argument('--gpu',type=int,default=0);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--rgb-gpu',type=int,help='Physical nvidia-smi GPU index for the RGB geometry MLP and its Adam; primary GPU keeps IR/Probe/rendering')
    p.add_argument('--verify-steps',type=int,default=0,help='Explicit short training verification; stop after N real updates, leaving production iteration settings unchanged')
    p.add_argument('--check-only',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--probe-init-only',action='store_true',help='Restore and prepare Probe on the selected GPU, then stop; optimizer steps forbidden')
    p.add_argument('--check-report',type=Path);p.add_argument('--_worker',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a._worker:return worker(a._worker)
    if a.checkpoint is None or a.material_config is None:p.error('--checkpoint and --material-config are required')
    if a.threads<1:p.error('--threads must be positive')
    if a.rgb_gpu==a.gpu:p.error('--rgb-gpu must differ from --gpu')
    if a.verify_steps<0 or a.verify_steps>=10000:p.error('--verify-steps must be 0 (full run) or 1..9999')
    if a.verify_steps and (a.check_only or a.probe_init_only):p.error('Training verification cannot be combined with initialization-only checks')
    if a.check_only and a.probe_init_only:p.error('Choose CPU check-only or GPU probe-init-only')
    import torch
    torch.set_num_threads(a.threads)
    state,launch,reference=load_source(a.checkpoint)
    source=Path(state['config']['dataset']['source_path']).resolve();config=base.resolve(a.material_config)
    output=base.resolve(a.model_path) if a.model_path else ROOT/'outputs'/(source.name+'_C_resume20k_'+time.strftime('%Y%m%d_%H%M%S'))
    protected=[source,a.checkpoint.resolve().parent]
    if any(output==q or q in output.parents or output in q.parents for q in protected):raise ValueError('Output overlaps the source dataset/checkpoint')
    mapping=base.resolve(a.mapping) if a.mapping else output/'dn_mapping/mapping.json'
    command=command_for(launch,source,config,output,mapping)
    _,changes=adapted_state(state,command,source);instrument((ROOT/'train.py').read_text())
    if a.dry_run:
        print('[DRY RUN] full-state 20000 -> 20001..30000; GPU not queried; no outputs or fitting')
        print('[TRAIN TEMPLATE] '+base.format_command(command));return
    audit=base.audit_scene(source,config,'','swap',a.threads)
    report=dict(status='passed',scene=str(source),checkpoint=reference['checkpoint'],checkpoint_sha256=reference['checkpoint_sha256'],
        config_changes=changes,train_frames=len(audit['train']),test_frames=len(audit['test']),
        baseline_metrics=reference['baseline_metrics'],actual_training_steps=0,actual_optimizer_updates=0)
    if a.check_only:
        report['CPU_real_model_Adam_roundtrip']=cpu_wrapper_check(state,reference['checkpoint_sources'])
        report['CUDA_initialized']=torch.cuda.is_initialized()
        report['CUDA_RNG_note']='Saved bytes preserved; actual live CUDA RNG restoration is checked by the worker at launch.'
        if a.check_report:codec.write_json(a.check_report,report)
        print(json.dumps(report,indent=2,default=str));return
    gpu=base.gpu_selection(a.gpu)
    rgb_gpu=base.gpu_selection(a.rgb_gpu) if a.rgb_gpu is not None else None
    if output.exists():raise FileExistsError('Choose a fresh output: '+str(output))
    output.mkdir(parents=True);codec.write_json(output/'scene_input_audit.json',audit)
    if not a.mapping:
        base.checked_run([sys.executable,'-B','-u',str(ROOT/'tools/fit_flir_display_mapping.py'),'fit','--scene',str(source),
            '--output',str(mapping.parent),'--model','monotone','--order','colorize_then_resize','--geometry','affine',
            '--steps','800','--pixels','2048','--val-every','5','--png-byte-order','swap','--device','cpu','--threads',str(a.threads)])
    base.validate_mapping(mapping,audit,a.threads)
    inputs=dict(audit['input_hashes']);inputs[reference['checkpoint']]=reference['checkpoint_sha256']
    for f in [mapping,mapping.parent/'manifest.json']:inputs[str(f)]=codec.file_sha(f)
    sources=[ROOT/'train.py',Path(__file__).resolve(),ROOT/'tools/full_training_state.py',ROOT/'tools/train_rgbt_scene.py',
        ROOT/'tools/fit_flir_display_mapping.py',ROOT/'tools/probe_full_sh_attributes.py']
    for directory in ('arguments','scene','utils','gaussian_renderer'):sources.extend((ROOT/directory).rglob('*.py'))
    source_hashes={str(f):codec.file_sha(f) for f in sources if not f.name.startswith('._')}
    plan=dict(reference,source=str(source),output=str(output),command=command,threads=a.threads,
        input_hashes=inputs,source_hashes=source_hashes,gpu=gpu,rgb_gpu=rgb_gpu,verify_steps=a.verify_steps,probe_init_only=a.probe_init_only)
    path=output/'continuation_launch.json';codec.write_json(path,plan);del state;gc.collect()
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=(','.join(str(g['cuda_ordinal']) for g in (gpu,rgb_gpu)) if rgb_gpu else str(gpu['cuda_ordinal'])),
        OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS=str(a.threads),
        NUMEXPR_NUM_THREADS=str(a.threads),PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    env.setdefault('PYTORCH_CUDA_ALLOC_CONF','max_split_size_mb:128,garbage_collection_threshold:0.8')
    base.gpu_selection(a.gpu)
    if a.rgb_gpu is not None:base.gpu_selection(a.rgb_gpu)
    base.checked_run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--_worker',str(path)],env)

if __name__=='__main__':main()
