"""External MH preparation and bounded compatibility probe. NO training or main evaluation."""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime
import zipfile

import shared_validation as common
from sensitivity_helpers import transform

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'source/lift_mh_raw_v15.hdf5'
POINTER='outputs/mh_external_latest.txt'
STATE_TOLERANCE=1e-10
FACTORS=(1.,.8)
OBS_KEYS=('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','agentview_image')


def text(value):return value.decode('utf-8') if isinstance(value,bytes) else str(value)


def physics_core(metadata):
    kwargs=metadata['env_kwargs']
    return dict(env_name=metadata['env_name'],type=metadata['type'],
        **{k:copy.deepcopy(kwargs[k]) for k in ['robots','control_freq','controller_configs','reward_shaping','lite_physics']})


def hash_trajectory(group):
    import numpy as np
    h=hashlib.sha256()
    for key,dtype in [('actions',np.float32),('states',np.float64)]:
        a=np.ascontiguousarray(group[key][:].astype(dtype));h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def same_physical_state(a,b):
    import numpy as np
    return a.shape==b.shape and bool(np.allclose(a[1:],b[1:],atol=STATE_TOLERANCE,rtol=0))


def audit_dataset(ph_path):
    import h5py
    import numpy as np
    spec=common.read(HERE/'dataset_spec.json')
    assert SOURCE.stat().st_size==spec['bytes'] and common.sha(SOURCE)==spec['sha256']
    with h5py.File(SOURCE,'r') as f,h5py.File(ph_path,'r') as ph:
        primary=sorted(f['mask/better'].asstr()[:].tolist(),key=lambda n:int(n.split('_')[-1]))
        assert primary==spec['primary_demos'] and len(primary)==100 and len(f['data'])==300
        assert set(primary).isdisjoint(spec['probe_demos'])
        assert len(ph['data'])==200
        ph_hashes={hash_trajectory(g) for g in ph['data'].values()}
        ph_initial=[g['states'][0] for g in ph['data'].values()]
        native_meta=json.loads(text(f['data'].attrs['env_args']))
        assert native_meta==spec['raw_environment_metadata']
        assert physics_core(native_meta)==physics_core(json.loads(text(ph['data'].attrs['env_args'])))
        assert physics_core(native_meta)==physics_core(common.read(HERE/'expected_environment_metadata.json'))
        rows=[];seen=[]
        for name in primary+spec['probe_demos']:
            g=f['data'][name];actions=g['actions'][:];states=g['states'][:]
            assert actions.ndim==states.ndim==2 and actions.shape[1]==7 and states.shape[1]==32 and len(actions)==len(states)
            assert np.isfinite(actions).all() and np.isfinite(states).all()
            assert hash_trajectory(g) not in ph_hashes, f'Trajectory overlaps PH: {name}'
            assert not any(same_physical_state(states[0],v) for v in ph_initial),f'Initial state overlaps PH: {name}'
            assert not any(same_physical_state(states[0],v) for v in seen),f'Duplicate MH initial state: {name}'
            seen.append(states[0].copy())
            rows.append(dict(demo=name,phase='main' if name in primary else 'probe',frames=len(actions),
                trajectory_sha256=hash_trajectory(g),state_sha256=hashlib.sha256(states[0].tobytes()).hexdigest(),
                model_xml_sha256=hashlib.sha256(text(g.attrs['model_file']).encode()).hexdigest()))
        assert sum(r['frames'] for r in rows if r['phase']=='main')==7228
    return rows


def prepare(project):
    pointer=project/POINTER
    if pointer.exists():
        root=Path(pointer.read_text(encoding='utf-8').strip());preflight(root,project)
        print(f'MH_EXTERNAL_ALREADY_PREPARED: {root}',flush=True);return
    registry=common.read(HERE/'model_registry.json');common.verify_registry(registry)
    audit=audit_dataset(registry['source_dataset']);spec=common.read(HERE/'dataset_spec.json')
    root=project/'outputs'/f'mh_external_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    root.mkdir(parents=True,exist_ok=False)
    (root/'registry.json').write_bytes((HERE/'model_registry.json').read_bytes())
    plan=dict(status='prepared_before_MH_inference',created_utc=common.now(),project=str(project),
        source_path=str(SOURCE),source_sha256=spec['sha256'],source_repository=spec['repository'],source_revision=spec['revision'],
        source_public_path=spec['source_path'],raw_environment_version=spec['raw_environment_metadata']['env_version'],
        probe_code_sha256=common.sha(__file__),helper_sha256=common.sha(common.__file__),pixel_helper_sha256=common.sha(HERE/'sensitivity_helpers.py'),
        registry_sha256=common.sha(root/'registry.json'),source_ph_sha256=registry['source_sha256'],
        main_demos=spec['primary_demos'],main_mask='better',main_frames=7228,probe_demos=spec['probe_demos'],data_audit=audit,
        model_ids=[m['model_id'] for m in registry['models']],models=21,training='none; all checkpoints remain frozen epoch 50',
        primary_input='native MH scene and camera observations',secondary_input='same image multiplied by 0.8; researcher-defined diagnostic',
        factors=list(FACTORS),future_mse_model_factor_pairs=42,future_rollout_trials=4200,
        future_rollout_cases=100,rollout_horizon=400,repeats=1,sequence_length=10,stride=10,batch_size=8,
        horizon_note='400 matches previous project evaluation; official MH registry recommends 500, so this is not exact MH benchmark reproduction',
        expected_runtime=common.read(HERE/'common_validation_runtime.json'),precision_policy=common.PRECISION_POLICY,
        agreement_tolerance=1e-4,state_tolerance=STATE_TOLERANCE,
        limits=['Official public demonstration subset used as a new test corpus relative to PH, not a canonical hidden benchmark test split',
                'Raw MH has states/actions/XML; image observations are reconstructed, not downloaded photographs',
                'Multiplying RGB by 0.8 is our stress condition, not a released external lighting dataset',
                'Probe uses different MH demonstrator groups than main better-100 subset; do not select models using main outcomes',
                'No main MSE/success results exist until a separate main evaluator runs'])
    common.write(root/'plan.json',plan);pointer.write_text(str(root)+'\n',encoding='utf-8')
    print(f'MH_EXTERNAL_PREPARED: better 100 demos / 7228 frames; 21 frozen policies; PH duplicates=0; probe and main NOT run. {root}',flush=True)


def preflight(root,project):
    root=root.resolve();assert root.parent==project/'outputs' and root.name.startswith('mh_external_')
    plan=common.read(root/'plan.json');registry=common.read(root/'registry.json')
    assert plan['status']=='prepared_before_MH_inference'
    assert plan['probe_code_sha256']==common.sha(__file__) and plan['helper_sha256']==common.sha(common.__file__)
    assert plan['pixel_helper_sha256']==common.sha(HERE/'sensitivity_helpers.py')
    assert plan['registry_sha256']==common.sha(root/'registry.json')==common.sha(HERE/'model_registry.json')
    assert plan['factors']==list(FACTORS) and plan['rollout_horizon']==400 and plan['models']==21
    common.verify_registry(registry);assert audit_dataset(registry['source_dataset'])==plan['data_audit']
    return plan,registry


def dispose(env):
    if env is None:return
    for _ in range(6):
        if callable(getattr(env,'close',None)):env.close();return
        env=getattr(env,'env',None)
        if env is None:return


def state_for(group,index):
    state=dict(model=text(group.attrs['model_file']),states=group['states'][index])
    if 'ep_meta' in group.attrs:state['ep_meta']=text(group.attrs['ep_meta'])
    return state


def checked_observation(raw):
    import numpy as np
    expected=dict(robot0_eef_pos=(3,),robot0_eef_quat=(4,),robot0_gripper_qpos=(2,),agentview_image=(84,84,3))
    for k,shape in expected.items():assert np.asarray(raw[k]).shape==shape and np.isfinite(raw[k]).all(),k
    assert raw['agentview_image'].dtype==np.uint8 and raw['agentview_image'].std()>1
    return {k:np.array(raw[k],copy=True) for k in OBS_KEYS}


def restore(env,state):
    import numpy as np
    raw=env.reset_to(copy.deepcopy(state));restored=np.asarray(env.get_state()['states'])
    assert restored.shape==state['states'].shape
    error=float(np.abs(restored-state['states']).max())
    assert error<=STATE_TOLERANCE,f'MH state restore error: {error}'
    return checked_observation(raw),error


def compare_observations(actual,reference):
    import numpy as np
    for k in OBS_KEYS[:-1]:assert np.max(np.abs(actual[k]-reference[k]))<=STATE_TOLERANCE,k
    delta=np.abs(actual['agentview_image'].astype(np.int16)-reference['agentview_image'].astype(np.int16))
    maximum=int(delta.max());fraction=float(np.any(delta>0,axis=-1).mean())
    assert maximum<=1 and fraction<=.001,'Repeated MH reset changed initial RGB beyond previous project bounds'
    return dict(rgb_max_channel_difference=maximum,rgb_changed_pixel_fraction=fraction)


def probe_windows(group):
    import numpy as np
    actions=group['actions'][:];sign=actions[:,6]
    closes=np.flatnonzero((sign[:-1]<0)&(sign[1:]>0))+1;assert len(closes)>0
    starts=[0,int(closes[0]//10*10)]
    if starts[1]==0:starts[1]=10
    assert len(actions)>starts[1]
    return [dict(start=s,length=min(10,len(actions)-s)) for s in starts],int(closes[0])


def make_env(ckpt,FileUtils):
    before=copy.deepcopy(ckpt['env_metadata'])
    env,_=FileUtils.env_from_checkpoint(ckpt_dict=copy.deepcopy(ckpt),render=False,render_offscreen=True,verbose=False)
    assert ckpt['env_metadata']==before,'Checkpoint metadata mutated during environment creation'
    return env


def render_probe_inputs(attempt,plan,ckpt,FileUtils):
    import h5py
    import numpy as np
    from PIL import Image
    observations={k:[] for k in OBS_KEYS};targets=[];lengths=[];windows=[];initials={};restore_errors=[]
    env=make_env(ckpt,FileUtils)
    try:
        with h5py.File(SOURCE,'r') as source:
            for demo in plan['probe_demos']:
                group=source['data'][demo];state=state_for(group,0);initial,error=restore(env,state);restore_errors.append(error)
                again,error=restore(env,state);restore_errors.append(error);repeat=compare_observations(again,initial)
                initials[demo]=dict(state=state,observations=initial,repeat_checks=repeat)
                assert not env.is_success()['task'],'Probe begins with task already solved'
                blocks,close=probe_windows(group)
                for block in blocks:
                    frames=np.minimum(np.arange(block['start'],block['start']+10),len(group['actions'])-1)
                    obs={k:[] for k in OBS_KEYS}
                    # Load original public XML at the start of each block; no light edits.
                    for j,t in enumerate(frames):
                        wanted=state_for(group,int(t)) if j==0 else dict(states=group['states'][int(t)])
                        raw,error=restore(env,wanted);restore_errors.append(error)
                        for k in OBS_KEYS:obs[k].append(raw[k])
                    for k in OBS_KEYS:
                        a=np.stack(obs[k]);observations[k].append(a if k=='agentview_image' else a.astype(np.float32))
                    targets.append(group['actions'][frames].astype(np.float32));lengths.append(block['length'])
                    windows.append(dict(demo=demo,**block))
                    for index,label in [(0,'initial')] if block['start']==0 else [(close-block['start'],'expert_first_close')]:
                        if not 0<=index<block['length']:continue
                        for factor in FACTORS:
                            image=transform({k:obs[k][index] for k in OBS_KEYS},factor)['agentview_image']
                            Image.fromarray(image).save(attempt/f'{demo}_{label}_factor{factor:.1f}.png')
    finally:dispose(env)
    raw={k:np.stack(v) for k,v in observations.items()};target=np.stack(targets)
    with (attempt/'actual_probe_inputs.npz').open('wb') as f:np.savez_compressed(f,**raw,targets=target,lengths=np.array(lengths))
    return raw,target,lengths,windows,initials,max(restore_errors)


def short_rollout(policy,env,state,reference,factor):
    import numpy as np
    policy.start_episode();raw,error=restore(env,state);repeat=compare_observations(raw,reference)
    assert not env.is_success()['task']
    inputs=[];actions=[]
    for step in range(5):
        altered=transform(raw,factor)
        if factor==1.:assert np.array_equal(altered['agentview_image'],raw['agentview_image'])
        else:assert np.any(altered['agentview_image']!=raw['agentview_image'])
        action=np.asarray(policy(ob=altered));assert action.shape==(7,) and np.isfinite(action).all()
        inputs.append(dict(step=step,raw_rgb_mean=float(raw['agentview_image'].mean()),actual_rgb_mean=float(altered['agentview_image'].mean())))
        actions.append(action.tolist());raw,reward,done,_=env.step(action);raw=checked_observation(raw)
        assert np.isfinite(reward) and not done
    return dict(steps=5,state_restore_max_error=error,repeat_checks=repeat,actual_inputs=inputs,actions=actions,
        success_flag_after_five_steps=bool(env.is_success()['task']),not_a_success_rate_evaluation=True)


def get_runtime(torch,ObsUtils):
    import robosuite
    import robosuite.macros as macros
    value=common.runtime_fingerprint(torch,ObsUtils)
    assert value==common.read(HERE/'common_validation_runtime.json')
    assert robosuite.__version__=='1.5.1' and macros.IMAGE_CONVENTION=='opengl'
    return dict(common_runtime=value,robosuite=robosuite.__version__,image_convention=macros.IMAGE_CONVENTION)


def probe(root,plan,registry,torch,FileUtils,ObsUtils):
    import numpy as np
    gate=root/'compatibility_report.json';runtime=get_runtime(torch,ObsUtils)
    if gate.exists():
        report=common.read(gate);assert report['status']=='passed' and report['plan_sha256']==common.sha(root/'plan.json') and report['runtime']==runtime
        collect(root,plan);print('MH_EXTERNAL_COMPATIBILITY_ALREADY_PASSED',flush=True);return
    attempt=root/'probe_attempts'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');attempt.mkdir(parents=True,exist_ok=False)
    expected_meta=common.read(HERE/'expected_environment_metadata.json');first=registry['models'][0]
    try:
        policy,ckpt=common.load_policy(first,torch,FileUtils);assert ckpt['env_metadata']==expected_meta
        raw,target,lengths,windows,initials,error=render_probe_inputs(attempt,plan,ckpt,FileUtils)
        del policy,ckpt;gc.collect();torch.cuda.empty_cache()
        checks=[];rollouts=[]
        for model in registry['models']:
            policy,ckpt=common.load_policy(model,torch,FileUtils);assert ckpt['env_metadata']==expected_meta
            env=None
            try:
                for factor in FACTORS:
                    altered=transform(raw,factor);pred=common.predict(policy,altered,torch,ObsUtils)
                    assert pred.shape==target.shape and np.isfinite(pred).all()
                    if factor==1.:assert np.array_equal(altered['agentview_image'],raw['agentview_image'])
                    else:assert np.any(altered['agentview_image']!=raw['agentview_image'])
                    agreement=common.agreement(policy,altered,pred,lengths,torch)
                    path=attempt/f'{model["model_id"]}_factor{factor:.1f}.npz'
                    np.savez_compressed(path,predictions=pred,targets=target,lengths=np.asarray(lengths))
                    checks.append(dict(model_id=model['model_id'],checkpoint_sha256=model['checkpoint_sha256'],factor=factor,
                        finite_predictions=True,batch_vs_rollout_max_error=agreement,prediction_file=path.name,prediction_sha256=common.sha(path),
                        actual_rgb_mean=float(altered['agentview_image'].mean())))
                    print(f'MH_EXTERNAL_INFERENCE_CHECK: {len(checks)}/42 {model["model_id"]} factor={factor}',flush=True)
                if model['model_id'] in ['noaug_seed1','shuffled_seed1','darkening_seed1']:
                    env=make_env(ckpt,FileUtils)
                    for demo,item in initials.items():
                        for factor in FACTORS:
                            with torch.inference_mode():row=short_rollout(policy,env,item['state'],item['observations'],factor)
                            rollouts.append(dict(model_id=model['model_id'],demo=demo,factor=factor,**row))
                            print(f'MH_EXTERNAL_SHORT_EXECUTION: {len(rollouts)}/12 {model["model_id"]} {demo} factor={factor}',flush=True)
            finally:dispose(env);del policy,ckpt;gc.collect();torch.cuda.empty_cache()
        assert len(checks)==42 and len(rollouts)==12
        assert {(c['model_id'],c['factor']) for c in checks}=={(m['model_id'],f) for m in registry['models'] for f in FACTORS}
        report=dict(status='passed',plan_sha256=common.sha(root/'plan.json'),runtime=runtime,attempt=str(attempt),
            probe_demos=plan['probe_demos'],disjoint_from_main_demos=True,windows=windows,max_state_restore_error=error,
            initial_repeat_checks={d:v['repeat_checks'] for d,v in initials.items()},
            inference_checks=checks,short_executions=rollouts,finished_utc=common.now(),
            not_evaluated=['main better-100 image extraction','main external-dataset MSE','main 400-step task success rates','any training'])
        common.write(gate,report);collect(root,plan)
        print('MH_EXTERNAL_COMPATIBILITY_PASSED: 21 models; 42 inference checks; 12 five-step executions. Main MSE/success evaluation NOT run.',flush=True)
    except BaseException as exc:
        common.write(attempt/'error.json',dict(status='technical_error',error=f'{type(exc).__name__}: {exc}',not_a_policy_failure=True));raise


def collect(root,plan):
    report=common.read(root/'compatibility_report.json')
    assert report['status']=='passed' and report['plan_sha256']==common.sha(root/'plan.json')
    assert len(report['inference_checks'])==42 and len(report['short_executions'])==12
    attempt=Path(report['attempt']);assert attempt.resolve().is_relative_to(root.resolve())
    for row in report['inference_checks']:assert common.sha(attempt/row['prediction_file'])==row['prediction_sha256']
    target=Path(plan['project'])/'outputs/mh_external_probe_latest.zip';temp=target.with_suffix('.partial.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['plan.json','registry.json','compatibility_report.json']:z.write(root/name,(Path(root.name)/name).as_posix())
        for p in attempt.rglob('*'):
            if p.is_file():z.write(p,(Path(root.name)/p.relative_to(root)).as_posix())
        for name in ['prepare_and_probe_mh.py','shared_validation.py','sensitivity_helpers.py','dataset_spec.json','expected_environment_metadata.json']:
            z.write(HERE/name,'scripts/'+name)
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    os.replace(temp,target);print(f'MH_EXTERNAL_PROBE_RECORDS_READY: {target}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['prepare','check','probe','collect'])
    p.add_argument('--project',type=Path,default=Path.cwd());a=p.parse_args();project=a.project.resolve()
    if a.phase=='prepare':prepare(project);return
    root=Path((project/POINTER).read_text(encoding='utf-8').strip()).resolve()
    with common.lock(root):
        plan,registry=preflight(root,project)
        if a.phase=='check':print('MH_EXTERNAL_FILES_CHECK_PASSED; actual GPU/rendering probe NOT run.');return
        if a.phase=='collect':collect(root,plan);return
        assert Path(sys.prefix).resolve()==project/'.venv'
        import torch
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.obs_utils as ObsUtils
        assert torch.cuda.is_available();common.configure_precision(torch);torch.manual_seed(20261125)
        probe(root,plan,registry,torch,FileUtils,ObsUtils)


if __name__=='__main__':main()
