"""Prospective paired Lift evaluation, 21 frozen policies, 50 fresh states, two lighting modes."""
import argparse
import copy
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
from datetime import datetime
import zipfile

import shared_common_validation as common
from external_lighting_rules import lighting_xml, SOURCE_SHA256

HERE=Path(__file__).resolve().parent
POINTER='outputs/final_lighting_eval_latest.txt'
CONDITIONS=('native','external_lighting')
CASE_SEED=6319000
LIGHT_SEED=7419000
ORDER_SEED=8519000
MAX_RGB_CHANNEL_DIFFERENCE=1
MAX_CHANGED_PIXEL_FRACTION=.001
STATE_TOL=1e-10
STOP=False


def physical_duplicate(a,b):
    import numpy as np
    # MuJoCo flattened state starts with time. Different time alone is not a new physical state.
    return a.shape==b.shape and bool(np.allclose(a[1:],b[1:],atol=STATE_TOL,rtol=0))


def compare_obs(actual,reference):
    import numpy as np
    assert actual.keys()==reference.keys()
    robot_error=0.
    for key in actual:
        assert actual[key].shape==reference[key].shape and np.isfinite(actual[key]).all()
        if key!='agentview_image':
            error=float(np.max(np.abs(actual[key]-reference[key])))
            assert error<=STATE_TOL, f'Robot observation mismatch: {key} {error}'
            robot_error=max(robot_error,error)
    assert actual['agentview_image'].shape==(84,84,3) and actual['agentview_image'].dtype==np.uint8
    delta=np.abs(actual['agentview_image'].astype(np.int16)-reference['agentview_image'].astype(np.int16))
    maximum=int(delta.max());fraction=float(np.any(delta>0,axis=-1).mean())
    assert maximum<=MAX_RGB_CHANNEL_DIFFERENCE and fraction<=MAX_CHANGED_PIXEL_FRACTION, 'Initial image differs from frozen lighting reference'
    return dict(robot_max_abs_error=robot_error,rgb_max_channel_difference=maximum,rgb_changed_pixel_fraction=fraction)


def dispose(env):
    if env is None:return
    for _ in range(6):
        if callable(getattr(env,'close',None)):env.close();return
        env=getattr(env,'env',None)
        if env is None:return


def get_runtime(torch,ObsUtils):
    import robosuite
    import robosuite.macros as macros
    result=common.runtime_fingerprint(torch,ObsUtils)
    assert result==common.read(HERE/'common_validation_runtime.json'), 'Runtime differs from completed common MSE evaluation'
    assert robosuite.__version__=='1.5.1' and macros.IMAGE_CONVENTION=='opengl'
    result.update(robosuite=robosuite.__version__,image_convention=macros.IMAGE_CONVENTION,
                  final_evaluator_sha256=common.sha(__file__))
    return result


def completed_common(project,registry):
    provenance=common.read(HERE/'common_validation_provenance.json')
    pointer=project/common.POINTER
    root=Path(pointer.read_text(encoding='utf-8').strip()).resolve()
    assert root.parent==project/'outputs'
    assert common.sha(root/'plan.json')==provenance['plan_sha256']
    assert common.sha(root/'registry.json')==provenance['registry_sha256']==common.sha(HERE/'model_registry.json')
    summary=common.read(root/'summary.json')
    assert summary['status']=='completed' and len(summary['models'])==21
    assert common.read(root/'runtime.json')==common.read(HERE/'common_validation_runtime.json')
    for record,model in zip(summary['models'],registry['models']):assert common.verify_completed(root,model)==record


def metadata_check(registry,torch):
    first=None
    for model in registry['models']:
        ckpt=torch.load(model['checkpoint'],map_location='cpu',weights_only=False)
        common.saved_config_check(ckpt['config'],model['config_content'])
        meta=copy.deepcopy(ckpt['env_metadata'])
        assert meta['env_name']=='Lift'
        if first is None:first=meta
        else:assert meta==first, f'Saved environment metadata differ: {model["model_id"]}'
        del ckpt
    return first


def make_trials(models,cases,phase):
    chosen=[m for m in models if phase=='main' or m['model_id'] in ('noaug_seed1','shuffled_seed1','darkening_seed1')]
    assert len(chosen)==(21 if phase=='main' else 3)
    rng=random.Random(ORDER_SEED+(1 if phase=='smoke' else 0))
    rng.shuffle(chosen)
    result=[]
    for model in chosen:
        offset=models.index(model)
        ordered=cases[offset%len(cases):]+cases[:offset%len(cases)]
        for case in ordered:
            modes=CONDITIONS if (case['index']+model['seed'])%2==0 else CONDITIONS[::-1]
            for mode in modes:
                result.append(dict(trial_id=f'{model["model_id"]}__{case["case_id"]}__{mode}',
                    model_id=model['model_id'],condition=model['condition'],training_seed=model['seed'],
                    case_id=case['case_id'],case_index=case['index'],lighting=mode,
                    rollout_seed=9619000+case['index'],phase=phase))
    assert len({r['trial_id'] for r in result})==len(result)==(2100 if phase=='main' else 12)
    return result


def read_cases(path,group):
    import h5py
    import numpy as np
    cases=[]
    with h5py.File(path,'r') as f:
        for name in sorted(f[group]):
            g=f[group][name]
            item=dict(case_id=name,index=int(g.attrs['index']),state=g['state'][:],
                model=str(g.attrs['native_model_xml']),external_model=str(g.attrs['external_model_xml']),
                ep_meta=str(g.attrs['ep_meta']),lighting_seed=int(g.attrs['lighting_seed']),
                observations={mode:{k:np.array(v) for k,v in g['observations'][mode].items()} for mode in CONDITIONS})
            cases.append(item)
    assert len(cases)==(50 if group=='main' else 2)
    return cases


def freeze(project,torch,FileUtils,ObsUtils):
    import h5py
    import numpy as np
    project=Path(project).resolve();pointer=project/POINTER
    if pointer.exists():
        root=Path(pointer.read_text(encoding='utf-8').strip());preflight(root,project)
        assert common.read(root/'plan.json')['runtime']==get_runtime(torch,ObsUtils)
        print(f'FINAL_LIGHTING_ALREADY_FROZEN: {root}',flush=True);return
    registry=common.read(HERE/'model_registry.json');common.verify_registry(registry)
    completed_common(project,registry)
    runtime=get_runtime(torch,ObsUtils);meta=metadata_check(registry,torch)
    old_archive=project/'outputs/baseline_clean_eval_20261102_172658/rollouts.hdf5'
    assert common.sha(old_archive)=='2979ac149ec7f7aee940c02cde6c4d5bf53d8254caa96f2f2b183cc7ec25868a'
    excluded=[]
    with h5py.File(old_archive,'r') as f:
        assert len(f['data'])==50
        excluded.extend(np.asarray(g['states'][0],dtype=np.float64) for g in f['data'].values())
    with h5py.File(registry['source_dataset'],'r') as f:
        assert len(f['data'])==200
        excluded.extend(np.asarray(g['states'][0],dtype=np.float64) for g in f['data'].values())
    root=project/'outputs'/f'final_lighting_eval_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    root.mkdir(parents=True,exist_ok=False)
    (root/'registry.json').write_bytes((HERE/'model_registry.json').read_bytes())
    plan=dict(status='building_cases_before_performance',created_utc=common.now(),evaluator_sha256=common.sha(__file__),
        helper_sha256=common.sha(common.__file__),rule_sha256=common.sha(HERE/'external_lighting_rules.py'),
        upstream_rule_sha256=SOURCE_SHA256,project=str(project),registry_sha256=common.sha(root/'registry.json'),
        source_sha256=registry['source_sha256'],runtime=runtime,environment_metadata=meta,
        models=21,main_cases=50,smoke_cases=2,horizon=400,repeats=1,conditions=list(CONDITIONS),
        case_seed_base=CASE_SEED,lighting_seed_base=LIGHT_SEED,model_order_seed=ORDER_SEED,
        state_tolerance=STATE_TOL,max_rgb_channel_difference=MAX_RGB_CHANNEL_DIFFERENCE,max_changed_pixel_fraction=MAX_CHANGED_PIXEL_FRACTION,
        cases=[],trial_plan={},
        limits=['Published RoboSaGA lighting-only rule adapted to current robosuite; not full benchmark reproduction',
                'Per-episode static diffuse RGB sampled independently per channel in [0.1,0.8]; no pixel scaling or time-varying lights',
                '50 fresh states shared across models, not 150 distinct states per condition',
                'One Lift task and three training seeds; no real-robot/general lighting claim',
                'Final outcomes must not be used to change models, test difficulty or checkpoint selection'])
    common.write(root/'plan.json',plan)
    policy,ckpt=common.load_policy(registry['models'][0],torch,FileUtils)
    cfg=registry['models'][0]['config_content']['observation']['modalities']['obs']
    keys=list(cfg['low_dim'])+list(cfg['rgb']);assert 'object' not in keys
    seen=[];archive=root/'cases.hdf5'
    try:
        with h5py.File(archive,'x') as f:
            for phase,count in [('smoke',2),('main',50)]:
                dest=f.create_group(phase)
                for local_index in range(count):
                    index=local_index+(0 if phase=='smoke' else 2)
                    seed=CASE_SEED+index
                    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                    env=None
                    try:
                        # Fresh native environment for every sample prevents previous lighting edits carrying over.
                        env,_=FileUtils.env_from_checkpoint(ckpt_dict=copy.deepcopy(ckpt),render=False,render_offscreen=True,verbose=False)
                        env.reset();state=copy.deepcopy(env.get_state())
                        vector=np.asarray(state['states'],dtype=np.float64)
                        assert vector.ndim==1 and np.isfinite(vector).all()
                        assert all(v.shape==vector.shape for v in excluded), 'State layouts differ; duplicate audit cannot be completed'
                        assert not any(physical_duplicate(vector,v) for v in excluded+seen), 'Duplicate initial physical state; stop without resampling'
                        raw_native=env.reset_to(copy.deepcopy(state))
                        assert np.allclose(env.get_state()['states'],vector,atol=STATE_TOL,rtol=0)
                        assert not env.is_success()['task']
                        external,samples=lighting_xml(state['model'],LIGHT_SEED+index)
                        other=copy.deepcopy(state);other['model']=external
                        raw_external=env.reset_to(other)
                        assert np.allclose(env.get_state()['states'],vector,atol=STATE_TOL,rtol=0)
                        native={k:np.array(raw_native[k],copy=True) for k in keys}
                        changed={k:np.array(raw_external[k],copy=True) for k in keys}
                        for k in keys:
                            if k!='agentview_image':assert np.array_equal(native[k],changed[k])
                        assert native['agentview_image'].shape==(84,84,3) and native['agentview_image'].dtype==np.uint8
                        assert np.any(native['agentview_image']!=changed['agentview_image'])
                        case_id=f'{phase}_{local_index:03d}';g=dest.create_group(case_id)
                        g.create_dataset('state',data=vector)
                        g.attrs.update(index=index,native_model_xml=state['model'],external_model_xml=external,
                                       ep_meta=state.get('ep_meta','{}'),lighting_seed=LIGHT_SEED+index)
                        ob=g.create_group('observations')
                        for mode,observations in [('native',native),('external_lighting',changed)]:
                            subgroup=ob.create_group(mode)
                            for k,value in observations.items():subgroup.create_dataset(k,data=value)
                        seen.append(vector.copy())
                        plan['cases'].append(dict(case_id=case_id,index=index,phase=phase,case_seed=seed,
                            lighting_seed=LIGHT_SEED+index,lighting_samples=samples,
                            state_sha256=hashlib.sha256(vector.tobytes()).hexdigest(),
                            native_xml_sha256=hashlib.sha256(state['model'].encode()).hexdigest(),
                            external_xml_sha256=hashlib.sha256(external.encode()).hexdigest()))
                    finally:dispose(env)
                    print(f'FINAL_CASES_PREPARED: {len(seen)}/52',flush=True)
    finally:
        del policy,ckpt
        gc.collect();torch.cuda.empty_cache()
    plan['case_archive_sha256']=common.sha(archive)
    plan['duplicate_audit']=dict(previous_development_states=50,original_demonstration_initial_states=200,
        all_state_layouts_matched=True,comparison='all flattened state components except time, atol=1e-10',
        duplicate_states=0,smoke_and_main_disjoint=True,no_outcome_based_resampling=True)
    plan['trial_plan']={phase:make_trials(registry['models'],[c for c in plan['cases'] if c['phase']==phase],phase) for phase in ('smoke','main')}
    plan.update(status='frozen_before_performance',finished_case_preparation_utc=common.now())
    common.write(root/'plan.json',plan)
    pointer.write_text(str(root)+'\n',encoding='utf-8')
    print(f'FINAL_LIGHTING_PLAN_FROZEN: 52 fresh states; 12 smoke and 2100 main trials; no success-rate evaluation run. {root}',flush=True)


def preflight(root,project):
    plan=common.read(root/'plan.json');registry=common.read(root/'registry.json')
    assert plan['status']=='frozen_before_performance'
    assert plan['evaluator_sha256']==common.sha(__file__) and plan['helper_sha256']==common.sha(common.__file__)
    assert plan['rule_sha256']==common.sha(HERE/'external_lighting_rules.py') and plan['upstream_rule_sha256']==SOURCE_SHA256
    assert plan['registry_sha256']==common.sha(root/'registry.json')==common.sha(HERE/'model_registry.json')
    assert plan['horizon']==400 and plan['repeats']==1 and plan['conditions']==list(CONDITIONS)
    assert plan['state_tolerance']==STATE_TOL and plan['max_rgb_channel_difference']==MAX_RGB_CHANNEL_DIFFERENCE
    assert plan['max_changed_pixel_fraction']==MAX_CHANGED_PIXEL_FRACTION
    assert common.sha(root/'cases.hdf5')==plan['case_archive_sha256']
    common.verify_registry(registry);completed_common(project,registry)
    for phase in ('smoke','main'):
        frozen=[c for c in plan['cases'] if c['phase']==phase]
        assert make_trials(registry['models'],frozen,phase)==plan['trial_plan'][phase]
        loaded=read_cases(root/'cases.hdf5',phase)
        assert [c['case_id'] for c in loaded]==[c['case_id'] for c in frozen]
        for a,b in zip(loaded,frozen):
            assert hashlib.sha256(a['state'].tobytes()).hexdigest()==b['state_sha256']
            assert hashlib.sha256(a['model'].encode()).hexdigest()==b['native_xml_sha256']
            assert hashlib.sha256(a['external_model'].encode()).hexdigest()==b['external_xml_sha256']
    return plan,registry


def run_episode(policy,env,case,trial,keys,horizon):
    import numpy as np
    mode=trial['lighting'];policy.start_episode()
    state=dict(states=case['state'],model=case['model'] if mode=='native' else case['external_model'],ep_meta=case['ep_meta'])
    raw=env.reset_to(copy.deepcopy(state))
    restored=np.asarray(env.get_state()['states'],dtype=np.float64)
    error=float(np.max(np.abs(restored-case['state'])))
    assert error<=STATE_TOL and not env.is_success()['task']
    initial={k:np.array(raw[k],copy=True) for k in keys}
    checks=compare_obs(initial,case['observations'][mode])
    started=time.perf_counter()
    for step in range(horizon):
        obs={k:raw[k] for k in keys}
        action=np.asarray(policy(ob=obs))
        assert action.shape==(7,) and np.isfinite(action).all()
        raw,reward,done,_=env.step(action)
        assert np.isfinite(reward) and all(np.isfinite(raw[k]).all() for k in keys)
        success=bool(env.is_success()['task'])
        if success:break
        assert not done, 'Unexpected early environment termination; technical error, not task failure'
    return dict(success=int(success),steps=step+1,termination='success' if success else 'horizon',
        state_restore_max_abs_error=error,initial_checks=checks,episode_seconds_excluding_reset=time.perf_counter()-started)


def validate_record(row,trial,plan_hash,model_hash):
    assert all(row.get(k)==v for k,v in trial.items())
    assert row['status']=='completed' and row['plan_sha256']==plan_hash and row['checkpoint_sha256']==model_hash
    assert type(row['success']) is int and row['success'] in (0,1) and 1<=row['steps']<=400
    assert row['termination']==('success' if row['success'] else 'horizon')
    if not row['success']:assert row['steps']==400
    assert row['state_restore_max_abs_error']<=STATE_TOL
    checks=row['initial_checks']
    assert checks['robot_max_abs_error']<=STATE_TOL and checks['rgb_max_channel_difference']<=MAX_RGB_CHANNEL_DIFFERENCE
    assert checks['rgb_changed_pixel_fraction']<=MAX_CHANGED_PIXEL_FRACTION


def records(root,phase,plan,registry,require_all=True):
    by_model={m['model_id']:m for m in registry['models']};result=[]
    expected={r['trial_id'] for r in plan['trial_plan'][phase]}
    existing={p.stem for p in (root/'trials'/phase).glob('*.json')}
    assert existing<=expected, 'Unexpected or duplicate trial identities'
    if require_all:assert existing==expected, f'Incomplete {phase}: {len(existing)}/{len(expected)}'
    for trial in plan['trial_plan'][phase]:
        p=root/'trials'/phase/f'{trial["trial_id"]}.json'
        if p.exists():
            row=common.read(p);validate_record(row,trial,common.sha(root/'plan.json'),by_model[trial['model_id']]['checkpoint_sha256']);result.append(row)
    return result


def require_smoke(root,plan,registry):
    gate=common.read(root/'smoke_completed.json')
    assert gate['status']=='completed' and gate['plan_sha256']==common.sha(root/'plan.json')
    rows=records(root,'smoke',plan,registry)
    assert len(rows)==12 and gate['trial_records']==rows
    return gate


def signal_stop(signum,frame):
    global STOP
    if STOP:raise KeyboardInterrupt('Forced stop; any unfinished trial has no completed record')
    STOP=True
    print('STOP_REQUESTED: finish current trial, save it, then pause. Main can resume.',flush=True)


def run(root,phase,plan,registry,torch,FileUtils,ObsUtils):
    global STOP
    STOP=False
    actual=get_runtime(torch,ObsUtils);assert actual==plan['runtime']
    if phase=='main':assert require_smoke(root,plan,registry)['runtime']==actual
    prior=records(root,phase,plan,registry,require_all=False)
    done={r['trial_id'] for r in prior}
    cases={c['case_id']:c for c in read_cases(root/'cases.hdf5',phase)}
    by_model={m['model_id']:m for m in registry['models']}
    current=None;policy=env=ckpt=None
    directory=root/'trials'/phase;directory.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGINT,signal_stop)
    (root/'errors').mkdir(exist_ok=True)
    try:
        for trial in plan['trial_plan'][phase]:
            if trial['trial_id'] in done:continue
            if STOP:break
            model=by_model[trial['model_id']]
            if current!=model['model_id']:
                dispose(env);env=None
                if policy is not None:del policy,ckpt;gc.collect();torch.cuda.empty_cache()
                policy,ckpt=common.load_policy(model,torch,FileUtils)
                assert ckpt['env_metadata']==plan['environment_metadata']
                env,_=FileUtils.env_from_checkpoint(ckpt_dict=copy.deepcopy(ckpt),render=False,render_offscreen=True,verbose=False)
                cfg=model['config_content']['observation']['modalities']['obs']
                keys=list(cfg['low_dim'])+list(cfg['rgb']);assert 'object' not in keys
                current=model['model_id']
            import numpy as np
            random.seed(trial['rollout_seed']);np.random.seed(trial['rollout_seed']);torch.manual_seed(trial['rollout_seed'])
            with torch.inference_mode():
                result=run_episode(policy,env,cases[trial['case_id']],trial,keys,400)
            row=dict(trial,**result,status='completed',recorded_utc=common.now(),
                plan_sha256=common.sha(root/'plan.json'),checkpoint_sha256=model['checkpoint_sha256'])
            validate_record(row,trial,common.sha(root/'plan.json'),model['checkpoint_sha256'])
            path=directory/f'{trial["trial_id"]}.json';assert not path.exists()
            common.write(path,row);done.add(trial['trial_id'])
            print(f'FINAL_{phase.upper()}_PROGRESS: {len(done)}/{len(plan["trial_plan"][phase])} {trial["trial_id"]} success={row["success"]} steps={row["steps"]}',flush=True)
            common.write(root/f'{phase}_progress.json',dict(status='running',completed=len(done),planned=len(plan['trial_plan'][phase]),plan_sha256=common.sha(root/'plan.json')))
    except BaseException as error:
        common.write(root/'errors'/f'{phase}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.json',
            dict(status='technical_error',trial=trial,error=f'{type(error).__name__}: {error}',not_a_policy_failure=True))
        raise
    finally:dispose(env)
    if len(done)<len(plan['trial_plan'][phase]):
        common.write(root/f'{phase}_progress.json',dict(status='paused',completed=len(done),planned=len(plan['trial_plan'][phase]),plan_sha256=common.sha(root/'plan.json')))
        print(f'FINAL_EVALUATION_PAUSED: {len(done)} completed {phase} trials; rerun same command to resume.',flush=True);return
    rows=records(root,phase,plan,registry)
    if phase=='smoke':
        common.write(root/'smoke_completed.json',dict(status='completed',plan_sha256=common.sha(root/'plan.json'),runtime=actual,trial_records=rows))
        print('FINAL_LIGHTING_SMOKE_PASSED: 12 technical trials; policy failures allowed; main NOT run.',flush=True)
    else:
        collect(root,plan,registry)
        print('FINAL_LIGHTING_MAIN_COMPLETED: 2100/2100 trials.',flush=True)


def collect(root,plan,registry):
    import statistics
    rows=records(root,'main',plan,registry)
    model_rows=[];condition_rows=[]
    for model in registry['models']:
        for mode in CONDITIONS:
            rr=[r for r in rows if r['model_id']==model['model_id'] and r['lighting']==mode]
            assert len(rr)==50 and len({r['case_id'] for r in rr})==50
            successes=sum(r['success'] for r in rr)
            model_rows.append(dict(model_id=model['model_id'],condition=model['condition'],seed=model['seed'],lighting=mode,trials=50,successes=successes,success_rate=successes/50))
    for condition in ('noaug','shuffled','brightening','darkening','mixed','sigma002','sigma010'):
        for mode in CONDITIONS:
            rr=[r for r in model_rows if r['condition']==condition and r['lighting']==mode]
            assert len(rr)==3
            condition_rows.append(dict(condition=condition,lighting=mode,n_training_seeds=3,
                mean_success_rate=statistics.mean(r['success_rate'] for r in rr),
                seed_sample_sd=statistics.stdev(r['success_rate'] for r in rr)))
    common.write(root/'summary.json',dict(status='completed',plan_sha256=common.sha(root/'plan.json'),models=model_rows,conditions=condition_rows,
        interpretation='50 shared fresh initial states, one execution per model/lighting/state; three training seeds; published-rule adaptation'))
    for name,rr in [('model_success_rates.csv',model_rows),('condition_success_rates.csv',condition_rows)]:
        with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    project=Path(plan['project']);target=project/'outputs/final_lighting_evaluation_latest.zip';partial=target.with_suffix('.partial.zip')
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.name!='.common_validation.lock':z.write(p,(Path(root.name)/p.relative_to(root)).as_posix())
        for name in ('evaluate_final_lighting.py','shared_common_validation.py','external_lighting_rules.py',
                     'common_validation_provenance.json','common_validation_runtime.json','README.md',
                     'upstream/saga_utils.py.source.txt'):
            z.write(HERE/name,'scripts/'+name)
    with zipfile.ZipFile(partial) as z:assert z.testzip() is None
    os.replace(partial,target)
    print(f'FINAL_LIGHTING_RECORDS_READY: {target}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['freeze','check','smoke','main','status','collect'])
    p.add_argument('--project',type=Path,default=Path.cwd());a=p.parse_args();project=a.project.resolve()
    if a.phase=='status':
        root=Path((project/POINTER).read_text(encoding='utf-8').strip())
        plan=common.read(root/'plan.json');registry=common.read(root/'registry.json')
        for phase in ('smoke','main'):print(f'{phase}: {len(records(root,phase,plan,registry,False))}/{len(plan["trial_plan"][phase])}')
        print(f'FROZEN_EXPERIMENT: {root}');return
    if a.phase!='freeze':
        root=Path((project/POINTER).read_text(encoding='utf-8').strip()).resolve()
        assert root.parent==project/'outputs' and root.name.startswith('final_lighting_eval_')
        with common.lock(root):
            plan,registry=preflight(root,project)
            if a.phase=='check':
                print('FINAL_LIGHTING_FILES_CHECK_PASSED: cases, hashes, 12/2100 trial identities. Actual rollout smoke NOT run.');return
            if a.phase=='collect':require_smoke(root,plan,registry);collect(root,plan,registry);return
            assert Path(sys.prefix).resolve()==project/'.venv'
            import torch
            import robomimic.utils.file_utils as FileUtils
            import robomimic.utils.obs_utils as ObsUtils
            assert torch.cuda.is_available();common.configure_precision(torch)
            run(root,a.phase,plan,registry,torch,FileUtils,ObsUtils)
    else:
        assert Path(sys.prefix).resolve()==project/'.venv'
        import torch
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.obs_utils as ObsUtils
        assert torch.cuda.is_available();common.configure_precision(torch)
        freeze(project,torch,FileUtils,ObsUtils)


if __name__=='__main__':main()
