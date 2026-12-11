"""Frozen brightness-only offline evaluation of 12 existing BC-RNNs. No training/simulator."""
import argparse
import copy
import gc
import os
from pathlib import Path
import sys
from datetime import datetime
import zipfile

import shared_validation as common

HERE=Path(__file__).resolve().parent
POINTER='outputs/brightness_sensitivity_latest.txt'
FACTORS=(1.,.95,.9,.85,.8)
CONDITIONS=('noaug','sigma002','shuffled','sigma010')
TOLERANCE=1e-4


def selected(registry):
    models=[m for c in CONDITIONS for m in registry['models'] if m['condition']==c]
    assert len(models)==12 and len({m['model_id'] for m in models})==12
    return models


def factor_id(factor):
    assert factor in FACTORS
    return f'b{round(factor*100):03d}'


def transform(raw,factor):
    import numpy as np
    assert factor in FACTORS
    result=dict(raw);image=raw['agentview_image']
    assert image.dtype==np.uint8 and image.shape[-3:]==(84,84,3)
    result['agentview_image']=image.copy() if factor==1. else np.clip(np.rint(image.astype(np.float32)*np.float32(factor)),0,255).astype(np.uint8)
    assert all(result[k] is raw[k] for k in raw if k!='agentview_image')
    assert result['agentview_image'].shape==image.shape
    if factor==1.:assert np.array_equal(result['agentview_image'],image)
    return result


def frame_arrays(cache,demos):
    import numpy as np
    target=np.concatenate([cache[d]['actions'] for d in demos])
    ids=np.concatenate([np.repeat(d,len(cache[d]['actions'])) for d in demos])
    frames=np.concatenate([np.arange(len(cache[d]['actions'])) for d in demos])
    return target,ids,frames


def metrics(pred,target,native,ids,frames):
    import numpy as np
    assert pred.shape==target.shape==native.shape and pred.ndim==2 and pred.shape[1]==7
    assert np.isfinite(pred).all() and np.isfinite(target).all() and np.isfinite(native).all()
    y=target[:,6];p=pred[:,6];relative=np.zeros(len(y),dtype=int);timing=[]
    assert set(np.unique(y))=={-1.,1.}
    for d in dict.fromkeys(ids.tolist()):
        mask=ids==d;truth=y[mask];pp=p[mask];changes=np.flatnonzero(np.diff(truth)!=0)+1
        assert len(changes)==1 and truth[0]==-1 and truth[-1]==1
        assert np.array_equal(frames[mask],np.arange(mask.sum()))
        tau=int(changes[0]);relative[mask]=frames[mask]-tau
        first=next((i for i in range(len(pp)-2) if np.all(pp[i:i+3]>0)),None)
        timing.append(dict(demo=d,expert_close_frame=tau,first_three_positive_start=first,
            first_three_positive_lag=None if first is None else int(first-tau)))
    error=(pred.astype(np.float64)-target.astype(np.float64))**2
    drift=(pred.astype(np.float64)-native.astype(np.float64))**2
    def part(mask):
        assert mask.any()
        return dict(frames=int(mask.sum()),gripper_mse=float(error[mask,6].mean()),
            direction_error_rate=float((np.sign(p[mask])!=y[mask]).mean()),
            direction_change_from_native_rate=float((np.sign(p[mask])!=np.sign(native[mask,6])).mean()),
            gripper_prediction_drift_mse=float(drift[mask,6].mean()))
    phases={'before':relative < -3,'transition':np.abs(relative)<=3,'after':relative > 3}
    result=dict(real_frames=len(y),mse=float(error.mean()),first_six_mse=float(error[:,:6].mean()),
        gripper_mse=float(error[:,6].mean()),squared_error_by_action=error.sum(0).tolist(),
        direction_error_rate=float((np.sign(p)!=y).mean()),
        prediction_drift_mse=float(drift.mean()),gripper_prediction_drift_mse=float(drift[:,6].mean()),
        direction_change_from_native_rate=float((np.sign(p)!=np.sign(native[:,6])).mean()),
        phases={k:part(mask) for k,mask in phases.items()},
        open_target=part(y==-1),close_target=part(y==1),timing=timing,
        transition_windows={str(w):part(np.abs(relative)<=w) for w in [1,3,5]})
    assert abs(sum(v['gripper_mse']*v['frames'] for v in result['phases'].values())/len(y)-result['gripper_mse'])<1e-12
    return result


def reference(root,model):
    import numpy as np
    path=Path(root)/'predictions'/f'{model["model_id"]}.npz'
    rec=common.verify_completed(Path(root),model)
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files},rec


def check_common(project,registry):
    provenance=common.read(HERE/'common_validation_provenance.json')
    root=Path((project/common.POINTER).read_text(encoding='utf-8').strip()).resolve()
    assert root.parent==project/'outputs'
    assert common.sha(root/'plan.json')==provenance['plan_sha256']
    assert common.sha(root/'registry.json')==provenance['registry_sha256']==common.sha(HERE/'model_registry.json')
    assert common.read(root/'runtime.json')==common.read(HERE/'common_validation_runtime.json')
    summary=common.read(root/'summary.json');assert summary['status']=='completed' and len(summary['models'])==21
    for model in selected(registry):reference(root,model)
    return root,common.read(root/'plan.json')


def prepare(project):
    pointer=project/POINTER
    if pointer.exists():
        root=Path(pointer.read_text(encoding='utf-8').strip());preflight(root,project)
        print(f'BRIGHTNESS_SENSITIVITY_ALREADY_PREPARED: {root}',flush=True);return
    registry=common.read(HERE/'model_registry.json');common.verify_registry(registry)
    old,old_plan=check_common(project,registry)
    cache,windows,content_hash=common.load_validation(registry)
    assert windows==old_plan['windows'] and content_hash==old_plan['validation_content_sha256']
    root=project/'outputs'/f'brightness_sensitivity_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    root.mkdir(parents=True,exist_ok=False)
    (root/'registry.json').write_bytes((HERE/'model_registry.json').read_bytes())
    plan=dict(status='frozen_before_brightness_inference',created_utc=common.now(),project=str(project),
        evaluator_sha256=common.sha(__file__),helper_sha256=common.sha(common.__file__),
        registry_sha256=common.sha(root/'registry.json'),source_sha256=registry['source_sha256'],
        original_common_root=str(old),original_common_plan_sha256=common.sha(old/'plan.json'),
        validation_content_sha256=content_hash,demos=registry['source_valid_demos'],windows=windows,
        real_frames=1026,sequence_length=10,stride=10,batch_size=8,models=[m['model_id'] for m in selected(registry)],
        factors=list(FACTORS),planned_model_factor_pairs=60,agreement_tolerance=TOLERANCE,
        precision_policy=common.PRECISION_POLICY,expected_runtime=common.read(HERE/'common_validation_runtime.json'),
        transform='uint8 clip(round(float32 RGB * float32 factor), 0, 255); factor 1.0 preserves bytes',
        rnn='Zero state for each disjoint ten-frame chunk; one factor held constant across whole sequence',
        metrics='Expert-action MSE, component/phase errors, command signs and prediction drift from same-model native input',
        limits=['Post-hoc development analysis, not a new held-out test',
                'Pixel brightness scaling only; not physical relighting or task success',
                'Stable output alone is not evidence of competence; assess expert errors and existing success rates too',
                'Do not interpret direction/timing differences as physical gripper movement or causal failure diagnosis'])
    common.write(root/'plan.json',plan);pointer.write_text(str(root)+'\n',encoding='utf-8')
    print(f'BRIGHTNESS_SENSITIVITY_PREPARED: 12 models x 5 brightness levels; no new inference/training run. {root}',flush=True)


def preflight(root,project):
    root=root.resolve();assert root.parent==project/'outputs' and root.name.startswith('brightness_sensitivity_')
    plan=common.read(root/'plan.json');registry=common.read(root/'registry.json')
    assert plan['status']=='frozen_before_brightness_inference'
    assert plan['evaluator_sha256']==common.sha(__file__) and plan['helper_sha256']==common.sha(common.__file__)
    assert plan['registry_sha256']==common.sha(root/'registry.json')==common.sha(HERE/'model_registry.json')
    assert plan['factors']==list(FACTORS) and plan['models']==[m['model_id'] for m in selected(registry)]
    assert plan['agreement_tolerance']==TOLERANCE and plan['precision_policy']==common.PRECISION_POLICY
    assert plan['expected_runtime']==common.read(HERE/'common_validation_runtime.json')
    common.verify_registry(registry)
    old,old_plan=check_common(project,registry)
    assert str(old)==plan['original_common_root'] and common.sha(old/'plan.json')==plan['original_common_plan_sha256']
    cache,windows,fingerprint=common.load_validation(registry)
    assert windows==plan['windows']==old_plan['windows'] and fingerprint==plan['validation_content_sha256']
    return plan,registry,cache


def runtime(torch,ObsUtils,plan):
    result=common.runtime_fingerprint(torch,ObsUtils)
    assert result==plan['expected_runtime'],'Runtime differs from original common evaluation'
    return result


def check_reference(pred,target,ids,frames,ref):
    import numpy as np
    assert np.array_equal(target,ref['targets']) and np.array_equal(ids,ref['demo_ids']) and np.array_equal(frames,ref['frame_indices'])
    error=float(np.max(np.abs(pred-ref['predictions'])))
    assert error<=TOLERANCE,f'Native predictions differ from frozen common reference: {error}'
    return error


def smoke(root,plan,registry,cache,torch,FileUtils,ObsUtils):
    import numpy as np
    gate=root/'smoke_completed.json';actual=runtime(torch,ObsUtils,plan)
    if gate.exists():require_smoke(root,plan,registry);print('BRIGHTNESS_SENSITIVITY_SMOKE_ALREADY_PASSED',flush=True);return
    demo=plan['demos'][0];y=cache[demo]['actions'][:,6];tau=int(np.flatnonzero(np.diff(y)!=0)[0]+1)
    windows=[next(w for w in plan['windows'] if w['demo']==demo and w['start']==0),
             next(w for w in plan['windows'] if w['demo']==demo and w['start']<=tau<w['start']+w['length'])]
    assert windows[0]!=windows[1]
    raw,target,lengths=common.window_arrays(cache,windows);rows=[]
    for model in selected(registry):
        policy,ckpt=common.load_policy(model,torch,FileUtils)
        ref,_=reference(plan['original_common_root'],model)
        expected=np.stack([ref['predictions'][(ref['demo_ids']==w['demo'])][w['start']:w['start']+10] for w in windows])
        for factor in [1.,.8]:
            altered=transform(raw,factor);pred=common.predict(policy,altered,torch,ObsUtils)
            assert pred.shape==target.shape and np.isfinite(pred).all()
            if factor!=1.:assert np.any(altered['agentview_image']!=raw['agentview_image'])
            error=common.agreement(policy,altered,pred,lengths,torch)
            native_error=float(np.max(np.abs(pred-expected))) if factor==1. else None
            if native_error is not None:assert native_error<=TOLERANCE
            rows.append(dict(model_id=model['model_id'],factor=factor,checkpoint_sha256=model['checkpoint_sha256'],
                finite_predictions=True,batch_vs_rollout_max_abs_error=error,native_reference_max_error=native_error))
            print(f'BRIGHTNESS_SENSITIVITY_SMOKE: {len(rows)}/24 {model["model_id"]} factor={factor}',flush=True)
        del policy,ckpt;gc.collect();torch.cuda.empty_cache()
    result=dict(status='completed',plan_sha256=common.sha(root/'plan.json'),runtime=actual,windows=windows,checks=rows)
    common.write(gate,result);require_smoke(root,plan,registry)
    print('BRIGHTNESS_SENSITIVITY_SMOKE_PASSED: native reference and actual dark input checked; main NOT run.',flush=True)


def require_smoke(root,plan,registry):
    gate=common.read(root/'smoke_completed.json')
    assert gate['status']=='completed' and gate['plan_sha256']==common.sha(root/'plan.json') and gate['runtime']==plan['expected_runtime']
    models={m['model_id']:m for m in selected(registry)}
    expected={(m,f) for m in models for f in [1.,.8]}
    assert len(gate['checks'])==24 and {(r['model_id'],r['factor']) for r in gate['checks']}==expected
    for r in gate['checks']:
        assert r['checkpoint_sha256']==models[r['model_id']]['checkpoint_sha256'] and r['finite_predictions']
        assert r['batch_vs_rollout_max_abs_error']<=TOLERANCE
        if r['factor']==1.:assert r['native_reference_max_error']<=TOLERANCE
    return gate


def record_id(model,factor):return model['model_id']+'__'+factor_id(factor)


def verify_record(root,model,factor,plan,native=None):
    import numpy as np
    rid=record_id(model,factor);record=common.read(root/'models'/f'{rid}.json')
    assert record['status']=='completed' and record['model_id']==model['model_id'] and record['factor']==factor
    assert record['checkpoint_sha256']==model['checkpoint_sha256'] and record['plan_sha256']==common.sha(root/'plan.json')
    data=root/'predictions'/f'{rid}.npz';assert common.sha(data)==record['predictions_sha256']
    with np.load(data,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    assert arrays['predictions'].shape==arrays['targets'].shape==(1026,7)
    if native is None:
        if factor==1.:native=arrays['predictions']
        else:
            _,a=verify_record(root,model,1.,plan);native=a['predictions']
    measured=metrics(arrays['predictions'],arrays['targets'],native,arrays['demo_ids'],arrays['frame_indices'])
    assert measured==record['metrics']
    ref,ref_record=reference(plan['original_common_root'],model)
    assert np.array_equal(arrays['targets'],ref['targets']) and np.array_equal(arrays['demo_ids'],ref['demo_ids']) and np.array_equal(arrays['frame_indices'],ref['frame_indices'])
    assert record['original_reference_predictions_sha256']==ref_record['predictions_sha256']
    if factor==1.:assert check_reference(arrays['predictions'],arrays['targets'],arrays['demo_ids'],arrays['frame_indices'],ref)==record['native_reference_max_error']
    assert record['batch_vs_rollout_max_abs_error']<=TOLERANCE
    return record,arrays


def evaluate_pair(root,model,factor,plan,cache,policy,torch,ObsUtils,native):
    import numpy as np
    rid=record_id(model,factor);path=root/'models'/f'{rid}.json'
    if path.exists():
        r,a=verify_record(root,model,factor,plan,native);print(f'BRIGHTNESS_SENSITIVITY_VERIFIED_SKIP: {rid}',flush=True);return a['predictions']
    started=common.now();predictions={d:np.full(cache[d]['actions'].shape,np.nan,dtype=np.float32) for d in plan['demos']}
    visited={d:np.zeros(len(cache[d]['actions']),dtype=np.int8) for d in plan['demos']};sse=np.zeros(7);n=0
    pixel_sum=0.;pixel_count=0;changed_pixels=0;pixels=0
    for offset in range(0,len(plan['windows']),8):
        windows=plan['windows'][offset:offset+8];raw,target,lengths=common.window_arrays(cache,windows)
        altered=transform(raw,factor);pred=common.predict(policy,altered,torch,ObsUtils)
        if offset==0:agreement=common.agreement(policy,altered,pred,lengths,torch)
        err,count=common.squared_error(pred,target,lengths);sse+=err;n+=count
        for b,w in enumerate(windows):
            valid=w['length'];place=slice(w['start'],w['start']+valid)
            assert not visited[w['demo']][place].any()
            predictions[w['demo']][place]=pred[b,:valid];visited[w['demo']][place]+=1
            actual=altered['agentview_image'][b,:valid];original=raw['agentview_image'][b,:valid]
            pixel_sum+=float(actual.sum(dtype=np.float64));pixel_count+=actual.size
            changed_pixels+=int(np.any(actual!=original,axis=-1).sum());pixels+=int(np.prod(actual.shape[:-1]))
    assert n==1026 and all(np.all(v==1) for v in visited.values())
    pred=np.concatenate([predictions[d] for d in plan['demos']]);target,ids,frames=frame_arrays(cache,plan['demos'])
    assert np.allclose(((pred.astype(np.float64)-target.astype(np.float64))**2).sum(0),sse,rtol=1e-12,atol=1e-10)
    ref,ref_record=reference(plan['original_common_root'],model)
    native_error=check_reference(pred,target,ids,frames,ref) if factor==1. else None
    if factor==1.:native=pred;assert changed_pixels==0
    else:assert changed_pixels>0
    measured=metrics(pred,target,native,ids,frames)
    directory=root/'predictions';directory.mkdir(exist_ok=True);path.parent.mkdir(exist_ok=True)
    data=directory/f'{rid}.npz'
    if data.exists():
        incomplete=root/'incomplete';incomplete.mkdir(exist_ok=True)
        os.replace(data,incomplete/f'{rid}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.npz')
    temp=data.with_suffix('.partial.npz')
    with temp.open('wb') as f:np.savez_compressed(f,predictions=pred,targets=target,demo_ids=ids,frame_indices=frames)
    os.replace(temp,data)
    record=dict(status='completed',model_id=model['model_id'],condition=model['condition'],seed=model['seed'],factor=factor,
        checkpoint_sha256=model['checkpoint_sha256'],plan_sha256=common.sha(root/'plan.json'),started_utc=started,finished_utc=common.now(),
        predictions_sha256=common.sha(data),original_reference_predictions_sha256=ref_record['predictions_sha256'],
        native_reference_max_error=native_error,batch_vs_rollout_max_abs_error=agreement,
        actual_rgb_mean=pixel_sum/pixel_count,actual_changed_pixel_fraction=changed_pixels/pixels,metrics=measured)
    common.write(path,record);verify_record(root,model,factor,plan,native)
    print(f'BRIGHTNESS_SENSITIVITY_PAIR_COMPLETED: {rid} mse={measured["mse"]:.8f} gripper={measured["gripper_mse"]:.8f}',flush=True)
    return pred


def collect(root,plan,registry):
    expected={record_id(m,f) for m in selected(registry) for f in FACTORS}
    assert {p.stem for p in (root/'models').glob('*.json')}==expected,'Missing or unexpected model/factor records'
    assert {p.stem for p in (root/'predictions').glob('*.npz')}==expected,'Missing or unexpected predictions'
    rows=[verify_record(root,m,f,plan)[0] for m in selected(registry) for f in FACTORS]
    common.write(root/'summary.json',dict(status='completed',plan_sha256=common.sha(root/'plan.json'),records=rows,
        scope='60 model/factor pairs; 61560 expert-observation frame predictions; no task success results'))
    target=Path(plan['project'])/'outputs/brightness_sensitivity_latest.zip';temp=target.with_suffix('.partial.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.name!='.common_validation.lock':z.write(p,(Path(root.name)/p.relative_to(root)).as_posix())
        for name in ['evaluate_sensitivity.py','shared_validation.py','common_validation_runtime.json','common_validation_provenance.json']:
            z.write(HERE/name,'scripts/'+name)
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    os.replace(temp,target);print(f'BRIGHTNESS_SENSITIVITY_RECORDS_READY: {target}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['prepare','check','smoke','main','status','collect'])
    p.add_argument('--project',type=Path,default=Path.cwd());a=p.parse_args();project=a.project.resolve()
    if a.phase=='prepare':prepare(project);return
    root=Path((project/POINTER).read_text(encoding='utf-8').strip()).resolve()
    if a.phase=='status':
        plan=common.read(root/'plan.json');print(f'BRIGHTNESS_SENSITIVITY_STATUS: {len(list((root/"models").glob("*.json")))}/60 saved records (not yet revalidated)');print(root);return
    with common.lock(root):
        plan,registry,cache=preflight(root,project)
        if a.phase=='check':print('BRIGHTNESS_SENSITIVITY_FILES_CHECK_PASSED; actual CUDA smoke NOT run.');return
        if a.phase=='collect':require_smoke(root,plan,registry);collect(root,plan,registry);return
        assert Path(sys.prefix).resolve()==project/'.venv'
        import torch
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.obs_utils as ObsUtils
        assert torch.cuda.is_available();common.configure_precision(torch);torch.manual_seed(20261125)
        runtime(torch,ObsUtils,plan)
        if a.phase=='smoke':smoke(root,plan,registry,cache,torch,FileUtils,ObsUtils);return
        require_smoke(root,plan,registry)
        completed=0
        try:
            for model in selected(registry):
                policy,ckpt=common.load_policy(model,torch,FileUtils);native=None
                try:
                    for factor in FACTORS:
                        prediction=evaluate_pair(root,model,factor,plan,cache,policy,torch,ObsUtils,native)
                        if factor==1.:native=prediction
                        completed+=1;print(f'BRIGHTNESS_SENSITIVITY_PROGRESS: {completed}/60',flush=True)
                finally:del policy,ckpt;gc.collect();torch.cuda.empty_cache()
            collect(root,plan,registry);print('BRIGHTNESS_SENSITIVITY_MAIN_COMPLETED: 60/60 pairs; no training or simulator.',flush=True)
        except BaseException as error:
            (root/'errors').mkdir(exist_ok=True)
            common.write(root/'errors'/f'{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.json',dict(error=f'{type(error).__name__}: {error}',completed_pairs=completed))
            raise


if __name__=='__main__':main()
