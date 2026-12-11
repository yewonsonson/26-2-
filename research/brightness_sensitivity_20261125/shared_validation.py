"""Frozen, common development validation for 21 existing policies. No training or simulator."""
import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
import zipfile

HERE = Path(__file__).resolve().parent
SEQUENCE = 10
BATCH = 8
AGREEMENT_TOLERANCE = 1e-4
POINTER = 'outputs/common_validation_latest.txt'
PRECISION_POLICY = dict(matmul_precision='highest',matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False)


def now(): return datetime.now(timezone.utc).isoformat()


def precision_state(torch):
    return dict(matmul_precision=torch.get_float32_matmul_precision(),
                matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
                cudnn_benchmark=bool(torch.backends.cudnn.benchmark))


def configure_precision(torch):
    # The observed smoke mismatch disappears for the diagnostic policy when
    # cuDNN TF32 is disabled. Keep the original agreement threshold unchanged.
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    assert precision_state(torch)==PRECISION_POLICY


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def config_core(cfg):
    result = copy.deepcopy(cfg)
    result['experiment'].pop('name')
    for key in ('data', 'output_dir', 'seed'): result['train'].pop(key)
    return result


def validate_config(cfg):
    assert cfg['algo_name'] == 'bc'
    assert cfg['train']['num_epochs'] == 50 and cfg['train']['seq_length'] == SEQUENCE
    assert cfg['train']['frame_stack'] == 1 and not cfg['train']['hdf5_normalize_obs']
    assert cfg['train']['action_keys'] == ['actions']
    assert cfg['train']['action_config']['actions']['normalization'] is None
    rnn = cfg['algo']['rnn']
    assert rnn['enabled'] and rnn['horizon'] == SEQUENCE and not rnn['open_loop']
    assert not rnn['kwargs']['bidirectional']
    assert not cfg['algo']['gmm']['enabled'] and not cfg['algo']['gaussian']['enabled'] and not cfg['algo']['vae']['enabled']
    assert cfg['observation']['modalities']['obs']['rgb'] == ['agentview_image']
    assert set(cfg['observation']['modalities']['obs']['low_dim']) == {'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos'}
    for modality in ('low_dim', 'rgb'):
        assert cfg['observation']['encoder'][modality]['obs_randomizer_class'] is None


def saved_config_check(saved, expected):
    if isinstance(saved, str): saved = json.loads(saved)
    normalized = copy.deepcopy(saved)
    params = normalized['algo']['optim_params']['policy']
    for key, value in dict(num_epochs=50, num_train_batches=100).items():
        if key in params and key not in expected['algo']['optim_params']['policy']:
            assert type(params[key]) is int and params[key] == value
            del params[key]
    assert normalized == expected, 'Saved checkpoint config differs from the registered training config'


def verify_registry(registry, verify_weights=True):
    models = registry['models']
    assert len(models) == len({m['model_id'] for m in models}) == len({m['checkpoint_sha256'] for m in models}) == 21
    assert {(m['condition'], m['seed']) for m in models} == {(c,s) for c in ('noaug','shuffled','brightening','darkening','mixed','sigma002','sigma010') for s in (1,2,3)}
    base = models[0]['config_content']
    for m in models:
        cfg = m['config_content']
        validate_config(cfg)
        assert cfg['train']['seed'] == m['seed'] and config_core(cfg) == config_core(base)
        assert Path(m['checkpoint']).name == 'model_epoch_50.pth'
        assert sha(m['config']) == m['config_sha256'] and read(m['config']) == cfg
        assert sha(m['training_log']) == m['training_log_sha256']
        if verify_weights: assert sha(m['checkpoint']) == m['checkpoint_sha256'], f'Checkpoint changed: {m["model_id"]}'
    assert sha(registry['source_dataset']) == registry['source_sha256']


def make_windows(demos, lengths, sequence=SEQUENCE):
    assert len(demos) == len(lengths) and len(set(demos)) == len(demos)
    windows = []
    for demo, length in zip(demos, lengths):
        assert length > 0
        for start in range(0, length, sequence):
            windows.append(dict(demo=demo, start=start, length=min(sequence, length-start)))
    return windows


def load_validation(registry):
    import h5py
    import numpy as np
    names = registry['source_valid_demos']
    assert len(names) == 20 and len(set(names)) == 20
    keys = registry['models'][0]['config_content']['observation']['modalities']['obs']
    obs_keys = list(keys['low_dim']) + list(keys['rgb'])
    result = {}; fingerprint = hashlib.sha256()
    with h5py.File(registry['source_dataset'], 'r') as f:
        assert set(f['mask/valid'].asstr()[:]) == set(names)
        assert set(f['mask/train'].asstr()[:]) == set(registry['source_train_demos'])
        assert set(names).isdisjoint(registry['source_train_demos'])
        for name in names:
            g = f['data'][name]
            actions = g['actions'][:].astype(np.float32)
            assert actions.ndim == 2 and actions.shape[1] == 7 and np.isfinite(actions).all()
            obs = {k:g['obs'][k][:] for k in obs_keys}
            assert obs['agentview_image'].shape == (len(actions),84,84,3) and obs['agentview_image'].dtype == np.uint8
            for k in obs_keys:
                assert len(obs[k]) == len(actions) and np.isfinite(obs[k]).all()
                if k != 'agentview_image':obs[k] = obs[k].astype(np.float32)
            result[name] = dict(obs=obs, actions=actions)
            for k, value in [('actions', actions), *sorted(obs.items())]:
                a = np.ascontiguousarray(value)
                fingerprint.update(f'{name}/{k}/{a.dtype}/{a.shape}'.encode())
                fingerprint.update(a.tobytes())
    lengths = [len(result[n]['actions']) for n in names]
    assert sum(lengths) == 1026
    return result, make_windows(names,lengths), fingerprint.hexdigest()


def window_arrays(cache, windows):
    import numpy as np
    keys = list(cache[windows[0]['demo']]['obs'])
    observations = {k:[] for k in keys}; targets=[]; lengths=[]
    for w in windows:
        item=cache[w['demo']]
        assert 0 < w['length'] <= SEQUENCE and w['start']+w['length'] <= len(item['actions'])
        indices=np.minimum(np.arange(w['start'],w['start']+SEQUENCE),len(item['actions'])-1)
        for k in keys:observations[k].append(item['obs'][k][indices])
        targets.append(item['actions'][indices]);lengths.append(w['length'])
    return {k:np.stack(v) for k,v in observations.items()},np.stack(targets),lengths


def squared_error(prediction, target, lengths):
    import numpy as np
    assert prediction.shape == target.shape == (len(lengths), SEQUENCE, 7)
    assert np.isfinite(prediction).all() and np.isfinite(target).all()
    mask=np.arange(SEQUENCE)[None,:] < np.asarray(lengths)[:,None]
    error=(prediction.astype(np.float64)-target.astype(np.float64))**2
    return error[mask].sum(axis=0),int(mask.sum())


def prepare(project):
    project=Path(project).resolve()
    pointer=project/POINTER
    if pointer.exists():
        root=Path(pointer.read_text(encoding='utf-8').strip());preflight(root)
        print(f'COMMON_VALIDATION_ALREADY_FROZEN: {root}',flush=True);return root
    registry=read(HERE/'model_registry.json');verify_registry(registry)
    _,windows,valid_hash=load_validation(registry)
    root=project/'outputs'/f'common_validation_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    root.mkdir(parents=True,exist_ok=False)
    (root/'registry.json').write_bytes((HERE/'model_registry.json').read_bytes())
    plan=dict(status='frozen_before_common_evaluation',created_utc=now(),project=str(project),
        evaluator_sha256=sha(__file__),registry_sha256=sha(root/'registry.json'),source_sha256=registry['source_sha256'],
        input_condition='native original validation RGB only',development_validation=True,
        validation_content_sha256=valid_hash,demos=registry['source_valid_demos'],real_frames=1026,
        sequence_length=SEQUENCE,stride=SEQUENCE,batch_size=BATCH,
        rnn_state='zero at each disjoint length-10 chunk; never crosses demonstrations',
        padding='repeat final observation/action to length 10; padded positions excluded from all metrics',
        aggregation='sum squared action errors over 1026 real frames and 7 components, divided by 7182',
        agreement_tolerance=AGREEMENT_TOLERANCE,precision_policy=PRECISION_POLICY,windows=windows,
        limits=['Different protocol from logged 10-batch validation MSE','Expert observation histories, not closed-loop success',
                'These original 20 demonstrations are development validation, not a new held-out final test',
                'No relighting of expert frames; no sigma/policy training; no simulator initialization'])
    write(root/'plan.json',plan)
    pointer.write_text(str(root)+'\n',encoding='utf-8')
    print(f'COMMON_VALIDATION_PLAN_FROZEN: 21 models; 20 demos; 1026 real frames; {len(windows)} chunks.',flush=True)
    return root


def preflight(root):
    root=Path(root).resolve();plan=read(root/'plan.json');registry=read(root/'registry.json')
    assert plan['status']=='frozen_before_common_evaluation' and plan['evaluator_sha256']==sha(__file__)
    assert plan['registry_sha256']==sha(root/'registry.json')==sha(HERE/'model_registry.json')
    assert plan['sequence_length']==plan['stride']==10 and plan['batch_size']==8
    assert plan['real_frames']==1026 and plan['agreement_tolerance']==AGREEMENT_TOLERANCE
    assert plan['precision_policy']==PRECISION_POLICY, 'Precision policy must be frozen before evaluation'
    verify_registry(registry)
    cache,windows,fingerprint=load_validation(registry)
    assert fingerprint==plan['validation_content_sha256'] and windows==plan['windows']
    return plan,registry,cache


def load_policy(model,torch,FileUtils):
    assert precision_state(torch)==PRECISION_POLICY
    policy,ckpt=FileUtils.policy_from_checkpoint(ckpt_path=model['checkpoint'],device=torch.device('cuda:0'),verbose=False)
    saved_config_check(ckpt['config'],model['config_content'])
    algo=policy.policy;algo.set_eval()
    assert not algo.nets.training
    assert policy.obs_normalization_stats is None
    stats=policy.action_normalization_stats
    if stats is not None:
        import numpy as np
        assert set(stats)=={'actions'}
        assert np.all(np.asarray(stats['actions']['offset'])==0) and np.all(np.asarray(stats['actions']['scale'])==1), 'Unexpected action scaling'
    return policy,ckpt


def predict(policy,raw,torch,ObsUtils):
    tensors={k:torch.as_tensor(v,device=policy.policy.device).float() for k,v in raw.items()}
    tensors=ObsUtils.process_obs_dict(tensors)
    with torch.inference_mode():
        actions=policy.policy.nets['policy'](obs_dict=tensors,goal_dict=None,rnn_init_state=None)
    return actions.detach().cpu().numpy()


def agreement(policy,raw,prediction,lengths,torch):
    import numpy as np
    max_error=0.
    with torch.inference_mode():
        for b in range(min(2,len(lengths))):
            policy.start_episode()
            actual=np.stack([policy(ob={k:v[b,t] for k,v in raw.items()}) for t in range(lengths[b])])
            expected=prediction[b,:lengths[b]]
            assert actual.shape==expected.shape and np.isfinite(actual).all()
            error=float(np.max(np.abs(actual-expected)))
            assert error<=AGREEMENT_TOLERANCE, f'Batch/rollout preprocessing or RNN mismatch: {error}'
            max_error=max(max_error,error)
    return max_error


def release(policy,ckpt,torch):
    del policy,ckpt
    gc.collect();torch.cuda.empty_cache()


def runtime_fingerprint(torch,ObsUtils):
    import robomimic.algo.bc as bc
    import robomimic.models.policy_nets as nets
    return dict(python=sys.executable,torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),bc_sha256=sha(bc.__file__),policy_nets_sha256=sha(nets.__file__),
        obs_utils_sha256=sha(ObsUtils.__file__),evaluator_sha256=sha(__file__),precision_policy=precision_state(torch))


def require_smoke(root,registry):
    gate=read(root/'smoke_completed.json')
    assert gate['status']=='completed' and gate['plan_sha256']==sha(root/'plan.json')
    assert [r['model_id'] for r in gate['models']]==[m['model_id'] for m in registry['models']]
    for r,m in zip(gate['models'],registry['models']):
        assert r['checkpoint_sha256']==m['checkpoint_sha256']
        assert r['finite_predictions'] and r['batch_vs_rollout_max_abs_error']<=AGREEMENT_TOLERANCE
    return gate


def verify_completed(root,model):
    record=read(root/'models'/f'{model["model_id"]}.json')
    assert record['status']=='completed' and record['model_id']==model['model_id']
    assert record['plan_sha256']==sha(root/'plan.json') and record['checkpoint_sha256']==model['checkpoint_sha256']
    data=root/'predictions'/f'{model["model_id"]}.npz'
    assert sha(data)==record['predictions_sha256']
    import numpy as np
    with np.load(data,allow_pickle=False) as z:
        pred,target=z['predictions'],z['targets']
        assert pred.shape==target.shape==(1026,7) and np.isfinite(pred).all() and np.isfinite(target).all()
        sse=((pred.astype(np.float64)-target.astype(np.float64))**2).sum(axis=0)
        assert np.allclose(sse,record['squared_error_by_action'],rtol=1e-12,atol=1e-10)
        assert len(z['demo_ids'])==len(z['frame_indices'])==1026
        assert len(set(zip(z['demo_ids'].tolist(),z['frame_indices'].tolist())))==1026
    assert record['real_frames']==1026 and abs(record['mse']-float(sse.sum()/7182))<1e-12
    return record


def smoke(root,plan,registry,cache,torch,FileUtils,ObsUtils):
    gate=root/'smoke_completed.json'
    if gate.exists():
        result=require_smoke(root,registry)
        assert result['runtime']==runtime_fingerprint(torch,ObsUtils)
        print('COMMON_VALIDATION_SMOKE_ALREADY_PASSED',flush=True);return
    selected=[next(w for w in plan['windows'] if w['demo']==name) for name in plan['demos'][:2]]
    raw,target,lengths=window_arrays(cache,selected)
    result=dict(status='running',started_utc=now(),plan_sha256=sha(root/'plan.json'),models=[],runtime=runtime_fingerprint(torch,ObsUtils),
                purpose='Two common chunks per model; API/RNN/preprocessing compatibility only, no primary MSE produced')
    for model in registry['models']:
        policy,ckpt=load_policy(model,torch,FileUtils)
        pred=predict(policy,raw,torch,ObsUtils)
        assert pred.shape==target.shape and bool(__import__('numpy').isfinite(pred).all())
        error=agreement(policy,raw,pred,lengths,torch)
        result['models'].append(dict(model_id=model['model_id'],checkpoint_sha256=model['checkpoint_sha256'],
                                    batch_vs_rollout_max_abs_error=error,finite_predictions=True))
        write(root/'smoke_progress.json',result)
        del policy,ckpt
        gc.collect();torch.cuda.empty_cache()
        print(f'COMMON_VALIDATION_SMOKE: {len(result["models"])}/21 {model["model_id"]}',flush=True)
    result.update(status='completed',finished_utc=now());write(gate,result)
    print('COMMON_VALIDATION_SMOKE_PASSED: all 21 checkpoints; main evaluation NOT run.',flush=True)


def main_model(root,model,plan,cache,torch,FileUtils,ObsUtils):
    import numpy as np
    path=root/'models'/f'{model["model_id"]}.json'
    if path.exists():
        r=verify_completed(root,model)
        print(f'COMMON_VALIDATION_VERIFIED_SKIP: {model["model_id"]}',flush=True);return r
    path.parent.mkdir(exist_ok=True);(root/'predictions').mkdir(exist_ok=True)
    result=dict(status='running',model_id=model['model_id'],condition=model['condition'],seed=model['seed'],
                checkpoint_sha256=model['checkpoint_sha256'],plan_sha256=sha(root/'plan.json'),started_utc=now())
    write(path,result)
    try:
        policy,ckpt=load_policy(model,torch,FileUtils)
        predictions={n:np.full(cache[n]['actions'].shape,np.nan,dtype=np.float32) for n in plan['demos']}
        visited={n:np.zeros(len(cache[n]['actions']),dtype=np.int8) for n in plan['demos']}
        sse=np.zeros(7,dtype=np.float64);frames=0;alignment=None
        for offset in range(0,len(plan['windows']),BATCH):
            batch=plan['windows'][offset:offset+BATCH]
            raw,target,lengths=window_arrays(cache,batch)
            pred=predict(policy,raw,torch,ObsUtils)
            if offset==0:alignment=agreement(policy,raw,pred,lengths,torch)
            error,count=squared_error(pred,target,lengths);sse+=error;frames+=count
            for b,w in enumerate(batch):
                where=slice(w['start'],w['start']+w['length'])
                assert not visited[w['demo']][where].any(), 'Duplicate frame prediction'
                predictions[w['demo']][where]=pred[b,:w['length']]
                visited[w['demo']][where]+=1
        assert frames==1026 and all(np.all(v==1) for v in visited.values())
        assert all(np.isfinite(v).all() for v in predictions.values())
        pred=np.concatenate([predictions[n] for n in plan['demos']])
        target=np.concatenate([cache[n]['actions'] for n in plan['demos']])
        exact=((pred.astype(np.float64)-target.astype(np.float64))**2).sum(axis=0)
        assert np.allclose(sse,exact,rtol=1e-12,atol=1e-10)
        data=root/'predictions'/f'{model["model_id"]}.npz'
        assert not data.exists()
        np.savez_compressed(data,predictions=pred,targets=target,
            demo_ids=np.concatenate([np.repeat(n,len(cache[n]['actions'])) for n in plan['demos']]),
            frame_indices=np.concatenate([np.arange(len(cache[n]['actions'])) for n in plan['demos']]))
        per_demo=[dict(demo=n,real_frames=len(cache[n]['actions']),
            mse=float(np.mean((predictions[n].astype(np.float64)-cache[n]['actions'].astype(np.float64))**2))) for n in plan['demos']]
        result.update(status='completed',finished_utc=now(),real_frames=frames,action_components=7,
            squared_error_by_action=exact.tolist(),mse=float(exact.sum()/7182),per_demo=per_demo,
            batch_vs_rollout_max_abs_error=alignment,predictions_sha256=sha(data))
        assert sha(model['checkpoint'])==model['checkpoint_sha256']
        write(path,result)
        del policy,ckpt
        gc.collect();torch.cuda.empty_cache()
        verify_completed(root,model)
    except BaseException as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}',finished_utc=now())
        write(path,result);raise
    print(f'COMMON_VALIDATION_MODEL_COMPLETED: {model["model_id"]} mse={result["mse"]:.8f}',flush=True)
    return result


def collect(root):
    registry=read(root/'registry.json')
    assert sha(root/'registry.json')==read(root/'plan.json')['registry_sha256']
    records=[verify_completed(root,m) for m in registry['models']]
    write(root/'summary.json',dict(status='completed',plan_sha256=sha(root/'plan.json'),models=records,
        scope='Common original development validation only; no task success rates'))
    target=Path(read(root/'plan.json')['project'])/'outputs/common_validation_latest.zip'
    partial=target.with_suffix('.partial.zip')
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.name!='.common_validation.lock':z.write(p,(Path(root.name)/p.relative_to(root)).as_posix())
        z.write(__file__,'scripts/evaluate_common_validation.py')
    with zipfile.ZipFile(partial) as z:assert z.testzip() is None
    os.replace(partial,target)
    print(f'COMMON_VALIDATION_RECORDS_READY: {target}',flush=True)


@contextlib.contextmanager
def lock(root):
    with (root/'.common_validation.lock').open('a+b') as f:
        f.seek(0,2)
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        if sys.platform=='win32':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if sys.platform=='win32':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','check','smoke','main','status','collect'])
    p.add_argument('--project',type=Path,default=Path.cwd());a=p.parse_args();project=a.project.resolve()
    if a.phase=='prepare':prepare(project);return
    root=Path((project/POINTER).read_text(encoding='utf-8').strip()).resolve()
    assert root.parent==project/'outputs' and root.name.startswith('common_validation_')
    if a.phase=='status':
        for m in read(root/'registry.json')['models']:
            path=root/'models'/f'{m["model_id"]}.json'
            if not path.exists():print(f'{m["model_id"]}: not_started')
            else:
                r=read(path);print(f'{m["model_id"]}: {r["status"]} mse={r.get("mse")} {r.get("error", "")}')
        return
    if a.phase=='collect':collect(root);return
    with lock(root):
        plan,registry,cache=preflight(root)
        if a.phase=='check':
            print('COMMON_VALIDATION_FILES_CHECK_PASSED: all 21 frozen model/config/log hashes; 20 disjoint valid demos; 1026 frames. CUDA NOT run.')
            return
        if a.phase=='main':
            gate=require_smoke(root,registry)
        assert Path(sys.prefix).resolve()==project/'.venv', 'Activate project .venv'
        import torch
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.obs_utils as ObsUtils
        assert torch.cuda.is_available()
        configure_precision(torch)
        torch.manual_seed(20261120)
        if a.phase=='smoke':smoke(root,plan,registry,cache,torch,FileUtils,ObsUtils);return
        runtime=runtime_fingerprint(torch,ObsUtils)
        assert runtime==gate['runtime'], 'Runtime changed since smoke'
        if not (root/'runtime.json').exists():
            write(root/'runtime.json',runtime)
        else:assert read(root/'runtime.json')==runtime
        for i,m in enumerate(registry['models']):
            print(f'COMMON_VALIDATION_PROGRESS: {i+1}/21',flush=True)
            main_model(root,m,plan,cache,torch,FileUtils,ObsUtils)
        collect(root)
        print('COMMON_VALIDATION_ALL_COMPLETED: 21/21 models; task success evaluation NOT run.',flush=True)


if __name__=='__main__':main()
