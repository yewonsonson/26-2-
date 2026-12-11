"""Synthetic math/coverage/artifact checks. Real model API is checked on server smoke."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import zipfile

import evaluate_common_validation as evaluator


def rejects(fn):
    try:fn()
    except (AssertionError,FileNotFoundError):return
    raise AssertionError('Invalid input accepted')


def main():
    import numpy as np
    import h5py
    config=json.loads((Path(__file__).parent/'model_registry.json').read_text(encoding='utf-8'))['models'][0]['config_content']
    evaluator.validate_config(config)
    for mutate in (
        lambda c:c['algo']['rnn'].update(horizon=20),
        lambda c:c['algo']['rnn'].update(open_loop=True),
        lambda c:c['train'].update(hdf5_normalize_obs=True),
        lambda c:c['observation']['encoder']['rgb'].update(obs_randomizer_class='CropRandomizer'),
    ):
        bad=copy.deepcopy(config);mutate(bad);rejects(lambda:evaluator.validate_config(bad))
    saved=copy.deepcopy(config);saved['algo']['optim_params']['policy'].update(num_epochs=50,num_train_batches=100)
    evaluator.saved_config_check(saved,config)
    bad=copy.deepcopy(saved);bad['algo']['optim_params']['policy']['num_epochs']=True
    rejects(lambda:evaluator.saved_config_check(bad,config))
    lengths=[52]*6+[51]*14
    names=[f'demo_{i}' for i in range(20)]
    assert sum(lengths)==1026
    windows=evaluator.make_windows(names,lengths)
    for name,length in zip(names,lengths):
        covered=[i for w in windows if w['demo']==name for i in range(w['start'],w['start']+w['length'])]
        assert covered==list(range(length))
    predictions=np.ones((2,10,7),dtype=np.float32)
    targets=np.zeros_like(predictions)
    predictions[1,3:]=1000
    sse,count=evaluator.squared_error(predictions,targets,[10,3])
    assert count==13 and np.array_equal(sse,np.repeat(13.,7))
    rejects(lambda:evaluator.squared_error(predictions[:1],targets,[10,3]))
    predictions[0,0,0]=np.nan
    rejects(lambda:evaluator.squared_error(predictions,targets,[10,3]))
    with tempfile.TemporaryDirectory(prefix='common_validation_cpu_') as temp:
        root=Path(temp);project=root/'project';out=project/'outputs/common_validation_fixture'
        out.mkdir(parents=True)
        source=root/'source.hdf5'
        low=config['observation']['modalities']['obs']['low_dim']
        with h5py.File(source,'w') as f:
            data=f.create_group('data');mask=f.create_group('mask')
            mask.create_dataset('valid',data=np.array(names,dtype='S'))
            mask.create_dataset('train',data=np.array(['train_a'],dtype='S'))
            for name,length in zip(names,lengths):
                g=data.create_group(name)
                g.create_dataset('actions',data=np.zeros((length,7),dtype=np.float32))
                obs=g.create_group('obs')
                obs.create_dataset('agentview_image',data=np.zeros((length,84,84,3),dtype=np.uint8),compression='gzip')
                for k in low:obs.create_dataset(k,data=np.zeros((length,{'robot0_eef_pos':3,'robot0_eef_quat':4,'robot0_gripper_qpos':2}[k]),dtype=np.float32))
        registry=dict(source_dataset=str(source),source_sha256=evaluator.sha(source),source_valid_demos=names,source_train_demos=['train_a'],models=[])
        for condition in ('noaug','shuffled','brightening','darkening','mixed','sigma002','sigma010'):
            for seed in (1,2,3):
                key=f'{condition}_seed{seed}'
                cfg=copy.deepcopy(config);cfg['train']['seed']=seed
                cfgpath=root/f'{key}.json';evaluator.write(cfgpath,cfg)
                ckpt=root/key/'model_epoch_50.pth';ckpt.parent.mkdir();ckpt.write_text('FAKE_'+key)
                log=root/f'{key}.log';log.write_text('FAKE_LOG_'+key)
                registry['models'].append(dict(model_id=key,condition=condition,seed=seed,config_content=cfg,
                    config=str(cfgpath),config_sha256=evaluator.sha(cfgpath),checkpoint=str(ckpt),checkpoint_sha256=evaluator.sha(ckpt),
                    training_log=str(log),training_log_sha256=evaluator.sha(log)))
        evaluator.verify_registry(registry)
        cache,planned,fingerprint=evaluator.load_validation(registry)
        assert planned==windows
        raw,target,lens=evaluator.window_arrays(cache,[windows[5]])
        assert lens==[2] and target.shape==(1,10,7)
        evaluator.write(out/'registry.json',registry)
        evaluator.write(out/'plan.json',dict(project=str(project),registry_sha256=evaluator.sha(out/'registry.json'),
            demos=names,windows=windows,validation_content_sha256=fingerprint))
        rejects(lambda:evaluator.require_smoke(out,registry))
        gate=dict(status='completed',plan_sha256=evaluator.sha(out/'plan.json'),models=[dict(model_id=m['model_id'],checkpoint_sha256=m['checkpoint_sha256'],finite_predictions=True,batch_vs_rollout_max_abs_error=0.) for m in registry['models']])
        evaluator.write(out/'smoke_completed.json',gate)
        evaluator.require_smoke(out,registry)
        gate['models'][0]['checkpoint_sha256']='wrong';evaluator.write(out/'smoke_completed.json',gate)
        rejects(lambda:evaluator.require_smoke(out,registry))
        gate['models'][0]['checkpoint_sha256']=registry['models'][0]['checkpoint_sha256'];evaluator.write(out/'smoke_completed.json',gate)
        torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:None))
        load,predict,agreement=evaluator.load_policy,evaluator.predict,evaluator.agreement
        evaluator.load_policy=lambda *args:(None,None)
        evaluator.predict=lambda policy,raw,*args:np.full((len(next(iter(raw.values()))),10,7),.125,dtype=np.float32)
        evaluator.agreement=lambda *args:0.
        try:
            for m in registry['models']:
                result=evaluator.main_model(out,m,evaluator.read(out/'plan.json'),cache,torch,None,None)
                assert result['mse']==.015625 and result['real_frames']==1026
                assert len(result['per_demo'])==20
            evaluator.collect(out)
            with zipfile.ZipFile(project/'outputs/common_validation_latest.zip') as z:
                assert z.testzip() is None and len([n for n in z.namelist() if n.endswith('.npz')])==21
                assert not any(n.endswith(('.pth','.hdf5')) for n in z.namelist())
            r=evaluator.main_model(out,registry['models'][0],evaluator.read(out/'plan.json'),cache,torch,None,None)
            assert r['mse']==.015625
            path=out/'models'/f'{registry["models"][0]["model_id"]}.json'
            old=path.read_bytes();r['status']='failed';evaluator.write(path,r)
            rejects(lambda:evaluator.main_model(out,registry['models'][0],{},cache,torch,None,None));path.write_bytes(old)
            data=out/'predictions'/f'{registry["models"][0]["model_id"]}.npz'
            original=data.read_bytes();data.write_bytes(original+b'changed')
            rejects(lambda:evaluator.verify_completed(out,registry['models'][0]));data.write_bytes(original)
        finally:evaluator.load_policy,evaluator.predict,evaluator.agreement=load,predict,agreement
        registry['models'][1]['checkpoint_sha256']=registry['models'][0]['checkpoint_sha256']
        rejects(lambda:evaluator.verify_registry(registry))
    print('COMMON_VALIDATION_CPU_CHECK_PASSED')
    print('Synthetic only: frame coverage, padding exclusion, weighted MSE, strict configs, 21 IDs, smoke gates, finite outputs, no overwrite, saved-prediction verification and collection.')
    print('NOT tested: real CUDA, actual policy API, checkpoint inference, server paths or research performance. Run server smoke before main.')


if __name__=='__main__':main()
