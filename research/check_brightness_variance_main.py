"""Synthetic CPU subprocess/record tests. Fake checkpoints are JSON, NOT models."""
import json
import copy
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
import brightness_variance_pilot as pilot
import run_brightness_variance_training as main
from build_brightness_order_datasets import build as build_parent


def rejects(fn):
    try:fn()
    except AssertionError:return
    raise AssertionError('Invalid input accepted')


def log_text():
    return ''.join(f'{kind} Epoch {epoch}\n'+json.dumps(dict(Loss=.5/epoch,L2_Loss=.5/epoch))+'\n'
                   for epoch in range(1,51) for kind in ('Train','Validation'))+'finished run successfully!\n'


def fixture(root):
    source=root/'source.hdf5';rng=np.random.default_rng(4)
    with h5py.File(source,'w') as f:
        d=f.create_group('data');d.attrs['env_args']=json.dumps(dict(env_name='Lift'));total=0
        for i,length in enumerate((12,15,10)):
            g=d.create_group(f'demo_{i}');g.attrs['num_samples']=length;total+=length
            for key,value in dict(actions=rng.normal(size=(length,7)),states=rng.normal(size=(length,4)),
                                  rewards=np.zeros(length),dones=np.zeros(length)).items():g.create_dataset(key,data=value)
            obs=g.create_group('obs');obs.create_dataset('agentview_image',data=rng.integers(0,256,(length,84,84,3),dtype=np.uint8),compression='gzip')
            obs.create_dataset('robot0_eef_pos',data=rng.normal(size=(length,3)))
        d.attrs['total']=total;mask=f.create_group('mask')
        mask.create_dataset('train',data=np.array(['demo_0','demo_1'],dtype='S'));mask.create_dataset('valid',data=np.array(['demo_2'],dtype='S'))
    parent=root/'parent';pm=build_parent(source,Path(__file__).with_name('order_baseline_template.json'),parent)
    reference=root/'reference.json';ref=dict(training_experiment=str(parent),training_manifest_sha256=pilot.sha(parent/'manifest.json'),models={})
    for seed in (1,2,3):
        checkpoint=parent/f'fake{seed}'/'model_epoch_50.pth';checkpoint.parent.mkdir();checkpoint.write_bytes(b'FAKE')
        cfg=parent/f'shuffled_seed{seed}.json'
        ref['models'][f'shuffled_seed{seed}']=dict(path=str(checkpoint),sha256=pilot.sha(checkpoint),config_sha256=pilot.sha(cfg))
        pilot.write(parent/f'main_seed{seed}_completed.json',dict(status='completed',phase='main',training_seed=seed,
            manifest_sha256=ref['training_manifest_sha256'],runs=[dict(mode='shuffled',checkpoint=str(checkpoint),checkpoint_sha256=pilot.sha(checkpoint))]))
    pilot.write(reference,ref)
    experiment=root/'variance';m=pilot.prepare(parent,experiment,reference);(experiment/'logs').mkdir()
    runs=[]
    for condition in pilot.CONDITIONS:
        checkpoint=experiment/f'fake_smoke_{condition}.pth';checkpoint.write_bytes(b'FAKE SMOKE')
        log=experiment/'logs'/f'smoke_{condition}.log';log.write_text('Train Epoch 1\n{"Loss":0.5}\nfinished run successfully!',encoding='utf-8')
        record=dict(status='completed',condition=condition,updates=10,training_seed=1,manifest_sha256=pilot.sha(experiment/'manifest.json'),
                    runner_sha256=pilot.sha(pilot.__file__),config_sha256=pilot.sha(experiment/f'{condition}_smoke.json'),
                    checkpoint=str(checkpoint),checkpoint_sha256=pilot.sha(checkpoint),log=str(log),log_sha256=pilot.sha(log),
                    checkpoint_cpu_deserialization='passed',loss=.5)
        pilot.write(experiment/f'smoke_{condition}.json',record);runs.append(record)
    pilot.write(experiment/'smoke_completed.json',dict(status='completed',manifest_sha256=pilot.sha(experiment/'manifest.json'),runs=runs))
    return experiment


def run():
    assert len(main.PLAN)==6 and len(set(main.PLAN))==6
    assert set(main.PLAN)=={(c,s) for c in pilot.CONDITIONS for s in (1,2,3)}
    good=log_text();assert main.metrics(good)==dict(train_loss=.01,validation_mse=.01)
    rejects(lambda:main.metrics(good.replace('finished run successfully!','')))
    rejects(lambda:main.metrics(good.replace('Validation Epoch 50','Validation Epoch 49')))
    rejects(lambda:main.metrics(good.replace('"Loss": 0.5','"Loss": NaN',1)))
    rejects(lambda:main.metrics(good.replace('"L2_Loss": 0.01','"L2_Loss": 0.02')))
    expected=pilot.read(Path(__file__).with_name('order_baseline_template.json'))
    saved=copy.deepcopy(expected)
    saved['algo']['optim_params']['policy'].update(num_epochs=50,num_train_batches=100)
    assert len(main.checkpoint_config_check(saved,expected)['permitted_runtime_fields'])==2
    assert len(main.checkpoint_config_check(json.dumps(saved),expected)['permitted_runtime_fields'])==2
    assert main.checkpoint_config_check(expected,expected)['permitted_runtime_fields']=={}
    for key,value in [('num_epochs',49),('num_train_batches',99),('num_epochs',True),('unexpected_field',100)]:
        bad=copy.deepcopy(saved);bad['algo']['optim_params']['policy'][key]=value
        rejects(lambda:main.checkpoint_config_check(bad,expected))
    for key,value in [('seed',2),('batch_size',16)]:
        bad=copy.deepcopy(saved);bad['train'][key]=value
        rejects(lambda:main.checkpoint_config_check(bad,expected))
    bad=copy.deepcopy(saved);bad['algo']['optim_params']['policy']['learning_rate']['initial']=.001
    rejects(lambda:main.checkpoint_config_check(bad,expected))
    with tempfile.TemporaryDirectory(prefix='variance_main_cpu_') as tmp:
        root=Path(tmp);experiment=fixture(root)
        original_preflight=main.preflight
        # Only this temporary synthetic fixture bypasses the production manifest identity pin.
        main.preflight=lambda r:original_preflight(r,expected_manifest=None)
        try:
            rejects(lambda:original_preflight(experiment))
            _,states=main.preflight(experiment);assert all(s['state']=='ready_fresh' for s in states)
            with main.batch_lock(experiment):rejects(lambda:lock_again(experiment))
            fake_train=root/'fake_train.py'
            fake_train.write_text('''import json,sys,copy
from pathlib import Path
config=Path(sys.argv[sys.argv.index('--config')+1]);cfg=json.loads(config.read_text())
assert cfg['experiment']['ckpt_path'] is None and cfg['train']['num_epochs']==50
print('============= New Training Run with Config =============');print(json.dumps(cfg))
target=Path(cfg['train']['output_dir'])/cfg['experiment']['name']/'fake_timestamp'/'models'
target.mkdir(parents=True,exist_ok=False)
saved=copy.deepcopy(cfg)
saved['algo']['optim_params']['policy'].update(num_epochs=50,num_train_batches=100)
(target/'model_epoch_50.pth').write_text(json.dumps(dict(model={},config=saved)))
for epoch in range(1,51):
    for kind in ('Train','Validation'):
        print(f'{kind} Epoch {epoch}');print(json.dumps(dict(Loss=.5/epoch,L2_Loss=.5/epoch)))
print('finished run successfully!')
''',encoding='utf-8')
            fake_torch=SimpleNamespace(__version__='CPU_FIXTURE',version=SimpleNamespace(cuda=None),
                cuda=SimpleNamespace(get_device_name=lambda n:'FAKE_CPU'),load=lambda path,**kwargs:json.loads(Path(path).read_text()))
            first=main.train_one(experiment,'sigma002',1,fake_torch,fake_train)
            first_path=main.marker(experiment,'sigma002',1)
            original_checkpoint_hash=pilot.sha(first['checkpoint']);original_log_hash=pilot.sha(first['log'])
            failed=dict(first);failed.update(status='failed',runner_sha256=main.LEGACY_RUNNER_SHA256,
                error='AssertionError: Checkpoint saved configuration differs')
            for key in ('checkpoint','checkpoint_sha256','log_sha256','final_metrics','checkpoint_cpu_deserialization','checkpoint_config_validation'):
                failed.pop(key)
            pilot.write(first_path,failed)
            old_record_bytes=first_path.read_bytes()
            recovered=main.recover_first(experiment,fake_torch,expected_manifest=None,train_script=fake_train)
            assert recovered['status']=='completed' and recovered['training_runner_sha256']==main.LEGACY_RUNNER_SHA256
            assert pilot.sha(first['checkpoint'])==original_checkpoint_hash and pilot.sha(first['log'])==original_log_hash
            backup=Path(recovered['recovery']['backup'])
            assert (backup/'original_first_model_record.json').read_bytes()==old_record_bytes
            assert (backup/'original_runner.py').is_file()
            assert main.recover_first(experiment,fake_torch,expected_manifest=None,train_script=fake_train)==recovered
            for c,s in main.PLAN:
                record=main.train_one(experiment,c,s,fake_torch,fake_train)
                assert record['status']=='completed' and record['final_metrics']['validation_mse']==.01
            for c,s in main.PLAN:
                assert main.train_one(experiment,c,s,fake_torch,root/'DOES_NOT_EXIST')==main.verify_run(experiment,c,s)
            _,states=main.preflight(experiment);assert all(s['state']=='completed_verified_skip' for s in states)
            import os
            previous=Path.cwd()
            try:
                os.chdir(root);main.collect(experiment)
                with zipfile.ZipFile(root/'outputs/brightness_variance_main_latest.zip') as z:
                    assert z.testzip() is None and not any(n.endswith(('.hdf5','.pth')) for n in z.namelist())
                    summary=json.loads(z.read(experiment.name+'/main_completed.json'))
                    assert summary['status']=='completed' and len(summary['runs'])==6
                    assert any('/recovery_checks/' in n for n in z.namelist())
            finally:os.chdir(previous)
            path=main.marker(experiment,'sigma002',1);old=path.read_bytes();record=json.loads(old)
            record['status']='failed';pilot.write(path,record)
            rejects(lambda:main.preflight(experiment));path.write_bytes(old)
            log=Path(record['log']);oldlog=log.read_bytes();log.write_bytes(oldlog+b'tampered')
            rejects(lambda:main.verify_run(experiment,'sigma002',1));log.write_bytes(oldlog)
            gate=experiment/'smoke_completed.json';old=gate.read_bytes();gate.unlink()
            rejects(lambda:missing_gate(experiment));gate.write_bytes(old)
        finally:main.preflight=original_preflight
    print('VARIANCE_MAIN_CPU_CHECK_PASSED')
    print('Synthetic only: strict two-field runtime normalization; real hyperparameter/extra-field rejection; preserved first-checkpoint recovery and idempotence; six-run plan; 50 epochs; finite MSE; completed skip; lock; failed/tampered rejection; result ZIP with recovery history.')
    print('NOT checked: actual CUDA, server files, torch model execution, real 5000-update training or policy success.')


def lock_again(root):
    with main.batch_lock(root):pass


def missing_gate(root):
    try:main.preflight(root)
    except FileNotFoundError:raise AssertionError('Missing gate rejected')


if __name__=='__main__':run()
