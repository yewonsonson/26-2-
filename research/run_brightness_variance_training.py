"""Sequential RQ2 main training: six fresh BC-RNN runs, never policy evaluation."""
import argparse
import copy
import contextlib
import json
import math
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import brightness_variance_pilot as pilot

PLAN = [('sigma002',1),('sigma010',1),('sigma010',2),('sigma002',2),('sigma002',3),('sigma010',3)]
EXPECTED_MANIFEST = 'd419c7655fb11ff6f56181e4617d1d74a4049299c385d6af218428ae6b86990b'
LEGACY_RUNNER_SHA256 = '005b2255f975c7abc13cd57ca1f7f124507c3a53c0df78390a26cd8648adcd9b'


def now(): return datetime.now(timezone.utc).isoformat()
def label(condition, seed): return f'{condition}_seed{seed}'
def marker(root, condition, seed): return root/f'main_{label(condition,seed)}_completed.json'


def checkpoint_config_check(saved, expected):
    if isinstance(saved,str):saved=json.loads(saved)
    assert isinstance(saved,dict), 'Saved configuration must be a dictionary'
    normalized=copy.deepcopy(saved)
    params=normalized['algo']['optim_params']['policy']
    expected_params=expected['algo']['optim_params']['policy']
    allowed=dict(num_epochs=expected['train']['num_epochs'],
                 num_train_batches=expected['experiment']['epoch_every_n_steps'])
    additions={}
    for key,value in allowed.items():
        if key in params and key not in expected_params:
            assert type(params[key]) is int and params[key]==value, f'Runtime optimizer field differs: {key}'
            additions[f'algo.optim_params.policy.{key}']=params.pop(key)
    assert normalized==expected, 'Checkpoint configuration differs beyond the two verified runtime fields'
    return dict(status='passed',permitted_runtime_fields=additions)


def metrics(text):
    assert 'finished run successfully' in text.lower(), 'Missing successful training marker'
    assert 'Traceback (most recent call last)' not in text, 'Training traceback found'
    records={'Train':{},'Validation':{}}
    for match in re.finditer(r'(?m)^(Train|Validation) Epoch (\d+)\s*\n',text):
        kind, epoch=match[1],int(match[2])
        assert epoch not in records[kind], 'Duplicate epoch record'
        row=json.JSONDecoder().raw_decode(text[match.end():].lstrip())[0]
        assert 'Loss' in row and 'L2_Loss' in row
        assert all(isinstance(v,(int,float)) and math.isfinite(v) for v in row.values()), f'Nonfinite metric: {kind} {epoch}'
        assert abs(row['Loss']-row['L2_Loss'])<1e-8, 'Expected MSE-only loss'
        records[kind][epoch]=row
    assert all(set(v)==set(range(1,51)) for v in records.values()), 'Require all 50 train and 50 validation epochs'
    return dict(train_loss=records['Train'][50]['Loss'],validation_mse=records['Validation'][50]['L2_Loss'])


def verify_run(root, condition, seed):
    record=pilot.read(marker(root,condition,seed))
    assert record['status']=='completed', f'{label(condition,seed)} is not completed; inspect existing log before retrying'
    assert record['phase']=='main' and record['condition']==condition and record['training_seed']==seed
    assert record['manifest_sha256']==pilot.sha(root/'manifest.json')
    assert record['runner_sha256']==pilot.sha(__file__) and record['pilot_sha256']==pilot.sha(pilot.__file__)
    config=root/f'{label(condition,seed)}.json'
    assert Path(record['config']).resolve()==config and pilot.sha(config)==record['config_sha256']
    assert Path(record['checkpoint']).name=='model_epoch_50.pth'
    assert pilot.sha(record['checkpoint'])==record['checkpoint_sha256']
    assert pilot.sha(record['log'])==record['log_sha256']
    assert metrics(Path(record['log']).read_text(encoding='utf-8'))==record['final_metrics']
    return record


def preflight_inputs(root, expected_manifest=EXPECTED_MANIFEST):
    m=pilot.preflight(root)
    if expected_manifest is not None: assert pilot.sha(root/'manifest.json')==expected_manifest, 'Different experiment manifest'
    gate=pilot.read(root/'smoke_completed.json')
    assert gate['status']=='completed' and gate['manifest_sha256']==pilot.sha(root/'manifest.json')
    for condition in pilot.CONDITIONS:
        smoke=pilot.verify_completed(root,condition)
        assert smoke['updates']==10 and smoke['checkpoint_cpu_deserialization']=='passed'
        assert [r for r in gate['runs'] if r['condition']==condition]==[smoke]
    return m


def preflight(root, expected_manifest=EXPECTED_MANIFEST):
    m=preflight_inputs(root,expected_manifest)
    states=[]
    for condition,seed in PLAN:
        cfg=pilot.read(root/f'{label(condition,seed)}.json')
        assert cfg['train']['num_epochs']==50 and cfg['experiment']['epoch_every_n_steps']==100
        assert cfg['train']['seed']==seed and cfg['train']['batch_size']==8 and cfg['train']['seq_length']==10
        assert cfg['train']['cuda'] and cfg['experiment']['validate']
        assert cfg['train']['hdf5_validation_filter_key']=='valid'
        assert cfg['experiment']['ckpt_path'] is None and not cfg['experiment']['rollout']['enabled']
        target=Path(cfg['train']['output_dir'])/cfg['experiment']['name']
        if marker(root,condition,seed).exists():
            verify_run(root,condition,seed);state='completed_verified_skip'
        else:
            assert not target.exists(), f'Existing model output with no completed record: {target}'
            assert not (root/'logs'/f'main_{label(condition,seed)}.log').exists(), 'Existing training log; no automatic overwrite'
            state='ready_fresh'
        states.append(dict(condition=condition,seed=seed,state=state,updates=5000))
    return m,states


@contextlib.contextmanager
def batch_lock(root):
    path=root/'.variance_main.lock'
    with path.open('a+b') as stream:
        stream.seek(0,2)
        if stream.tell()==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        if sys.platform=='win32':
            import msvcrt
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:raise AssertionError('Another variance batch is active')
        else:
            import fcntl
            try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise AssertionError('Another variance batch is active')
        try:yield
        finally:
            stream.seek(0)
            if sys.platform=='win32':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def train_one(root, condition, seed, torch, train_script):
    if marker(root,condition,seed).exists():
        record=verify_run(root,condition,seed)
        print(f'VARIANCE_MAIN_SKIP_VERIFIED: {label(condition,seed)}',flush=True);return record
    config=root/f'{label(condition,seed)}.json';cfg=pilot.read(config)
    target=Path(cfg['train']['output_dir'])/cfg['experiment']['name']
    assert not target.exists(), f'No overwrite: {target}'
    (root/'logs').mkdir(exist_ok=True)
    log=root/'logs'/f'main_{label(condition,seed)}.log';assert not log.exists()
    record=dict(status='running',phase='main',condition=condition,training_seed=seed,updates=5000,started_utc=now(),
                manifest_sha256=pilot.sha(root/'manifest.json'),config=str(config),config_sha256=pilot.sha(config),
                runner_sha256=pilot.sha(__file__),pilot_sha256=pilot.sha(pilot.__file__),
                train_script_sha256=pilot.sha(train_script),log=str(log),python=sys.executable,
                torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))
    destination=marker(root,condition,seed);pilot.write(destination,record)
    print(f'VARIANCE_MAIN_START: {label(condition,seed)} / 50 epochs x 100 updates',flush=True)
    try:
        with log.open('x',encoding='utf-8') as stream:
            proc=subprocess.Popen([sys.executable,'-u',str(train_script),'--config',str(config)],stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            try:
                for line in proc.stdout:print(line,end='',flush=True);stream.write(line);stream.flush()
                code=proc.wait()
            except BaseException:proc.terminate();proc.wait();raise
        assert code==0, f'Train process exit code {code}; inspect {log}'
        final=metrics(log.read_text(encoding='utf-8'))
        checkpoints=list(target.rglob('model_epoch_50.pth'));assert len(checkpoints)==1
        saved=torch.load(checkpoints[0],map_location='cpu',weights_only=False)
        assert isinstance(saved,dict) and 'model' in saved and 'config' in saved
        config_validation=checkpoint_config_check(saved['config'],cfg)
        del saved
        record.update(status='completed',checkpoint=str(checkpoints[0]),checkpoint_sha256=pilot.sha(checkpoints[0]),
                      log_sha256=pilot.sha(log),final_metrics=final,checkpoint_cpu_deserialization='passed',
                      checkpoint_config_validation=config_validation,finished_utc=now())
        pilot.write(destination,record)
    except BaseException as error:
        record.update(status='failed',error=f'{type(error).__name__}: {error}',finished_utc=now())
        pilot.write(destination,record);raise
    print(f'VARIANCE_MAIN_RUN_COMPLETED: {label(condition,seed)} final_validation_mse={final["validation_mse"]}',flush=True)
    return record


def recover_first(root, torch_module=None, expected_manifest=EXPECTED_MANIFEST, train_script=None):
    """Revalidate a finished first model after the exact known old assertion only."""
    with batch_lock(root):
        m=preflight_inputs(root,expected_manifest)
        destination=marker(root,'sigma002',1);old=pilot.read(destination)
        if old['status']=='completed':
            record=verify_run(root,'sigma002',1)
            assert record.get('recovery'), 'Not the recovered run'
            print('VARIANCE_FIRST_MODEL_ALREADY_RECOVERED',flush=True);return record
        assert old['status']=='failed' and old['error']=='AssertionError: Checkpoint saved configuration differs'
        assert old['runner_sha256']==LEGACY_RUNNER_SHA256 and old['pilot_sha256']==pilot.sha(pilot.__file__)
        assert old['phase']=='main' and old['condition']=='sigma002' and old['training_seed']==1 and old['updates']==5000
        assert old['manifest_sha256']==pilot.sha(root/'manifest.json')
        cfgpath=root/'sigma002_seed1.json';cfg=pilot.read(cfgpath)
        assert Path(old['config']).resolve()==cfgpath
        assert pilot.sha(cfgpath)==old['config_sha256']==m['configs']['sigma002_seed1.json']
        train_script=Path(train_script or 'repos/robomimic/robomimic/scripts/train.py').resolve()
        assert pilot.sha(train_script)==old['train_script_sha256'], 'Official training script changed'
        legacy=Path(__file__).with_name('legacy_variance_main_before_config_fix.py')
        assert pilot.sha(legacy)==LEGACY_RUNNER_SHA256
        for c,s in PLAN[1:]:
            assert not marker(root,c,s).exists(), 'Recovery is only for the first stopped batch'
            other=pilot.read(root/f'{label(c,s)}.json')
            assert not (Path(other['train']['output_dir'])/other['experiment']['name']).exists()
            assert not (root/'logs'/f'main_{label(c,s)}.log').exists()
        log=Path(old['log']).resolve();assert log==root/'logs/main_sigma002_seed1.log'
        text=log.read_text(encoding='utf-8');final=metrics(text)
        header=text.index('============= New Training Run with Config =============')
        printed=json.JSONDecoder().raw_decode(text[text.index('{',header):])[0]
        assert printed==cfg, 'Runtime input configuration differs'
        target=Path(cfg['train']['output_dir'])/cfg['experiment']['name']
        checkpoints=list(target.rglob('model_epoch_50.pth'));assert len(checkpoints)==1
        checkpoint=checkpoints[0];before=pilot.sha(checkpoint);log_sha=pilot.sha(log)
        if torch_module is None:
            import torch as torch_module
        saved=torch_module.load(checkpoint,map_location='cpu',weights_only=False)
        assert isinstance(saved,dict) and 'model' in saved and 'config' in saved
        validation=checkpoint_config_check(saved['config'],cfg);del saved
        assert validation['permitted_runtime_fields']=={
            'algo.optim_params.policy.num_epochs':50,'algo.optim_params.policy.num_train_batches':100}
        backup=root/'recovery_checks'/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        backup.mkdir(parents=True,exist_ok=False)
        (backup/'original_first_model_record.json').write_bytes(destination.read_bytes())
        (backup/'original_runner.py').write_bytes(legacy.read_bytes())
        batch=root/'main_batch_status.json'
        if batch.exists():(backup/'original_batch_status.json').write_bytes(batch.read_bytes())
        recovery=dict(reason='Original checkpoint/log revalidated after overly strict config comparison',
                      original_runner_sha256=old['runner_sha256'],original_error=old['error'],
                      original_failure_utc=old.get('finished_utc'),revalidated_utc=now(),backup=str(backup))
        recovered=dict(old)
        recovered.pop('error')
        recovered.update(status='completed',runner_sha256=pilot.sha(__file__),training_runner_sha256=old['runner_sha256'],
                         checkpoint=str(checkpoint),checkpoint_sha256=before,log_sha256=log_sha,final_metrics=final,
                         checkpoint_cpu_deserialization='passed',checkpoint_config_validation=validation,recovery=recovery)
        assert pilot.sha(checkpoint)==before and pilot.sha(log)==log_sha
        pilot.write(destination,recovered)
        verify_run(root,'sigma002',1)
        pilot.write(batch,dict(status='recovered_ready_to_continue',completed=['sigma002_seed1'],current=None,
                             manifest_sha256=pilot.sha(root/'manifest.json'),recovery=recovery))
        print(json.dumps(dict(status='VARIANCE_FIRST_MODEL_RECOVERED',retrained=False,final_metrics=final,
                              checkpoint=str(checkpoint),backup=str(backup)),indent=2),flush=True)
        return recovered


def collect(root):
    _,states=preflight(root)
    assert all(s['state']=='completed_verified_skip' for s in states), 'All six models must be complete'
    records=[verify_run(root,c,s) for c,s in PLAN]
    pilot.write(root/'main_completed.json',dict(status='completed',manifest_sha256=pilot.sha(root/'manifest.json'),
                plan=[dict(condition=c,seed=s) for c,s in PLAN],runs=records,not_checked=['policy rollouts','task success rates']))
    paths=[*root.glob('*.json'),*(root/'logs').glob('*.log')]
    if (root/'recovery_checks').exists():paths.extend(p for p in (root/'recovery_checks').rglob('*') if p.is_file())
    output=Path('outputs/brightness_variance_main_latest.zip').resolve();output.parent.mkdir(exist_ok=True)
    partial=output.with_suffix('.partial.zip')
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(paths)):
            z.write(path,(Path(root.name)/path.resolve().relative_to(root)).as_posix())
        z.write(__file__,'scripts/run_brightness_variance_training.py')
        z.write(pilot.__file__,'scripts/brightness_variance_pilot.py')
    with zipfile.ZipFile(partial) as z:assert z.testzip() is None
    partial.replace(output)
    print(f'VARIANCE_MAIN_RECORDS_READY: {output}',flush=True)


def run_all(root):
    with batch_lock(root):
        _,states=preflight(root)
        assert Path(sys.prefix).resolve()==(Path.cwd()/'.venv').resolve(), 'Activate project .venv'
        import torch
        assert torch.cuda.is_available(), 'CUDA not available'
        train_script=Path('repos/robomimic/robomimic/scripts/train.py').resolve();assert train_script.is_file()
        gate=pilot.read(root/'smoke_completed.json')
        assert all(r['train_script_sha256']==pilot.sha(train_script) for r in gate['runs']), 'Official train.py changed since smoke'
        print(json.dumps(dict(status='VARIANCE_MAIN_BATCH_STARTED',gpu=torch.cuda.get_device_name(0),runs=states),indent=2),flush=True)
        status=dict(status='running',started_utc=now(),manifest_sha256=pilot.sha(root/'manifest.json'),completed=[])
        pilot.write(root/'main_batch_status.json',status)
        try:
            for condition,seed in PLAN:
                status['current']=label(condition,seed);pilot.write(root/'main_batch_status.json',status)
                train_one(root,condition,seed,torch,train_script)
                status['completed'].append(label(condition,seed));pilot.write(root/'main_batch_status.json',status)
            status.update(status='completed',finished_utc=now(),current=None);pilot.write(root/'main_batch_status.json',status)
            collect(root)
        except BaseException as error:
            status.update(status='failed',error=f'{type(error).__name__}: {error}',finished_utc=now())
            pilot.write(root/'main_batch_status.json',status);raise
        print('VARIANCE_MAIN_ALL_COMPLETED: 6/6 models; 0.05 controls reused; success-rate evaluation NOT run.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['check','main','status','collect','recover-first'])
    p.add_argument('--experiment-dir',type=Path,required=True)
    a=p.parse_args();root=a.experiment_dir.resolve()
    if a.phase=='check':
        _,states=preflight(root);print(json.dumps(states,indent=2));print('VARIANCE_MAIN_PREFLIGHT_PASSED; training NOT started.')
    elif a.phase=='status':
        for c,s in PLAN:
            path=marker(root,c,s);r=pilot.read(path) if path.exists() else {}
            print(f'{label(c,s)}: {r.get("status","not_started")} {r.get("final_metrics",{})}')
        path=root/'main_batch_status.json'
        if path.exists():print(json.dumps(pilot.read(path),indent=2))
    elif a.phase=='collect':collect(root)
    elif a.phase=='recover-first':recover_first(root)
    else:run_all(root)


if __name__=='__main__':main()
