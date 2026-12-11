"""Sequential RQ2 main training: six fresh BC-RNN runs, never policy evaluation."""
import argparse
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


def now(): return datetime.now(timezone.utc).isoformat()
def label(condition, seed): return f'{condition}_seed{seed}'
def marker(root, condition, seed): return root/f'main_{label(condition,seed)}_completed.json'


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


def preflight(root, expected_manifest=EXPECTED_MANIFEST):
    m=pilot.preflight(root)
    if expected_manifest is not None: assert pilot.sha(root/'manifest.json')==expected_manifest, 'Different experiment manifest'
    gate=pilot.read(root/'smoke_completed.json')
    assert gate['status']=='completed' and gate['manifest_sha256']==pilot.sha(root/'manifest.json')
    for condition in pilot.CONDITIONS:
        smoke=pilot.verify_completed(root,condition)
        assert smoke['updates']==10 and smoke['checkpoint_cpu_deserialization']=='passed'
        assert [r for r in gate['runs'] if r['condition']==condition]==[smoke]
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
        saved_config=saved['config']
        if isinstance(saved_config,str):saved_config=json.loads(saved_config)
        assert saved_config==cfg, 'Checkpoint saved configuration differs'
        del saved
        record.update(status='completed',checkpoint=str(checkpoints[0]),checkpoint_sha256=pilot.sha(checkpoints[0]),
                      log_sha256=pilot.sha(log),final_metrics=final,checkpoint_cpu_deserialization='passed',finished_utc=now())
        pilot.write(destination,record)
    except BaseException as error:
        record.update(status='failed',error=f'{type(error).__name__}: {error}',finished_utc=now())
        pilot.write(destination,record);raise
    print(f'VARIANCE_MAIN_RUN_COMPLETED: {label(condition,seed)} final_validation_mse={final["validation_mse"]}',flush=True)
    return record


def collect(root):
    _,states=preflight(root)
    assert all(s['state']=='completed_verified_skip' for s in states), 'All six models must be complete'
    records=[verify_run(root,c,s) for c,s in PLAN]
    pilot.write(root/'main_completed.json',dict(status='completed',manifest_sha256=pilot.sha(root/'manifest.json'),
                plan=[dict(condition=c,seed=s) for c,s in PLAN],runs=records,not_checked=['policy rollouts','task success rates']))
    paths=[*root.glob('*.json'),*(root/'logs').glob('*.log')]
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
    p.add_argument('phase',choices=['check','main','status','collect'])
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
    else:run_all(root)


if __name__=='__main__':main()
