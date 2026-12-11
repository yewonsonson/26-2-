"""Matched unaugmented controls. Server execution is exclusively user initiated."""
import argparse
import contextlib
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
import zipfile

PARENT_HASH = '4c4e2a347f929c00bea08a0bd4a8e28b171aa045ee3996304aa43e7811fa6ab7'
PARENT_REL = 'data/brightness_order_20261110_153533_961'
POINTER = 'data/matched_noaug_latest.txt'
SEEDS = (1, 2, 3)


def now(): return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)


def core_config(cfg):
    result = copy.deepcopy(cfg)
    result['experiment'].pop('name')
    for key in ('data', 'output_dir', 'seed'): result['train'].pop(key)
    return result


def parent_info(parent, expected_hash=PARENT_HASH):
    parent = Path(parent).resolve()
    m = read(parent / 'manifest.json')
    if expected_hash is not None: assert sha(parent / 'manifest.json') == expected_hash, 'Unexpected RQ1 manifest'
    assert m['status'] == 'audit_passed' and m['replicas'] == 3
    assert sha(m['source']) == m['source_sha256'], 'Original RGB dataset changed'
    configs = {}
    for seed in SEEDS:
        path = parent / f'shuffled_seed{seed}.json'
        assert sha(path) == m['configs'][path.name]
        cfg = read(path)
        assert cfg['train']['data'] == [dict(path=m['outputs']['shuffled']['path'])]
        assert cfg['train']['seed'] == seed and cfg['train']['num_epochs'] == 50
        assert cfg['train']['batch_size'] == 8 and cfg['train']['seq_length'] == 10
        assert cfg['experiment']['epoch_every_n_steps'] == 100
        assert cfg['experiment']['validation_epoch_every_n_steps'] == 10
        assert cfg['experiment']['validate'] and not cfg['experiment']['rollout']['enabled']
        assert cfg['experiment']['ckpt_path'] is None
        assert cfg['algo']['rnn']['enabled'] and not cfg['algo']['rnn']['open_loop']
        assert not cfg['algo']['gmm']['enabled'] and not cfg['algo']['gaussian']['enabled']
        configs[seed] = cfg
    assert all(core_config(c) == core_config(configs[1]) for c in configs.values())
    return m, configs


def same_source_group(a, b):
    import h5py
    import numpy as np
    def visit(name, value):
        if isinstance(value, h5py.Dataset):
            assert name in b and value.shape == b[name].shape and value.dtype == b[name].dtype, name
            assert np.array_equal(value[...], b[name][...]), f'Unaugmented data differs: {name}'
    a.visititems(visit)
    assert all(k in b.attrs and np.array_equal(v, b.attrs[k]) for k, v in a.attrs.items())


def audit_dataset(root, m):
    import h5py
    import numpy as np
    parent = read(Path(m['parent_dir']) / 'manifest.json')
    train_frames = valid_frames = 0
    with h5py.File(m['source'], 'r') as source, h5py.File(m['dataset'], 'r') as dest:
        source_train = source['mask/train'].asstr()[:].tolist()
        source_valid = source['mask/valid'].asstr()[:].tolist()
        assert set(source_train).isdisjoint(source_valid)
        assert {x['source'] for x in parent['train_mapping']} == set(source_train)
        assert {x['source'] for x in parent['valid_mapping']} == set(source_valid)
        train = [x['derived'] for x in parent['train_mapping']]
        valid = [x['derived'] for x in parent['valid_mapping']]
        assert len(set(train)) == len(train) and len(set(valid)) == len(valid)
        assert set(train).isdisjoint(valid) and set(dest['data']) == set(train + valid)
        for split, names in [('train', train), ('valid', valid)]:
            assert dest[f'mask/{split}'].asstr()[:].tolist() == names
        assert dest['data'].attrs['env_args'] == source['data'].attrs['env_args']
        for item in parent['train_mapping']:
            a, b = source['data'][item['source']], dest['data'][item['derived']]
            same_source_group(a, b)
            assert b['obs/agentview_image'].shape == (item['length'], 84, 84, 3)
            assert b['brightness_factors'].dtype == np.float32
            assert np.array_equal(b['brightness_factors'][:], np.ones(item['length'], dtype=np.float32))
            assert b.attrs['augmentation_mode'] == 'none'
            assert b.attrs['augmentation_source_demo'] == item['source']
            assert int(b.attrs['augmentation_replica']) == item['replica']
            train_frames += item['length']
        for item in parent['valid_mapping']:
            a, b = source['data'][item['source']], dest['data'][item['derived']]
            same_source_group(a, b)
            assert 'brightness_factors' not in b
            valid_frames += len(a['actions'])
        assert int(dest['data'].attrs['total']) == train_frames + valid_frames
    return dict(source_train_demos=len(source_train), source_valid_demos=len(source_valid),
                train_replicas=len(train), valid_demos=len(valid), train_frames=train_frames, valid_frames=valid_frames,
                check='Every stored image, action, state and other original dataset unchanged; train factors exactly 1')


def prepare(project, parent=None, expected_hash=PARENT_HASH):
    import h5py
    import numpy as np
    project = Path(project).resolve()
    pointer = project / POINTER
    if pointer.exists():
        root = Path(pointer.read_text(encoding='utf-8').strip())
        preflight(root)
        print(f'MATCHED_NOAUG_ALREADY_PREPARED: {root}', flush=True)
        return root
    parent = Path(parent or project / PARENT_REL).resolve()
    pm, templates = parent_info(parent, expected_hash)
    root = project / 'data' / f'matched_noaug_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    root.mkdir(parents=True, exist_ok=False)
    data = root / 'noaug.hdf5'
    m = dict(status='building', created_utc=now(), project=str(project), parent_dir=str(parent),
             parent_manifest_sha256=sha(parent / 'manifest.json'), source=pm['source'], source_sha256=pm['source_sha256'],
             builder_sha256=sha(__file__), dataset=str(data), configs={}, parent_configs={},
             condition='none', replicas=3, seeds=list(SEEDS), final_epoch=50, updates_per_model=5000,
             notes=['Three exact source copies for matching the augmentation replica layout; not new expert demonstrations',
                    'No image brightness transform; every training coefficient is 1',
                    'Validation is unchanged original data; development only',
                    'Training and lighting compatibility probe do not produce final success rates'])
    write(root / 'manifest.json', m)
    with h5py.File(pm['source'], 'r') as source, h5py.File(data, 'x') as dest:
        for k, v in source.attrs.items(): dest.attrs[k] = v
        dest.create_group('data')
        for k, v in source['data'].attrs.items(): dest['data'].attrs[k] = v
        dest.create_group('mask')
        for index, item in enumerate(pm['train_mapping']):
            source.copy(source['data'][item['source']], dest['data'], name=item['derived'])
            group = dest['data'][item['derived']]
            group.create_dataset('brightness_factors', data=np.ones(item['length'], dtype=np.float32))
            group.attrs.update(augmentation_source_demo=item['source'], augmentation_replica=item['replica'], augmentation_mode='none')
            if (index + 1) % 90 == 0: print(f'NOAUG_COPY: {index + 1}/{len(pm["train_mapping"])}', flush=True)
        for item in pm['valid_mapping']:
            source.copy(source['data'][item['source']], dest['data'], name=item['derived'])
        for split, key in [('train', 'train_mapping'), ('valid', 'valid_mapping')]:
            dest['mask'].create_dataset(split, data=np.asarray([x['derived'] for x in pm[key]], dtype='S'))
        dest['data'].attrs['total'] = sum(x['length'] for x in pm['train_mapping']) + sum(len(source['data'][x['source']]['actions']) for x in pm['valid_mapping'])
    m['audit'] = audit_dataset(root, m)
    if expected_hash is not None:
        assert (m['audit']['source_train_demos'], m['audit']['source_valid_demos'], m['audit']['train_replicas'], m['audit']['train_frames'], m['audit']['valid_frames']) == (180, 20, 540, 25920, 1026)
    m['dataset_sha256'] = sha(data)
    for seed, template in templates.items():
        cfg = copy.deepcopy(template)
        cfg['experiment']['name'] = f'{root.name}_noaug_seed{seed}'
        cfg['train'].update(data=[dict(path=str(data))], output_dir=str(root / 'training'))
        assert core_config(cfg) == core_config(template)
        path = root / f'noaug_seed{seed}.json'
        write(path, cfg)
        m['configs'][path.name] = sha(path)
        m['parent_configs'][str(seed)] = dict(path=str(parent / f'shuffled_seed{seed}.json'), sha256=sha(parent / f'shuffled_seed{seed}.json'))
    smoke = read(root / 'noaug_seed1.json')
    smoke['experiment'].update(name=f'{root.name}_SMOKE', validate=False, epoch_every_n_steps=10)
    smoke['experiment']['save'].update(every_n_epochs=1, epochs=[1])
    smoke['train'].update(num_epochs=1, output_dir=str(root / 'smoke_training'), hdf5_validation_filter_key=None)
    write(root / 'noaug_smoke.json', smoke)
    m['configs']['noaug_smoke.json'] = sha(root / 'noaug_smoke.json')
    script = project / 'repos/robomimic/robomimic/scripts/train.py'
    prior = read(parent / 'main_seed1_completed.json')
    assert sha(script) == prior['train_script_sha256'], 'Official training script changed since RQ1'
    m.update(status='audit_passed', train_script=str(script), train_script_sha256=sha(script))
    write(root / 'manifest.json', m)
    assert sha(pm['source']) == pm['source_sha256']
    pointer.write_text(str(root) + '\n', encoding='utf-8')
    print(json.dumps(m['audit'], indent=2), flush=True)
    print(f'MATCHED_NOAUG_DATA_READY: {root}; training has NOT started.', flush=True)
    return root


def preflight(root):
    root = Path(root).resolve()
    m = read(root / 'manifest.json')
    assert m['status'] == 'audit_passed'
    assert sha(__file__) == m['builder_sha256'], 'Runner changed after preparation'
    assert sha(Path(m['parent_dir']) / 'manifest.json') == m['parent_manifest_sha256']
    assert sha(m['source']) == m['source_sha256'] and sha(m['dataset']) == m['dataset_sha256']
    assert sha(m['train_script']) == m['train_script_sha256']
    for name, digest in m['configs'].items(): assert sha(root / name) == digest, f'Config changed: {name}'
    for seed in SEEDS:
        p = m['parent_configs'][str(seed)]
        assert sha(p['path']) == p['sha256']
        cfg = read(root / f'noaug_seed{seed}.json')
        assert core_config(cfg) == core_config(read(p['path']))
        assert cfg['train']['seed'] == seed and cfg['train']['data'] == [dict(path=m['dataset'])]
    assert audit_dataset(root, m) == m['audit']
    return m


def parse_metrics(text, epochs):
    assert 'finished run successfully' in text.lower() and 'Traceback (most recent call last)' not in text
    rows = {'Train': {}, 'Validation': {}}
    for match in re.finditer(r'(?m)^(Train|Validation) Epoch (\d+)\s*\n', text):
        kind, epoch = match[1], int(match[2])
        assert epoch not in rows[kind], 'Duplicate epoch'
        row = json.JSONDecoder().raw_decode(text[match.end():].lstrip())[0]
        assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in row.values())
        assert 'Loss' in row and 'L2_Loss' in row and abs(row['Loss'] - row['L2_Loss']) < 1e-8
        rows[kind][epoch] = row
    assert set(rows['Train']) == set(range(1, epochs + 1))
    if epochs == 50: assert set(rows['Validation']) == set(range(1, 51))
    else: assert not rows['Validation']
    return dict(train_loss=rows['Train'][epochs]['L2_Loss'],
                validation_mse=rows['Validation'][epochs]['L2_Loss'] if epochs == 50 else None)


def config_check(saved, expected):
    if isinstance(saved, str): saved = json.loads(saved)
    normalized = copy.deepcopy(saved)
    params = normalized['algo']['optim_params']['policy']
    allowed = dict(num_epochs=expected['train']['num_epochs'], num_train_batches=expected['experiment']['epoch_every_n_steps'])
    for key, value in allowed.items():
        if key in params and key not in expected['algo']['optim_params']['policy']:
            assert type(params[key]) is int and params[key] == value, key
            del params[key]
    assert normalized == expected, 'Saved checkpoint configuration differs'


def check_finite_weights(value, torch):
    if isinstance(value, dict):
        return sum(check_finite_weights(v, torch) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(check_finite_weights(v, torch) for v in value)
    if torch.is_tensor(value):
        assert bool(torch.isfinite(value).all()), 'Nonfinite checkpoint weight'
        return 1
    return 0


def record_path(root, phase, seed): return root / ('smoke_completed.json' if phase == 'smoke' else f'main_noaug_seed{seed}_completed.json')


def verify_record(root, phase, seed):
    path = record_path(root, phase, seed)
    r = read(path)
    assert r['status'] == 'completed', f'Existing {r["status"]} record; inspect before rerun: {path}'
    assert r['phase'] == phase and r['training_seed'] == seed
    assert r['manifest_sha256'] == sha(root / 'manifest.json') and r['runner_sha256'] == sha(__file__)
    cfg = root / ('noaug_smoke.json' if phase == 'smoke' else f'noaug_seed{seed}.json')
    assert r['config_sha256'] == sha(cfg)
    assert sha(r['checkpoint']) == r['checkpoint_sha256'] and sha(r['log']) == r['log_sha256']
    assert parse_metrics(Path(r['log']).read_text(encoding='utf-8'), 1 if phase == 'smoke' else 50) == r['metrics']
    assert r['checkpoint_validation'] == 'passed' and r['finite_weight_tensors'] > 0
    return r


@contextlib.contextmanager
def lock(root):
    # The remote target is Linux; CPU tests also use Windows locking.
    with (root / '.matched_noaug.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0: stream.write(b'0'); stream.flush()
        stream.seek(0)
        if sys.platform == 'win32':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try: yield
        finally:
            stream.seek(0)
            if sys.platform == 'win32': msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def train_one(root, phase, seed, torch):
    destination = record_path(root, phase, seed)
    if destination.exists():
        r = verify_record(root, phase, seed)
        print(f'MATCHED_NOAUG_VERIFIED_SKIP: {phase} seed={seed}', flush=True)
        return r
    m = read(root / 'manifest.json')
    cfgpath = root / ('noaug_smoke.json' if phase == 'smoke' else f'noaug_seed{seed}.json')
    cfg = read(cfgpath)
    epochs = 1 if phase == 'smoke' else 50
    assert cfg['train']['num_epochs'] == epochs and cfg['train']['seed'] == seed
    assert cfg['experiment']['validate'] == (phase == 'main')
    assert cfg['train']['hdf5_validation_filter_key'] == ('valid' if phase == 'main' else None)
    target = Path(cfg['train']['output_dir']) / cfg['experiment']['name']
    assert not target.exists(), f'Existing training outputs; never silently retrain: {target}'
    (root / 'logs').mkdir(exist_ok=True)
    log = root / 'logs' / f'{phase}_noaug_seed{seed}.log'
    assert not log.exists(), f'Existing log: {log}'
    r = dict(status='running', phase=phase, training_seed=seed, started_utc=now(),
             manifest_sha256=sha(root / 'manifest.json'), runner_sha256=sha(__file__),
             train_script_sha256=m['train_script_sha256'], config=str(cfgpath), config_sha256=sha(cfgpath), log=str(log),
             python=sys.executable, torch=str(torch.__version__), cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(0), updates=10 if phase == 'smoke' else 5000)
    write(destination, r)
    print(f'MATCHED_NOAUG_START: {phase} seed={seed} updates={r["updates"]}', flush=True)
    try:
        with log.open('x', encoding='utf-8') as stream:
            proc = subprocess.Popen([sys.executable, '-u', m['train_script'], '--config', str(cfgpath)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            try:
                for line in proc.stdout: print(line, end='', flush=True); stream.write(line); stream.flush()
                code = proc.wait()
            except BaseException: proc.terminate(); proc.wait(); raise
        assert code == 0, f'Training process failed; inspect {log}'
        metrics = parse_metrics(log.read_text(encoding='utf-8'), epochs)
        checkpoints = list(target.rglob(f'model_epoch_{epochs}.pth'))
        assert len(checkpoints) == 1, checkpoints
        ckpt = checkpoints[0]
        saved = torch.load(ckpt, map_location='cpu', weights_only=False)
        assert isinstance(saved, dict) and 'model' in saved and 'config' in saved
        config_check(saved['config'], cfg)
        tensors = check_finite_weights(saved['model'], torch)
        assert tensors > 0
        r.update(status='completed', finished_utc=now(), checkpoint=str(ckpt), checkpoint_sha256=sha(ckpt),
                 log_sha256=sha(log), metrics=metrics, checkpoint_validation='passed', finite_weight_tensors=tensors)
        write(destination, r)
    except BaseException as error:
        r.update(status='failed', finished_utc=now(), error=f'{type(error).__name__}: {error}')
        write(destination, r)
        raise
    print(f'MATCHED_NOAUG_{phase.upper()}_COMPLETED seed={seed}', flush=True)
    return r


def collect(root):
    preflight(root)
    runs = [verify_record(root, 'main', seed) for seed in SEEDS]
    write(root / 'main_completed.json', dict(status='completed', manifest_sha256=sha(root / 'manifest.json'), runs=runs,
          not_checked=['common full-validation evaluation', 'held-out final rollouts', 'lighting robustness']))
    output = Path(read(root / 'manifest.json')['project']) / 'outputs/matched_noaug_training_latest.zip'
    output.parent.mkdir(exist_ok=True)
    partial = output.with_suffix('.partial.zip')
    with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted([*root.glob('*.json'), *(root / 'logs').glob('*.log')]):
            z.write(p, (Path(root.name) / p.relative_to(root)).as_posix())
        z.write(__file__, 'scripts/matched_noaug.py')
    with zipfile.ZipFile(partial) as z: assert z.testzip() is None
    os.replace(partial, output)
    print(f'MATCHED_NOAUG_RECORDS_READY: {output}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['prepare', 'check', 'smoke', 'main', 'status', 'collect'])
    p.add_argument('--project', type=Path, default=Path.cwd())
    args = p.parse_args()
    project = args.project.resolve()
    if args.phase == 'prepare': prepare(project); return
    root = Path((project / POINTER).read_text(encoding='utf-8').strip()).resolve()
    assert root.parent == project / 'data' and root.name.startswith('matched_noaug_')
    if args.phase == 'status':
        for phase, seed in [('smoke', 1), *[('main', s) for s in SEEDS]]:
            path = record_path(root, phase, seed)
            if not path.exists(): print(f'{phase} seed={seed}: not_started')
            else:
                r = read(path)
                print(f'{phase} seed={seed}: {r["status"]} {r.get("metrics", {})} {r.get("error", "")}')
        print(f'EXPERIMENT_DIR: {root}')
        return
    if args.phase == 'check':
        m = preflight(root)
        for phase, seed in [('smoke', 1), *[('main', s) for s in SEEDS]]:
            if record_path(root, phase, seed).exists(): verify_record(root, phase, seed)
        print(json.dumps(m['audit'], indent=2))
        print('MATCHED_NOAUG_FILES_CHECK_PASSED; actual CUDA training has NOT been tested by this command.')
        return
    if args.phase == 'collect': collect(root); return
    with lock(root):
        preflight(root)
        assert Path(sys.prefix).resolve() == project / '.venv', 'Activate project .venv'
        import torch
        assert torch.cuda.is_available(), 'CUDA unavailable'
        if args.phase == 'main': verify_record(root, 'smoke', 1)
        for seed in ((1,) if args.phase == 'smoke' else SEEDS): train_one(root, args.phase, seed, torch)
        if args.phase == 'main':
            collect(root)
            print('MATCHED_NOAUG_ALL_COMPLETED: 3/3 new controls; task success evaluation NOT run.', flush=True)


if __name__ == '__main__': main()
