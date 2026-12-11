"""RQ2 preparation and two 10-update CUDA smokes; never starts main training.

Map the frozen sigma=.05 shuffled factors through their truncated-normal CDF
to sigma=.02/.10 using the SAME quantiles at the SAME original frame positions.
The middle dataset and its three final models are read-only controls.
"""
import argparse
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

CONDITIONS = {'sigma002': .02, 'sigma010': .10}
MU, LOWER, UPPER, BASE_SIGMA = .9, .8, 1., .05


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def transform(images, factors):
    import numpy as np
    return np.clip(np.rint(images.astype(np.float32) * factors[:, None, None, None]), 0, 255).astype(np.uint8)


def quantiles(factors, sigma):
    import numpy as np
    normal = NormalDist(MU, sigma)
    lo, hi = normal.cdf(LOWER), normal.cdf(UPPER)
    return np.array([(normal.cdf(float(x)) - lo) / (hi - lo) for x in factors], dtype=np.float64)


def remap(factors, sigma):
    import numpy as np
    u = quantiles(factors, BASE_SIGMA)
    assert np.isfinite(u).all() and ((u >= 0) & (u <= 1)).all()
    normal = NormalDist(MU, sigma)
    lo, hi = normal.cdf(LOWER), normal.cdf(UPPER)
    result = np.array([normal.inv_cdf(lo + float(v) * (hi - lo)) for v in u], dtype=np.float32)
    assert np.isfinite(result).all() and ((result >= LOWER) & (result <= UPPER)).all()
    assert np.max(np.abs(quantiles(result, sigma) - u)) < 3e-6
    # Float32 can create ties, but cannot reverse the ordering of any two frames.
    assert (np.diff(result[np.argsort(factors, kind='stable')]) >= 0).all()
    return result


def compare_datasets(source, target, skip=()):
    import h5py
    import numpy as np
    def visit(name, value):
        if isinstance(value, h5py.Dataset) and name not in skip:
            assert name in target and np.array_equal(value[...], target[name][...]), name
    source.visititems(visit)


def verify_parent(parent_dir, reference):
    parent_dir, reference = Path(parent_dir).resolve(), Path(reference).resolve()
    old, parent = read(reference), read(parent_dir / 'manifest.json')
    digest = sha(parent_dir / 'manifest.json')
    assert str(parent_dir) == old['training_experiment']
    assert digest == old['training_manifest_sha256'] and parent['status'] == 'audit_passed'
    d = parent['distribution']
    assert (d['pre_truncation_mu'], d['pre_truncation_sigma'], d['lower'], d['upper']) == (MU, BASE_SIGMA, LOWER, UPPER)
    assert parent['replicas'] == 3
    assert sha(parent['source']) == parent['source_sha256'], 'Original RGB source changed'
    base = parent['outputs']['shuffled']
    assert sha(base['path']) == base['sha256'], 'Middle dataset changed'
    controls = {}
    for seed in (1, 2, 3):
        name = f'shuffled_seed{seed}.json'; cfgpath = parent_dir / name
        model = old['models'][f'shuffled_seed{seed}']
        assert sha(cfgpath) == parent['configs'][name] == model['config_sha256']
        assert Path(model['path']).name == 'model_epoch_50.pth'
        assert sha(model['path']) == model['sha256'], 'Middle checkpoint changed'
        record = read(parent_dir / f'main_seed{seed}_completed.json')
        assert record['status'] == 'completed' and record['manifest_sha256'] == digest
        assert record['training_seed'] == seed and record['phase'] == 'main'
        run = [r for r in record['runs'] if r['mode'] == 'shuffled']
        assert len(run) == 1 and run[0]['checkpoint_sha256'] == model['sha256']
        assert Path(run[0]['checkpoint']).resolve() == Path(model['path']).resolve()
        cfg = read(cfgpath)
        assert cfg['train']['seed'] == seed and cfg['train']['num_epochs'] == 50
        assert cfg['experiment']['epoch_every_n_steps'] == 100
        assert cfg['experiment']['validate'] and cfg['train']['hdf5_validation_filter_key'] == 'valid'
        assert not cfg['experiment']['rollout']['enabled'] and cfg['experiment']['ckpt_path'] is None
        assert cfg['algo']['rnn']['enabled'] and cfg['train']['hdf5_filter_key'] == 'train'
        assert cfg['train']['data'] == [{'path': base['path']}]
        controls[str(seed)] = dict(checkpoint=model['path'], checkpoint_sha256=model['sha256'],
                                  config=str(cfgpath), config_sha256=sha(cfgpath))
    return parent, controls


def audit(root, m):
    import h5py
    import numpy as np
    parent, controls = verify_parent(m['parent_experiment'], m['reference'])
    assert sha(m['reference']) == m['reference_sha256'] and controls == m['middle_models']
    assert sha(Path(m['parent_experiment']) / 'manifest.json') == m['parent_manifest_sha256']
    stats = {}
    with h5py.File(parent['source'], 'r') as source, h5py.File(parent['outputs']['shuffled']['path'], 'r') as mid:
        source_train = set(source['mask/train'].asstr()[:]); source_valid = set(source['mask/valid'].asstr()[:])
        assert source_train.isdisjoint(source_valid)
        assert {r['source'] for r in parent['train_mapping']} == source_train
        assert {r['source'] for r in parent['valid_mapping']} == source_valid
        for condition, sigma in [('sigma005', BASE_SIGMA), *CONDITIONS.items()]:
            entry = m['datasets'][condition]
            assert sha(entry['path']) == entry['sha256'], f'Dataset changed: {condition}'
            arrays = []; absolute_step = 0.; steps = 0
            with h5py.File(entry['path'], 'r') as f:
                for split in ('train', 'valid'):
                    assert np.array_equal(f[f'mask/{split}'][:], mid[f'mask/{split}'][:])
                train, valid = f['mask/train'].asstr()[:].tolist(), f['mask/valid'].asstr()[:].tolist()
                assert set(train).isdisjoint(valid) and set(f['data']) == set(train) | set(valid)
                assert len(train) == len(parent['train_mapping']) and len(valid) == len(parent['valid_mapping'])
                assert f['data'].attrs['env_args'] == source['data'].attrs['env_args']
                assert f['data'].attrs['total'] == sum(len(f[f'data/{n}/actions']) for n in train + valid)
                for item in parent['train_mapping']:
                    a, b, c = source['data'][item['source']], mid['data'][item['derived']], f['data'][item['derived']]
                    factors, middle = c['brightness_factors'][:], b['brightness_factors'][:]
                    assert factors.shape == (item['length'],) and factors.dtype == np.float32
                    assert c.attrs['augmentation_source_demo'] == item['source']
                    assert int(c.attrs['augmentation_replica']) == item['replica']
                    compare_datasets(a, b, skip=('obs/agentview_image',))
                    compare_datasets(a, c, skip=('obs/agentview_image',))
                    expected = middle if condition == 'sigma005' else remap(middle, sigma)
                    assert np.array_equal(factors, expected)
                    assert np.array_equal(c['obs/agentview_image'][:], transform(a['obs/agentview_image'][:], factors)), 'Stored pixels mismatch'
                    arrays.append(factors); absolute_step += float(np.abs(np.diff(factors)).astype(np.float64).sum()); steps += len(factors) - 1
                for item in parent['valid_mapping']:
                    a, b = source['data'][item['source']], f['data'][item['derived']]
                    assert 'brightness_factors' not in b
                    compare_datasets(a, b)
                values = np.concatenate(arrays).astype(np.float64)
                assert np.isfinite(values).all() and ((values >= LOWER) & (values <= UPPER)).all()
                stats[condition] = dict(pre_truncation_sigma=sigma, mean=float(values.mean()), std=float(values.std()),
                                        variance=float(values.var()), min=float(values.min()), max=float(values.max()),
                                        count=len(values), mean_abs_step=absolute_step / steps)
    assert stats['sigma002']['std'] < stats['sigma005']['std'] < stats['sigma010']['std']
    return stats


def prepare(parent_dir, output_dir, reference):
    import h5py
    root = Path(output_dir).resolve()
    assert not root.exists(), 'Choose a NEW directory; existing artifacts are never replaced'
    parent_dir, reference = Path(parent_dir).resolve(), Path(reference).resolve()
    parent, controls = verify_parent(parent_dir, reference)
    root.mkdir(parents=True, exist_ok=False)
    m = dict(status='building', experiment='brightness_variance', builder_sha256=sha(__file__),
             parent_experiment=str(parent_dir), parent_manifest_sha256=sha(parent_dir / 'manifest.json'),
             reference=str(reference), reference_sha256=sha(reference), middle_models=controls,
             distribution=dict(mean=MU, lower=LOWER, upper=UPPER, pre_truncation_sigmas=[.02, .05, .10]),
             matching='Common quantiles at identical source-demo/replica/frame positions; middle float32 values unchanged',
             notes=['No coefficient clipping; truncated-normal inverse CDF, rounded float32',
                    'Transform original unaugmented RGB, never already augmented RGB',
                    'Same theoretical mean, empirical sample means need not be exactly equal',
                    'Changing spread also changes adjacent-step sizes and clipping/rounding effects',
                    'No isolated proof of a noise, memory or causal mechanism',
                    'Middle dataset and three final checkpoints reused; no main training started'],
             datasets={'sigma005': parent['outputs']['shuffled']}, configs={},
             source_train_demos=parent['source_train_demos'], source_valid_demos=parent['source_valid_demos'],
             derived_train_demos=parent['derived_train_demos'], derived_valid_demos=parent['derived_valid_demos'])
    write(root / 'manifest.json', m)
    with h5py.File(parent['source'], 'r') as source, h5py.File(parent['outputs']['shuffled']['path'], 'r') as base:
        for condition, sigma in CONDITIONS.items():
            path = root / f'{condition}.hdf5'
            with h5py.File(path, 'x') as dest:
                for k, v in base.attrs.items(): dest.attrs[k] = v
                dest.create_group('data')
                for k, v in base['data'].attrs.items(): dest['data'].attrs[k] = v
                base.copy(base['mask'], dest, name='mask')
                for index, item in enumerate(parent['train_mapping']):
                    name = item['derived']; original = source['data'][item['source']]
                    source.copy(original, dest['data'], name=name)
                    g = dest['data'][name]; factors = remap(base[f'data/{name}/brightness_factors'][:], sigma)
                    g['obs/agentview_image'][...] = transform(original['obs/agentview_image'][:], factors)
                    g.create_dataset('brightness_factors', data=factors)
                    g.attrs.update(augmentation_source_demo=item['source'], augmentation_replica=item['replica'],
                                   augmentation_mode=condition, pre_truncation_sigma=sigma)
                    if (index + 1) % 90 == 0: print(f'{condition}: {index+1}/{len(parent["train_mapping"])} replicas written', flush=True)
                for item in parent['valid_mapping']:
                    source.copy(source['data'][item['source']], dest['data'], name=item['derived'])
            m['datasets'][condition] = dict(path=str(path), sha256=sha(path))
            for seed in (1, 2, 3):
                cfg = read(parent_dir / f'shuffled_seed{seed}.json')
                cfg['experiment']['name'] = f'{root.name}_{condition}_seed{seed}'
                cfg['train'].update(data=[dict(path=str(path))], output_dir=str(root / 'training'))
                name = f'{condition}_seed{seed}.json'; write(root / name, cfg); m['configs'][name] = sha(root / name)
                if seed == 1:
                    cfg = copy.deepcopy(cfg)
                    cfg['experiment'].update(name=f'{root.name}_{condition}_SMOKE', validate=False, epoch_every_n_steps=10)
                    cfg['experiment']['save'].update(every_n_epochs=1, epochs=[1])
                    cfg['train'].update(num_epochs=1, hdf5_validation_filter_key=None, output_dir=str(root / 'smoke_training'))
                    name = f'{condition}_smoke.json'; write(root / name, cfg); m['configs'][name] = sha(root / name)
    print('Auditing stored pixels, labels, masks, coefficient quantiles and immutable controls...', flush=True)
    m['empirical_coefficients'] = audit(root, m)
    m['status'] = 'audit_passed'; write(root / 'manifest.json', m)
    print(json.dumps(m['empirical_coefficients'], indent=2), flush=True)
    print('VARIANCE_DATA_AUDIT_PASSED; main training has NOT started.', flush=True)
    return m


def verify_configs(root, m):
    for condition in CONDITIONS:
        for seed in (1, 2, 3):
            name = f'{condition}_seed{seed}.json'; assert sha(root / name) == m['configs'][name]
            actual, old = read(root / name), read(Path(m['parent_experiment']) / f'shuffled_seed{seed}.json')
            assert actual['train']['data'] == [dict(path=m['datasets'][condition]['path'])]
            assert actual['train']['output_dir'] == str(root / 'training')
            assert actual['experiment']['name'] == f'{root.name}_{condition}_seed{seed}'
            normalized = copy.deepcopy(actual)
            normalized['train']['data'] = old['train']['data']; normalized['train']['output_dir'] = old['train']['output_dir']
            normalized['experiment']['name'] = old['experiment']['name']
            assert normalized == old, 'Main learning settings changed'
        name = f'{condition}_smoke.json'; assert sha(root / name) == m['configs'][name]
        cfg, expected = read(root / name), read(root / f'{condition}_seed1.json')
        expected['experiment'].update(name=f'{root.name}_{condition}_SMOKE', validate=False, epoch_every_n_steps=10)
        expected['experiment']['save'].update(every_n_epochs=1, epochs=[1])
        expected['train'].update(num_epochs=1, hdf5_validation_filter_key=None, output_dir=str(root / 'smoke_training'))
        assert cfg == expected, 'Smoke settings mismatch'


def preflight(root):
    m = read(root / 'manifest.json')
    assert m['status'] == 'audit_passed' and m['experiment'] == 'brightness_variance'
    assert m['builder_sha256'] == sha(__file__), 'Pilot script changed after preparation'
    verify_parent(m['parent_experiment'], m['reference'])
    assert sha(m['reference']) == m['reference_sha256']
    for entry in m['datasets'].values(): assert sha(entry['path']) == entry['sha256']
    verify_configs(root, m)
    return m


def verify_log(text):
    assert 'finished run successfully' in text.lower(), 'Training did not finish successfully'
    records = re.findall(r'(?m)^Train Epoch (\d+)\s*\n', text)
    assert records == ['1'] and not re.search(r'(?m)^Validation Epoch ', text)
    match = re.search(r'(?m)^Train Epoch 1\s*\n', text)
    row = json.JSONDecoder().raw_decode(text[match.end():].lstrip())[0]
    assert isinstance(row['Loss'], (int, float)) and math.isfinite(row['Loss']), 'Nonfinite smoke loss'
    return row['Loss']


def verify_completed(root, condition):
    record = read(root / f'smoke_{condition}.json')
    assert record['status'] == 'completed', f'Previous {condition} attempt failed/interrupted; inspect its log'
    assert record['manifest_sha256'] == sha(root / 'manifest.json') and record['runner_sha256'] == sha(__file__)
    assert record['config_sha256'] == sha(root / f'{condition}_smoke.json')
    assert sha(record['checkpoint']) == record['checkpoint_sha256'] and sha(record['log']) == record['log_sha256']
    assert verify_log(Path(record['log']).read_text(encoding='utf-8')) == record['loss']
    return record


def smoke(root):
    preflight(root)
    assert Path(sys.prefix).resolve() == (Path.cwd() / '.venv').resolve(), 'Activate project .venv'
    import torch
    assert torch.cuda.is_available(), 'CUDA not available'
    train_script = Path('repos/robomimic/robomimic/scripts/train.py').resolve()
    assert train_script.is_file()
    records = []
    for condition in CONDITIONS:
        marker = root / f'smoke_{condition}.json'
        if marker.exists():
            records.append(verify_completed(root, condition)); print(f'{condition}: existing completed smoke verified; skipped', flush=True); continue
        config = root / f'{condition}_smoke.json'; cfg = read(config)
        print(f'VARIANCE_SMOKE_START: {condition}, seed=1, 10 updates, GPU={torch.cuda.get_device_name(0)}', flush=True)
        target = Path(cfg['train']['output_dir']) / cfg['experiment']['name']
        assert not target.exists(), f'Existing target: {target}; no overwrite'
        (root / 'logs').mkdir(exist_ok=True); log = root / 'logs' / f'smoke_{condition}.log'
        assert not log.exists(), f'Existing log: {log}'
        record = dict(status='running', condition=condition, updates=10, training_seed=1,
                      started_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=sha(root / 'manifest.json'),
                      config_sha256=sha(config), runner_sha256=sha(__file__), train_script_sha256=sha(train_script),
                      python=sys.executable, torch=str(torch.__version__), cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(0), log=str(log))
        write(marker, record)
        try:
            with log.open('x', encoding='utf-8') as stream:
                proc = subprocess.Popen([sys.executable, '-u', str(train_script), '--config', str(config)],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
                try:
                    for line in proc.stdout: print(line, end='', flush=True); stream.write(line); stream.flush()
                    code = proc.wait()
                except BaseException: proc.terminate(); proc.wait(); raise
            assert code == 0, f'Train exit code {code}; inspect {log}'
            loss = verify_log(log.read_text(encoding='utf-8'))
            checkpoints = list(target.rglob('model_epoch_1.pth')); assert len(checkpoints) == 1
            # Only our just-created local training artifact; verifies serialization, not policy success.
            loaded = torch.load(checkpoints[0], map_location='cpu', weights_only=False)
            assert isinstance(loaded, dict) and 'model' in loaded and 'config' in loaded
            record.update(status='completed', loss=loss, checkpoint=str(checkpoints[0]), checkpoint_sha256=sha(checkpoints[0]),
                          log_sha256=sha(log), checkpoint_cpu_deserialization='passed', finished_utc=datetime.now(timezone.utc).isoformat())
            write(marker, record); records.append(record)
        except BaseException as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}'); write(marker, record); raise
    preflight(root)  # Recheck dataset/control hashes after real training.
    write(root / 'smoke_completed.json', dict(status='completed', manifest_sha256=sha(root / 'manifest.json'), runs=records,
          not_checked=['policy action inference', 'simulation rollouts', 'success rate', 'main 5000-update training']))
    print('VARIANCE_SMOKE_COMPLETED: 2 conditions x 10 updates; main training NOT started.', flush=True)


def collect(root):
    preflight(root); summary = read(root / 'smoke_completed.json')
    assert summary['status'] == 'completed' and summary['manifest_sha256'] == sha(root / 'manifest.json')
    for condition in CONDITIONS: verify_completed(root, condition)
    paths = [root / 'manifest.json', root / 'smoke_completed.json']
    paths += list(root.glob('*.json')); paths += list((root / 'logs').glob('*.log'))
    output = Path('outputs/brightness_variance_smoke_latest.zip').resolve(); output.parent.mkdir(exist_ok=True)
    partial = output.with_suffix('.partial.zip')
    with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(paths)):
            z.write(path, (Path(root.name) / path.resolve().relative_to(root)).as_posix())
        z.write(__file__, 'scripts/brightness_variance_pilot.py')
    with zipfile.ZipFile(partial) as z: assert z.testzip() is None
    partial.replace(output)
    print(f'VARIANCE_SMOKE_RECORDS_READY: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'check', 'smoke', 'collect'])
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--parent-dir', type=Path, default=Path('data/brightness_order_20261110_153533_961'))
    parser.add_argument('--reference', type=Path, default=Path('brightness_order_evaluation_reference.json'))
    args = parser.parse_args(); root = args.experiment_dir.resolve()
    if args.phase == 'prepare': prepare(args.parent_dir, root, args.reference)
    elif args.phase == 'check':
        m = preflight(root); stats = audit(root, m)
        assert stats == m['empirical_coefficients']
        print(json.dumps(stats, indent=2)); print('VARIANCE_FILES_CHECK_PASSED; actual CUDA training has NOT run.')
    elif args.phase == 'smoke': smoke(root)
    else: collect(root)


if __name__ == '__main__': main()
