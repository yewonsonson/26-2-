"""Create matched coefficient-pool order datasets, audit pixels, and prepare configs.

Offline CPU data preparation only. No GPU training or simulator execution.
The matching unit is one source demonstration and one augmentation replica.
Coefficient multisets match exactly; image-factor pairings intentionally differ.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

MODES = ('shuffled', 'brightening', 'darkening')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def coefficient_orders(length, replicas, rng, mu=.9, sigma=.05, lower=.8, upper=1.):
    import numpy as np
    assert length >= 2 and replicas >= 1 and sigma > 0 and lower < mu < upper
    assert 0 < lower < upper <= 1., 'This first experiment uses darkening-only factors.'
    pool = []
    while len(pool) < length * replicas:
        draws = rng.normal(mu, sigma, max(32, 2 * (length * replicas - len(pool))))
        pool.extend(draws[(draws >= lower) & (draws <= upper)].tolist())
    pool = np.asarray(pool[:length * replicas], dtype=np.float32).reshape(replicas, length)
    ascending = np.sort(pool, axis=1)
    result = {'brightening': ascending, 'darkening': ascending[:, ::-1].copy(),
              'shuffled': np.stack([rng.permutation(row) for row in ascending])}
    assert all(np.array_equal(np.sort(x, axis=1), ascending) for x in result.values())
    return result


def transform(images, factors):
    import numpy as np
    return np.clip(np.rint(images.astype(np.float32) * factors[:, None, None, None]), 0, 255).astype(np.uint8)


def assert_group_equal(source, destination, skip=()):
    """Compare all source datasets recursively, including observations and labels."""
    import h5py
    import numpy as np
    def visit(name, item):
        if isinstance(item, h5py.Dataset) and name not in skip:
            assert name in destination and np.array_equal(item[...], destination[name][...]), name
    source.visititems(visit)


def build(source_path, template_path, output_dir, replicas=3, seed=2101,
          mu=.9, sigma=.05, lower=.8, upper=1., training_seeds=(1, 2, 3)):
    import h5py
    import numpy as np
    source_path, template_path, output_dir = map(Path, (source_path, template_path, output_dir))
    assert not output_dir.exists(), 'Choose a NEW experiment directory; never overwrite.'
    template = json.loads(template_path.read_text(encoding='utf-8'))
    assert template['algo_name'] == 'bc' and template['algo']['rnn']['enabled']
    assert not template['train']['hdf5_load_next_obs']
    assert template['train']['hdf5_filter_key'] == 'train' and template['train']['hdf5_validation_filter_key'] == 'valid'
    assert template['experiment'].get('ckpt_path') is None
    assert template['observation']['modalities']['obs']['rgb'] == ['agentview_image']
    assert template['observation']['encoder']['rgb']['obs_randomizer_class'] is None
    assert template['train']['seq_length'] == 10
    source_hash = sha256_file(source_path)
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = {mode: output_dir / (mode + '.hdf5') for mode in MODES}
    manifest = dict(status='building', source=str(source_path.resolve()), source_sha256=source_hash,
                    template_sha256=sha256_file(template_path), generator_sha256=sha256_file(__file__),
                    augmentation_seed=seed, replicas=replicas,
                    distribution=dict(type='rejection-sampled truncated normal, float32 coefficients',
                                      pre_truncation_mu=mu, pre_truncation_sigma=sigma, lower=lower, upper=upper),
                    modes=list(MODES), training_seeds=list(training_seeds), train_mapping=[], valid_mapping=[],
                    notes=['Same coefficient multiset per source-demo/replica across all three modes',
                           'Frames, labels and state sequence are never reordered',
                           'Not matched per-source-frame candidates or output pixel histograms',
                           'Ordering changes adjacent variation and task-stage brightness exposure',
                           'Gaussian parameters precede truncation; empirical moments are recorded',
                           'BC-RNN learns length-10 windows, not entire demonstrations in one unroll',
                           'Training rollouts disabled for all new conditions; evaluate final epoch 50 separately',
                           'No trained policy result is produced by this builder'])
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    rng = np.random.default_rng(seed)
    handles, diagnostics = {}, []
    with h5py.File(source_path, 'r') as source:
        train = sorted(source['mask/train'].asstr()[:].tolist(), key=lambda n: int(n[5:]))
        valid = sorted(source['mask/valid'].asstr()[:].tolist(), key=lambda n: int(n[5:]))
        assert train and valid and set(train).isdisjoint(valid)
        assert set(train) | set(valid) == set(source['data'])
        try:
            for mode, path in paths.items():
                handle = h5py.File(path, 'x'); handles[mode] = handle
                for key, value in source.attrs.items(): handle.attrs[key] = value
                handle.create_group('data'); handle.create_group('mask')
                for key, value in source['data'].attrs.items(): handle['data'].attrs[key] = value
            names, valid_names, total = [], [], 0
            for index, original in enumerate(train):
                group = source['data'][original]
                assert 'next_obs' not in group and 'brightness_factors' not in group
                images = group['obs/agentview_image'][:]; length = len(group['actions'])
                assert images.shape == (length, 84, 84, 3) and images.dtype == np.uint8
                assert group.attrs['num_samples'] == length and np.isfinite(group['actions'][:]).all()
                orders = coefficient_orders(length, replicas, rng, mu, sigma, lower, upper)
                for lane in range(replicas):
                    name = f'demo_{len(names)}'; names.append(name); total += length
                    manifest['train_mapping'].append(dict(source=original, replica=lane, derived=name, length=length))
                    for mode, handle in handles.items():
                        source.copy(group, handle['data'], name=name)
                        target = handle['data'][name]; factors = orders[mode][lane]
                        target['obs/agentview_image'][...] = transform(images, factors)
                        target.create_dataset('brightness_factors', data=factors)
                        target.attrs['augmentation_source_demo'] = original
                        target.attrs['augmentation_replica'] = lane
                        target.attrs['augmentation_mode'] = mode
                        diff = np.diff(factors)
                        diagnostics.append(dict(source=original, replica=lane, derived=name, mode=mode, length=length,
                                                mean=float(factors.mean()), std=float(factors.std()),
                                                min=float(factors.min()), max=float(factors.max()),
                                                mean_abs_step=float(np.abs(diff).mean()),
                                                increasing_steps=int((diff > 0).sum()), decreasing_steps=int((diff < 0).sum())))
                if (index + 1) % 20 == 0: print(f'Built {index+1}/{len(train)} source demos', flush=True)
            for original in valid:
                name = f'demo_{len(names)+len(valid_names)}'; valid_names.append(name)
                total += len(source['data'][original]['actions'])
                for handle in handles.values(): source.copy(source['data'][original], handle['data'], name=name)
                manifest['valid_mapping'].append(dict(source=original, derived=name))
            for handle in handles.values():
                handle['data'].attrs['total'] = total
                handle['mask'].create_dataset('train', data=np.asarray(names, dtype='S'))
                handle['mask'].create_dataset('valid', data=np.asarray(valid_names, dtype='S'))
        finally:
            for handle in handles.values(): handle.close()
    # Reopen actual stored arrays; metadata alone is insufficient for this intervention.
    stored = {mode: h5py.File(path, 'r') for mode, path in paths.items()}
    all_coefficients = {mode: [] for mode in MODES}
    try:
        with h5py.File(source_path, 'r') as source:
            for mode, handle in stored.items():
                assert handle['mask/train'].asstr()[:].tolist() == names
                assert handle['mask/valid'].asstr()[:].tolist() == valid_names
                assert set(handle['data']) == set(names) | set(valid_names)
                assert handle['data'].attrs['total'] == total
                assert handle['data'].attrs['env_args'] == source['data'].attrs['env_args']
            for item in manifest['train_mapping']:
                original = source['data'][item['source']]; reference_pool = None
                for mode, handle in stored.items():
                    target = handle['data'][item['derived']]; factors = target['brightness_factors'][:]
                    assert factors.shape == (item['length'],) and np.isfinite(factors).all()
                    assert np.all((factors >= lower) & (factors <= upper))
                    pool = np.sort(factors)
                    if reference_pool is None: reference_pool = pool
                    assert np.array_equal(pool, reference_pool)
                    if mode == 'brightening': assert np.all(np.diff(factors) >= 0)
                    if mode == 'darkening': assert np.all(np.diff(factors) <= 0)
                    assert_group_equal(original, target, skip=('obs/agentview_image',))
                    assert np.array_equal(target['obs/agentview_image'][:], transform(original['obs/agentview_image'][:], factors))
                    all_coefficients[mode].append(factors)
            for item in manifest['valid_mapping']:
                for handle in stored.values():
                    target = handle['data'][item['derived']]
                    assert 'brightness_factors' not in target
                    assert_group_equal(source['data'][item['source']], target)
    finally:
        for handle in stored.values(): handle.close()
    assert sha256_file(source_path) == source_hash
    for mode, arrays in all_coefficients.items():
        values = np.concatenate(arrays)
        manifest.setdefault('empirical_coefficients', {})[mode] = dict(mean=float(values.mean()), std=float(values.std()),
                                                                        min=float(values.min()), max=float(values.max()), count=len(values))
    with (output_dir / 'schedule_diagnostics.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(diagnostics[0])); writer.writeheader(); writer.writerows(diagnostics)
    # Keep the baseline architecture/optimizer, but freeze the new experiment's train/evaluation separation.
    configs = {}
    for mode, path in paths.items():
        for training_seed in training_seeds:
            config = copy.deepcopy(template)
            config['experiment'].update(name=f'{output_dir.name}_{mode}_seed{training_seed}', validate=True,
                                        epoch_every_n_steps=100, render=False, render_video=False, ckpt_path=None)
            config['experiment']['rollout']['enabled'] = False
            config['experiment']['save'].update(enabled=True, every_n_seconds=None, every_n_epochs=10, epochs=[50],
                                                  on_best_validation=False, on_best_rollout_return=False, on_best_rollout_success_rate=False)
            config['train'].update(data=[dict(path=str(path.resolve()))], output_dir=str((output_dir / 'training').resolve()),
                                   num_epochs=50, seed=training_seed)
            filename = f'{mode}_seed{training_seed}.json'
            (output_dir / filename).write_text(json.dumps(config, indent=2), encoding='utf-8')
            configs[filename] = sha256_file(output_dir / filename)
            if training_seed == training_seeds[0]:
                smoke = copy.deepcopy(config)
                smoke['experiment'].update(name=f'{output_dir.name}_{mode}_SMOKE', validate=False, epoch_every_n_steps=10)
                smoke['experiment']['save'].update(every_n_epochs=1, epochs=[1])
                smoke['train'].update(num_epochs=1, output_dir=str((output_dir / 'smoke_training').resolve()),
                                      hdf5_validation_filter_key=None)
                filename = f'{mode}_smoke.json'
                (output_dir / filename).write_text(json.dumps(smoke, indent=2), encoding='utf-8')
                configs[filename] = sha256_file(output_dir / filename)
    manifest.update(status='audit_passed', source_train_demos=len(train), source_valid_demos=len(valid),
                    derived_train_demos=len(names), derived_valid_demos=len(valid_names), total_transitions_per_mode=total,
                    outputs={mode: dict(path=str(path.resolve()), sha256=sha256_file(path)) for mode, path in paths.items()},
                    configs=configs, numpy_version=np.__version__, h5py_version=h5py.__version__)
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ['status','source_train_demos','source_valid_demos','derived_train_demos','derived_valid_demos','empirical_coefficients']}, indent=2))
    print('ORDER_DATASETS_AUDIT_PASSED; training has NOT started.', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/lift_ph_rgb_v15.hdf5'))
    parser.add_argument('--baseline-config', type=Path, default=Path('configs/lift_rgb_bc_rnn_baseline_pilot.json'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--replicas', type=int, default=3)
    parser.add_argument('--seed', type=int, default=2101)
    parser.add_argument('--mu', type=float, default=.9)
    parser.add_argument('--sigma', type=float, default=.05)
    parser.add_argument('--lower', type=float, default=.8)
    parser.add_argument('--upper', type=float, default=1.)
    args = parser.parse_args()
    build(args.source, args.baseline_config, args.output_dir, args.replicas, args.seed, args.mu, args.sigma, args.lower, args.upper)


if __name__ == '__main__': main()
