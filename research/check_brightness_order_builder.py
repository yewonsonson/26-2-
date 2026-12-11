"""Synthetic CPU checks only; no real robot data, GPU, or BC-RNN results."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
from build_brightness_order_datasets import MODES, build, coefficient_orders, sha256_file


def main():
    for length in (10, 11, 36, 48, 75, 200):
        orders = coefficient_orders(length, 3, np.random.default_rng(2101))
        again = coefficient_orders(length, 3, np.random.default_rng(2101))
        for mode in MODES:
            assert np.array_equal(orders[mode], again[mode])
            assert np.array_equal(np.sort(orders[mode], axis=1), orders['brightening'])
        assert np.all(np.diff(orders['brightening'], axis=1) >= 0)
        assert np.all(np.diff(orders['darkening'], axis=1) <= 0)
    rng = np.random.default_rng(77)
    template = Path(__file__).parent / 'order_baseline_template.json'
    with tempfile.TemporaryDirectory(prefix='order_builder_fixture_') as tmp:
        root = Path(tmp); source = root / 'source.hdf5'
        with h5py.File(source, 'x') as file:
            data = file.create_group('data'); data.attrs['env_args'] = json.dumps({'env_name': 'Lift'})
            data.attrs['total'] = 36 + 45 + 40
            for i, length in enumerate((36, 45, 40)):
                group = data.create_group(f'demo_{i}'); group.attrs['num_samples'] = length
                group.create_dataset('actions', data=rng.normal(size=(length, 7)).astype(np.float32))
                group.create_dataset('states', data=rng.normal(size=(length, 12)))
                group.create_dataset('rewards', data=np.zeros(length))
                group.create_dataset('dones', data=np.zeros(length))
                obs = group.create_group('obs')
                obs.create_dataset('agentview_image', data=rng.integers(0, 256, (length,84,84,3), dtype=np.uint8), compression='gzip')
                obs.create_dataset('robot0_eef_pos', data=rng.normal(size=(length,3)))
            mask = file.create_group('mask')
            mask.create_dataset('train', data=np.array(['demo_0','demo_1'], dtype='S'))
            mask.create_dataset('valid', data=np.array(['demo_2'], dtype='S'))
        before = sha256_file(source)
        a = build(source, template, root / 'first')
        b = build(source, template, root / 'second')
        assert a['status'] == b['status'] == 'audit_passed'
        assert a['derived_train_demos'] == 6 and a['derived_valid_demos'] == 1
        assert a['total_transitions_per_mode'] == 3 * (36+45) + 40
        assert sha256_file(source) == before
        for mode in MODES:
            smoke = json.loads((root/'first'/f'{mode}_smoke.json').read_text())
            assert not smoke['experiment']['validate']
            assert smoke['train']['hdf5_validation_filter_key'] is None
            assert smoke['train']['hdf5_filter_key'] == 'train'
            with h5py.File(root/'first'/f'{mode}.hdf5') as f1, h5py.File(root/'second'/f'{mode}.hdf5') as f2:
                for name in f1['mask/train'].asstr()[:]:
                    assert np.array_equal(f1[f'data/{name}/brightness_factors'][:], f2[f'data/{name}/brightness_factors'][:])
                    assert np.array_equal(f1[f'data/{name}/obs/agentview_image'][:], f2[f'data/{name}/obs/agentview_image'][:])
            for seed in (1,2,3):
                config = json.loads((root/'first'/f'{mode}_seed{seed}.json').read_text())
                assert config['train']['seed'] == seed and config['train']['num_epochs'] == 50
                assert config['algo'] == json.loads(template.read_text())['algo']
                assert config['experiment']['epoch_every_n_steps'] == 100
                assert not config['experiment']['rollout']['enabled']
        runner = Path(__file__).with_name('run_brightness_order_training.py')
        command = [sys.executable, str(runner), '--experiment-dir', str(root/'first'), '--phase', 'smoke', '--check-only']
        checked = subprocess.run(command, capture_output=True, text=True)
        assert checked.returncode == 0, checked.stderr
        assert 'preflight_passed' in checked.stdout and 'CHECK_ONLY' in checked.stdout
        # Reproduce the reported legacy smoke-config failure and verify recovery.
        first = root/'first'
        legacy_manifest = json.loads((first/'manifest.json').read_text())
        untouched_main = {name: sha256_file(first/name) for name in legacy_manifest['configs'] if not name.endswith('_smoke.json')}
        untouched_data = {mode: sha256_file(first/f'{mode}.hdf5') for mode in MODES}
        for mode in MODES:
            path = first/f'{mode}_smoke.json'
            config = json.loads(path.read_text()); config['train']['hdf5_validation_filter_key'] = 'valid'
            path.write_text(json.dumps(config)); legacy_manifest['configs'][path.name] = sha256_file(path)
            target = Path(config['train']['output_dir'])/config['experiment']['name']
            target.mkdir(parents=True)
        (first/'manifest.json').write_text(json.dumps(legacy_manifest))
        (first/'smoke_completed.json').write_text(json.dumps(dict(status='failed', runs=[])))
        (first/'logs').mkdir()
        (first/'logs/smoke_shuffled_seed1.log').write_text('specified validation filter key valid, but config.experiment.validate is not set')
        repair_script = Path(__file__).with_name('repair_order_smoke_validation.py')
        fixed = subprocess.run([sys.executable,str(repair_script),'--experiment-dir',str(first)],capture_output=True,text=True)
        assert fixed.returncode == 0, fixed.stderr
        assert 'ORDER_SMOKE_VALIDATION_REPAIR_COMPLETED' in fixed.stdout
        assert all(sha256_file(first/name)==value for name,value in untouched_main.items())
        assert all(sha256_file(first/f'{mode}.hdf5')==value for mode,value in untouched_data.items())
        assert list((first/'repairs').rglob('failed_smoke_completed.json'))
        repaired_check = subprocess.run(command,capture_output=True,text=True)
        assert repaired_check.returncode == 0, repaired_check.stderr
        # A prepared config edit must be caught before any CUDA or training call.
        path = root/'first'/'shuffled_smoke.json'
        path.write_text(path.read_text() + '\n')
        rejected = subprocess.run(command, capture_output=True, text=True)
        assert rejected.returncode != 0 and 'Config changed' in rejected.stderr
        try:
            build(source, template, root/'first')
        except AssertionError as exc:
            assert 'NEW' in str(exc)
        else:
            raise AssertionError('Overwrite protection failed')
    print('ORDER_BUILDER_CPU_CHECK_PASSED')
    print('Checked reproducible pools, equal multisets, monotonic directions, stored pixels, label/state/validation preservation, configs and overwrite refusal.')
    print('Also checked smoke validation consistency, legacy-failure repair, archived evidence, unchanged HDF5/main configs, and repaired preflight.')
    print('NOT checked: remote execution, CUDA, official BC-RNN training or policy performance.')


if __name__ == '__main__': main()
