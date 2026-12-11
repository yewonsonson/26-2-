"""Synthetic CPU checks. They never train a real model or run MuJoCo."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import zipfile

import matched_noaug as runner
from external_lighting_rules import lighting_xml, nonlighting_signature


def rejects(fn):
    try: fn()
    except (AssertionError, FileNotFoundError): return
    raise AssertionError('Invalid artifact accepted')


def tests():
    print('SYNTHETIC_FIXTURE_ONLY: all training outputs below are fake CPU checks, never research results.', flush=True)
    import h5py
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from build_brightness_order_datasets import build
    source_config = Path(__file__).resolve().parent.parent / 'order_baseline_template.json'
    with tempfile.TemporaryDirectory(prefix='matched_noaug_cpu_') as temp:
        project = Path(temp)
        source = project / 'source.hdf5'
        rng = np.random.default_rng(9)
        with h5py.File(source, 'w') as f:
            data = f.create_group('data'); data.attrs['env_args'] = json.dumps(dict(env_name='Lift'))
            data.attrs['total'] = 37
            for i, length in enumerate((12, 15, 10)):
                g = data.create_group(f'demo_{i}'); g.attrs['num_samples'] = length
                for k, v in dict(actions=rng.normal(size=(length, 7)), states=rng.normal(size=(length, 4)),
                                 rewards=np.zeros(length), dones=np.zeros(length)).items(): g.create_dataset(k, data=v)
                obs = g.create_group('obs')
                obs.create_dataset('agentview_image', data=rng.integers(0, 256, (length, 84, 84, 3), dtype=np.uint8), compression='gzip')
                obs.create_dataset('robot0_eef_pos', data=rng.normal(size=(length, 3)))
            mask = f.create_group('mask')
            mask.create_dataset('train', data=np.asarray(['demo_0', 'demo_1'], dtype='S'))
            mask.create_dataset('valid', data=np.asarray(['demo_2'], dtype='S'))
        parent = project / 'parent'
        build(source, source_config, parent)
        script = project / 'repos/robomimic/robomimic/scripts/train.py'
        script.parent.mkdir(parents=True)
        script.write_text('''import copy,json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[sys.argv.index('--config')+1]).read_text())
n=c['train']['num_epochs']
p=Path(c['train']['output_dir'])/c['experiment']['name']/'time'/'models'
p.mkdir(parents=True,exist_ok=False)
s=copy.deepcopy(c)
s['algo']['optim_params']['policy'].update(num_epochs=n,num_train_batches=c['experiment']['epoch_every_n_steps'])
(p/f'model_epoch_{n}.pth').write_text(json.dumps(dict(model={'w':[1.,2.]},config=s)))
for e in range(1,n+1):
    for k in (('Train','Validation') if c['experiment']['validate'] else ('Train',)):
        print(f'{k} Epoch {e}');print(json.dumps(dict(Loss=1/e,L2_Loss=1/e)))
print('finished run successfully!')
''', encoding='utf-8')
        runner.write(parent / 'main_seed1_completed.json', dict(train_script_sha256=runner.sha(script)))
        root = runner.prepare(project, parent, expected_hash=None)
        m = runner.preflight(root)
        assert m['audit']['source_train_demos'] == 2 and m['audit']['train_replicas'] == 6
        assert m['audit']['train_frames'] == 81 and m['audit']['valid_frames'] == 10
        assert runner.prepare(project) == root
        rejects(lambda: runner.parent_info(parent))  # production refuses the synthetic identity
        cfgpath = root / 'noaug_seed2.json'; cfgbytes = cfgpath.read_bytes()
        bad = runner.read(cfgpath); bad['train']['batch_size'] = 9; runner.write(cfgpath, bad)
        rejects(lambda: runner.preflight(root)); cfgpath.write_bytes(cfgbytes)
        with h5py.File(m['dataset'], 'r+') as f:
            f['data/demo_0/actions'][0, 0] += 1
        rejects(lambda: runner.audit_dataset(root, m))
        with h5py.File(m['dataset'], 'r+') as f, h5py.File(source, 'r') as s:
            f['data/demo_0/actions'][...] = s['data/demo_0/actions'][...]
        # Dataset bytes may have a new checksum after an in-place restore. Record the
        # synthetic fixture checksum; no production artifact is ever rewritten.
        m['dataset_sha256'] = runner.sha(m['dataset']); runner.write(root / 'manifest.json', m)
        runner.preflight(root)
        expected = runner.read(cfgpath)
        saved = copy.deepcopy(expected)
        saved['algo']['optim_params']['policy'].update(num_epochs=50, num_train_batches=100)
        runner.config_check(saved, expected)
        bad = copy.deepcopy(saved); bad['algo']['optim_params']['policy']['num_epochs'] = True
        rejects(lambda: runner.config_check(bad, expected))
        bad = copy.deepcopy(saved); bad['algo']['optim_params']['policy']['learning_rate']['initial'] = .1
        rejects(lambda: runner.config_check(bad, expected))
        def fake_load(path, **kwargs):
            value = runner.read(path); value['model']['w'] = np.array(value['model']['w']); return value
        torch = SimpleNamespace(__version__='CPU_FIXTURE_ONLY', version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(get_device_name=lambda i: 'FAKE_CPU'), load=fake_load,
            is_tensor=lambda x: isinstance(x, np.ndarray), isfinite=np.isfinite)
        rejects(lambda: runner.verify_record(root, 'smoke', 1))
        runner.train_one(root, 'smoke', 1, torch)
        assert runner.verify_record(root, 'smoke', 1)['updates'] == 10
        for seed in (1, 2, 3): runner.train_one(root, 'main', seed, torch)
        hashes = {s: runner.verify_record(root, 'main', s)['checkpoint_sha256'] for s in (1, 2, 3)}
        for seed in (1, 2, 3):
            assert runner.train_one(root, 'main', seed, torch)['checkpoint_sha256'] == hashes[seed]
        runner.collect(root)
        with zipfile.ZipFile(project / 'outputs/matched_noaug_training_latest.zip') as z:
            assert z.testzip() is None and not any(n.endswith(('.pth', '.hdf5')) for n in z.namelist())
            assert len(json.loads(z.read(root.name + '/main_completed.json'))['runs']) == 3
        recpath = runner.record_path(root, 'main', 2); original = recpath.read_bytes()
        bad = runner.read(recpath); bad['status'] = 'failed'; runner.write(recpath, bad)
        rejects(lambda: runner.train_one(root, 'main', 2, torch)); recpath.write_bytes(original)
        log = Path(runner.read(recpath)['log']); old = log.read_bytes(); log.write_bytes(old + b'changed')
        rejects(lambda: runner.verify_record(root, 'main', 2)); log.write_bytes(old)
        rejects(lambda: runner.check_finite_weights({'w': np.array([float('nan')])}, torch))
    xml = '<mujoco><worldbody><light name="a" diffuse="1 1 1" pos="0 0 2"/><body name="cube" pos="0 0 0"/></worldbody></mujoco>'
    changed, samples = lighting_xml(xml, 7)
    assert lighting_xml(xml, 7) == (changed, samples)
    assert lighting_xml(xml, 8)[0] != changed and nonlighting_signature(xml) == nonlighting_signature(changed)
    assert all(.1 <= x <= .8 for row in samples for x in row['diffuse'])
    rejects(lambda: lighting_xml('<mujoco><worldbody/></mujoco>', 1))
    rejects(lambda: runner.parse_metrics('finished run successfully!', 50))
    print('COMPLETION_CPU_CHECK_PASSED')
    print('Synthetic only: exact source copies, masks, shared configs, finite metrics/weights, checkpoint runtime fields, 3-run collection, no overwrite, tamper rejection, deterministic lighting-only XML edits.')
    print('NOT tested locally: server paths, actual CUDA/PyTorch training, renderer, checkpoint inference, real lighting compatibility or research performance.')


if __name__ == '__main__': tests()
