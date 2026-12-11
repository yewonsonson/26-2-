"""Synthetic CPU fixtures only: NOT real Lift data, CUDA training or performance."""
import copy
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import brightness_variance_pilot as pilot
from build_brightness_order_datasets import build as build_parent


def rejects(function, message):
    try: function()
    except (AssertionError, FileNotFoundError): return
    raise AssertionError(message)


def main():
    assert pilot.verify_log('Train Epoch 1\n{"Loss":0.5}\nfinished run successfully!') == .5
    rejects(lambda: pilot.verify_log('Train Epoch 1\n{"Loss":NaN}\nfinished run successfully!'), 'NaN accepted')
    rejects(lambda: pilot.verify_log('Train Epoch 1\n{"Loss":0.5}'), 'Missing success marker accepted')
    rng = np.random.default_rng(77)
    # Dense common-quantile grid checks analytic truncated variances, without sampling noise.
    from statistics import NormalDist
    n = NormalDist(.9, .05); lo, hi = n.cdf(.8), n.cdf(1.)
    base = np.array([n.inv_cdf(lo + u * (hi-lo)) for u in (np.arange(20000)+.5)/20000], dtype=np.float32)
    for sigma in (.02, .10):
        mapped = pilot.remap(base, sigma); a = .1 / sigma
        theoretical = sigma * math.sqrt(1 - 2*a*math.exp(-a*a/2)/math.sqrt(2*math.pi)/math.erf(a/math.sqrt(2)))
        assert abs(float(mapped.std()) - theoretical) < 2e-6
        assert abs(float(mapped.mean()) - .9) < 1e-7
        assert np.array_equal(mapped, pilot.remap(base, sigma))
    with tempfile.TemporaryDirectory(prefix='variance_cpu_fixture_') as tmp:
        root = Path(tmp); source = root/'source.hdf5'
        with h5py.File(source, 'w') as f:
            data=f.create_group('data');data.attrs['env_args']=json.dumps(dict(env_name='Lift'))
            for i, length in enumerate((36,45,40)):
                g=data.create_group(f'demo_{i}');g.attrs['num_samples']=length
                for key, values in dict(actions=rng.normal(size=(length,7)).astype(np.float32), states=rng.normal(size=(length,12)),
                                        rewards=np.zeros(length), dones=np.zeros(length)).items():g.create_dataset(key,data=values)
                obs=g.create_group('obs');obs.create_dataset('agentview_image',data=rng.integers(0,256,(length,84,84,3),dtype=np.uint8),compression='gzip')
                for key, size in [('robot0_eef_pos',3),('robot0_eef_quat',4),('robot0_gripper_qpos',2)]:
                    obs.create_dataset(key,data=rng.normal(size=(length,size)).astype(np.float32))
            data.attrs['total']=121;mask=f.create_group('mask')
            mask.create_dataset('train',data=np.array(['demo_0','demo_1'],dtype='S'));mask.create_dataset('valid',data=np.array(['demo_2'],dtype='S'))
        parent=root/'parent';pm=build_parent(source,Path(__file__).with_name('order_baseline_template.json'),parent)
        reference=root/'reference.json';ref=dict(training_experiment=str(parent),training_manifest_sha256=pilot.sha(parent/'manifest.json'),models={})
        for seed in (1,2,3):
            checkpoint=parent/f'fake_model_seed{seed}'/'model_epoch_50.pth';checkpoint.parent.mkdir();checkpoint.write_bytes(f'fake checkpoint {seed}'.encode())
            cfg=parent/f'shuffled_seed{seed}.json';model=dict(path=str(checkpoint),sha256=pilot.sha(checkpoint),config_sha256=pilot.sha(cfg))
            ref['models'][f'shuffled_seed{seed}']=model
            pilot.write(parent/f'main_seed{seed}_completed.json',dict(status='completed',phase='main',training_seed=seed,
                manifest_sha256=ref['training_manifest_sha256'],runs=[dict(mode='shuffled',checkpoint=str(checkpoint),checkpoint_sha256=model['sha256'])]))
        pilot.write(reference,ref)
        preserved={str(p):pilot.sha(p) for p in [source,reference,*parent.rglob('*')] if p.is_file()}
        experiment=root/'variance';m=pilot.prepare(parent,experiment,reference)
        assert m['derived_train_demos']==6 and m['derived_valid_demos']==1
        assert m['datasets']['sigma005']==pm['outputs']['shuffled']
        assert all(pilot.sha(p)==digest for p,digest in preserved.items()), 'An old artifact changed'
        pilot.preflight(experiment)
        assert pilot.audit(experiment,m)==m['empirical_coefficients']
        rejects(lambda:pilot.prepare(parent,experiment,reference),'Existing output accepted')
        for condition in pilot.CONDITIONS:
            cfg=pilot.read(experiment/f'{condition}_smoke.json')
            assert cfg['experiment']['epoch_every_n_steps']==10 and cfg['train']['num_epochs']==1
            assert cfg['train']['hdf5_validation_filter_key'] is None and not cfg['experiment']['validate']
        cfgpath=experiment/'sigma002_smoke.json';original=cfgpath.read_bytes();cfgpath.write_bytes(original+b'\n')
        rejects(lambda:pilot.preflight(experiment),'Changed config accepted');cfgpath.write_bytes(original)
        # Simulated records exercise packaging/identity checks without invoking torch or CUDA.
        (experiment/'logs').mkdir()
        for condition in pilot.CONDITIONS:
            checkpoint=experiment/f'FAKE_{condition}.pth';checkpoint.write_bytes(b'CPU FIXTURE, NOT A MODEL')
            log=experiment/'logs'/f'smoke_{condition}.log';log.write_text('Train Epoch 1\n{"Loss":0.5}\nfinished run successfully!',encoding='utf-8')
            pilot.write(experiment/f'smoke_{condition}.json',dict(status='completed',manifest_sha256=pilot.sha(experiment/'manifest.json'),
                runner_sha256=pilot.sha(pilot.__file__),config_sha256=pilot.sha(experiment/f'{condition}_smoke.json'),
                checkpoint=str(checkpoint),checkpoint_sha256=pilot.sha(checkpoint),log=str(log),log_sha256=pilot.sha(log),loss=.5))
            pilot.verify_completed(experiment,condition)
        pilot.write(experiment/'smoke_completed.json',dict(status='completed',manifest_sha256=pilot.sha(experiment/'manifest.json')))
        previous=Path.cwd()
        try:
            os.chdir(root);pilot.collect(experiment)
            import zipfile
            with zipfile.ZipFile(root/'outputs/brightness_variance_smoke_latest.zip') as z:
                assert z.testzip() is None and not any(x.endswith(('.pth','.hdf5')) for x in z.namelist())
        finally:os.chdir(previous)
        # Updating a file hash cannot hide a semantic label/pixel error from the full audit.
        tampered=copy.deepcopy(m);entry=tampered['datasets']['sigma010']
        with h5py.File(entry['path'],'r+') as f:f['data/demo_0/actions'][0,0]+=1
        entry['sha256']=pilot.sha(entry['path'])
        rejects(lambda:pilot.audit(experiment,tampered),'Wrong action label passed semantic audit')
        assert all(pilot.sha(p)==digest for p,digest in preserved.items())
    print('VARIANCE_PILOT_CPU_CHECK_PASSED')
    print('Synthetic only: inverse CDF and theoretical moments, matched factor-frame order, original RGB pixels/labels/valid, immutable controls, configs, nonfinite/missing success rejection, no overwrite, zip integrity.')
    print('NOT tested: actual server files, GPU, robomimic model deserialization, real training or policy success.')


if __name__=='__main__':main()
