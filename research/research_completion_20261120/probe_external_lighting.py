"""User-run CUDA/renderer compatibility probe, NOT final performance evaluation."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import traceback
from datetime import datetime
import zipfile

import matched_noaug as baseline
from external_lighting_rules import SOURCE_SHA256, SOURCE_URL, SNAPSHOT, lighting_xml


def collect(folder, project):
    target = project / 'outputs/external_lighting_probe_latest.zip'
    partial = target.with_suffix('.partial.zip')
    with zipfile.ZipFile(partial, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file(): z.write(p, (Path(folder.name) / p.relative_to(folder)).as_posix())
        for name in ('probe_external_lighting.py', 'external_lighting_rules.py'):
            z.write(Path(__file__).with_name(name), 'scripts/' + name)
    os.replace(partial, target)
    print(f'EXTERNAL_LIGHTING_PROBE_RECORDS_READY: {target}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, default=Path.cwd())
    a = p.parse_args()
    project = a.project.resolve()
    folder = project / 'outputs' / f'external_lighting_probe_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', purpose='Compatibility only; no success-rate estimate, no final evaluation plan frozen',
                  started_utc=baseline.now(), upstream_source=SOURCE_URL, upstream_sha256=SOURCE_SHA256,
                  adapted_rule='For every existing XML light, independently sample diffuse RGB uniformly in [0.1,0.8]; fixed within an episode',
                  adaptation='Port lighting-only XML edits to current robosuite/MuJoCo; checkpoint epoch stays 50; no best-checkpoint selection',
                  cases=[], not_checked=['50 held-out final states', 'full closed-loop rollouts', 'task success rates',
                                         'full RoboSaGA benchmark reproduction', 'time-varying illumination'])
    env = None
    try:
        assert Path(sys.prefix).resolve() == project / '.venv', 'Activate project .venv'
        import h5py
        import imageio.v3 as iio
        import numpy as np
        import torch
        import robosuite
        import robosuite.macros as macros
        import robomimic.utils.file_utils as FileUtils
        assert torch.cuda.is_available() and macros.IMAGE_CONVENTION == 'opengl'
        parent = project / baseline.PARENT_REL
        assert baseline.sha(parent / 'manifest.json') == baseline.PARENT_HASH
        record = baseline.read(parent / 'main_seed1_completed.json')
        assert record['status'] == 'completed' and record['phase'] == 'main'
        model = next(r for r in record['runs'] if r['mode'] == 'shuffled')
        checkpoint = Path(model['checkpoint'])
        assert checkpoint.name == 'model_epoch_50.pth' and baseline.sha(checkpoint) == model['checkpoint_sha256']
        archive = project / 'outputs/baseline_clean_eval_20261102_172658/rollouts.hdf5'
        assert baseline.sha(archive) == '2979ac149ec7f7aee940c02cde6c4d5bf53d8254caa96f2f2b183cc7ec25868a'
        random.seed(20261120); np.random.seed(20261120); torch.manual_seed(20261120)
        policy, ckpt = FileUtils.policy_from_checkpoint(ckpt_path=str(checkpoint), device=torch.device('cuda:0'), verbose=False)
        cfg, _ = FileUtils.config_from_checkpoint(ckpt_dict=ckpt)
        assert cfg.train.frame_stack == 1 and cfg.algo.rnn.enabled and not cfg.algo.rnn.open_loop
        keys = list(cfg.observation.modalities.obs.low_dim) + list(cfg.observation.modalities.obs.rgb)
        assert list(cfg.observation.modalities.obs.rgb) == ['agentview_image'] and 'object' not in keys
        env, _ = FileUtils.env_from_checkpoint(ckpt_dict=copy.deepcopy(ckpt), render=False, render_offscreen=True, verbose=False)
        report.update(checkpoint=str(checkpoint), checkpoint_sha256=model['checkpoint_sha256'],
                      torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                      robosuite=robosuite.__version__, policy_keys=keys)
        with h5py.File(archive, 'r') as f:
            # Development cases only, selected before probing; never used as final holdout.
            for index in (0, 1):
                group = f[f'data/demo_{index}']
                xml = group.attrs['model_file']
                if isinstance(xml, bytes): xml = xml.decode()
                initial = dict(model=str(xml), states=np.asarray(group['states'][0], dtype=np.float64))
                if 'ep_meta' in group.attrs:
                    initial['ep_meta'] = group.attrs['ep_meta']
                    if isinstance(initial['ep_meta'], bytes): initial['ep_meta'] = initial['ep_meta'].decode()
                changed, samples = lighting_xml(initial['model'], 20261120 + index)
                raw_snapshots = {}
                record_case = dict(development_case=f'demo_{index}', lighting_seed=20261120 + index, samples=samples, modes={})
                for mode in ('native', 'external_lighting'):
                    state = copy.deepcopy(initial)
                    if mode == 'external_lighting': state['model'] = changed
                    obs = env.reset_to(state)
                    restored = np.asarray(env.get_state()['states'], dtype=np.float64)
                    error = float(np.max(np.abs(restored - initial['states'])))
                    assert error <= 1e-10, f'Physical state changed by lighting: {error}'
                    assert not env.is_success()['task'], 'Probe begins already successful'
                    raw = {k: np.array(obs[k], copy=True) for k in keys}
                    image = raw['agentview_image']
                    assert image.shape == (84, 84, 3) and image.dtype == np.uint8
                    assert all(np.isfinite(v).all() for v in raw.values())
                    raw_snapshots[mode] = raw
                    iio.imwrite(folder / f'demo_{index}_{mode}.png', image)
                    policy.start_episode()
                    action = np.asarray(policy(ob=raw))
                    assert action.shape == (7,) and np.isfinite(action).all()
                    next_obs, reward, done, info = env.step(action)
                    assert next_obs['agentview_image'].shape == (84, 84, 3)
                    assert np.isfinite(reward) and np.isfinite(next_obs['agentview_image']).all()
                    record_case['modes'][mode] = dict(state_error=error, image_mean=float(image.mean()),
                        image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                        initial_action=action.tolist(), one_policy_step_pipeline='passed')
                for k in keys:
                    if k != 'agentview_image':
                        assert np.array_equal(raw_snapshots['native'][k], raw_snapshots['external_lighting'][k]), f'Robot input changed: {k}'
                delta = np.abs(raw_snapshots['native']['agentview_image'].astype(np.int16) - raw_snapshots['external_lighting']['agentview_image'].astype(np.int16))
                assert delta.max() > 0, 'Lighting edit did not change actual policy images'
                record_case['rgb_mean_absolute_difference'] = float(delta.mean())
                record_case['rgb_changed_pixel_fraction'] = float(np.any(delta > 0, axis=-1).mean())
                report['cases'].append(record_case)
                baseline.write(folder / 'compatibility_report.json', report)
        report.update(status='compatibility_passed', finished_utc=baseline.now())
        print('EXTERNAL_LIGHTING_COMPATIBILITY_PASSED; final evaluation and task success rates have NOT run.', flush=True)
    except BaseException as e:
        report.update(status='failed', finished_utc=baseline.now(), error=f'{type(e).__name__}: {e}')
        (folder / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    finally:
        if env is not None:
            base = env
            for _ in range(6):
                if callable(getattr(base, 'close', None)):
                    base.close(); break
                base = getattr(base, 'env', None)
                if base is None: break
        baseline.write(folder / 'compatibility_report.json', report)
        collect(folder, project)


if __name__ == '__main__': main()
