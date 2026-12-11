"""Evaluate frozen Lift checkpoints with constant pixel brightness; no training.

Reuses the archived initial states and verifies them against the completed clean
evaluation. Raw initial policy observations and checkpoint hashes must match.
Brightness is applied to actual policy RGB inputs at EVERY action step. Robot
state, actions and simulator lighting are not modified by the observation wrapper.
"""
import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

from evaluate_paired_checkpoints import (
    array_fingerprint, compare_initial_observations, dispose_environment,
    initial_observations, load_initial_cases, sha256_file,
)


def scale_rgb(image, factor):
    import numpy as np
    if not math.isfinite(factor) or not 0 < factor <= 1:
        raise ValueError("This darkening experiment requires 0 < factor <= 1")
    assert image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8
    return np.clip(np.rint(image.astype(np.float32) * factor), 0, 255).astype(np.uint8)


def make_policy_observation(raw, keys, factor):
    import numpy as np
    obs = {key: np.array(raw[key], copy=True) for key in keys}
    obs['agentview_image'] = scale_rgb(raw['agentview_image'], factor)
    for key in keys:
        if key != 'agentview_image':
            assert np.array_equal(obs[key], raw[key]), 'Robot state was changed'
    return obs


def load_reference(folder):
    folder = Path(folder)
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    manifest = json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
    assert summary['status'] == manifest['status'] == 'completed'
    assert summary['condition'] == 'clean'
    assert summary['source_archive_sha256'] == manifest['initial_state_archive_sha256']
    with (folder/'episode_results.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    by_key = {(r['model'], r['case_id']): r for r in rows}
    assert len(by_key) == len(rows), 'Duplicate rows in clean reference'
    for model, data in summary['models'].items():
        model_rows = [r for r in rows if r['model'] == model]
        assert len(model_rows) == data['trials']
        assert sum(int(r['success']) for r in model_rows) == data['successes']
    return summary, manifest, by_key


def verify_artifacts(args):
    registry_path = args.registry.resolve()
    registry = json.loads(registry_path.read_text(encoding='utf-8'))
    labels = args.models or registry['default_models']
    assert labels and len(set(labels)) == len(labels)
    summary, reference, clean_rows = load_reference(args.clean_reference)
    assert args.seed == reference['runtime_seed'], 'Use the clean reference runtime seed'
    assert args.horizon == reference['horizon'], 'Use the clean reference horizon'
    assert sha256_file(args.initial_states) == reference['initial_state_archive_sha256'], 'Initial archive changed'
    models = {}
    for label in labels:
        entry = registry['models'][label]
        assert entry['role'] == 'primary' and entry['epoch'] == 50, 'This experiment uses primary epoch-50 models'
        p = (registry_path.parent/entry['path']).resolve()
        assert p.is_file(), f'Missing checkpoint: {p}'
        assert sha256_file(p) == reference['models'][label]['sha256'], f'Checkpoint changed: {label}'
        models[label] = p
    cases, env_meta = load_initial_cases(args.initial_states, args.trials)
    old_cases = {c['case_id']: c for c in reference['cases']}
    for case in cases:
        for key in ['state_sha256', 'model_xml_sha256', 'ep_meta_present']:
            assert case[key] == old_cases[case['case_id']][key], 'Archived case differs'
        for label in labels:
            row = clean_rows[(label, case['case_id'])]
            assert float(row['state_restore_max_abs_error']) == 0
    return registry, labels, models, cases, env_meta, summary, reference, clean_rows


def evaluate_episode(policy, env, case, keys, factor, horizon, clean_row,
                     reference=None, capture=False, video_skip=5):
    import numpy as np
    policy.start_episode()
    raw = env.reset_to(copy.deepcopy(case['initial']))
    restored = np.asarray(env.get_state()['states'], dtype=np.float64)
    expected = case['initial']['states']
    assert restored.shape == expected.shape
    error = float(np.max(np.abs(restored-expected)))
    assert np.allclose(restored, expected, atol=1e-10, rtol=0), 'State restoration mismatch'
    snapshot = initial_observations(raw, keys)
    assert array_fingerprint(snapshot) == clean_row['initial_policy_observation_sha256'], (
        'Raw initial policy observation differs from the previous clean evaluation. Stop and inspect; do not disable this check.')
    initial_input = make_policy_observation(raw, keys, factor)
    input_hash = array_fingerprint(initial_input)
    if reference is not None:
        compare_initial_observations(snapshot, reference['raw'])
        compare_initial_observations(initial_input, reference['input'])
    assert not bool(env.is_success()['task']), 'Case already successful before starting'
    previews = {'raw': snapshot['agentview_image'].copy(), 'input': initial_input['agentview_image'].copy()}
    frames = []
    reward_sum, mean_raw_sum, mean_input_sum = 0., 0., 0.
    reason, success = 'horizon', False
    start = time.perf_counter()
    for step in range(horizon):
        obs = make_policy_observation(raw, keys, factor)
        assert np.array_equal(obs['agentview_image'], scale_rgb(raw['agentview_image'], factor))
        mean_raw_sum += float(np.mean(raw['agentview_image']))
        mean_input_sum += float(np.mean(obs['agentview_image']))
        if capture and step % video_skip == 0:
            from PIL import Image
            scene = np.asarray(env.render(mode='rgb_array', height=512, width=512, camera_name='agentview'))
            assert scene.shape == (512,512,3) and scene.dtype == np.uint8
            actual_input = np.asarray(Image.fromarray(obs['agentview_image']).resize((512,512), Image.Resampling.NEAREST))
            # Both panels represent the SAME pre-action state. Right panel is the
            # actual 84x84 policy input, enlarged only for display.
            frames.append(np.concatenate([scene, actual_input], axis=1))
        action = np.asarray(policy(ob=obs))
        assert action.shape == (7,) and np.isfinite(action).all()
        raw, reward, done, _ = env.step(action)
        reward_sum += float(reward)
        success = bool(env.is_success()['task'])
        if success or done:
            reason = 'success' if success else 'environment_done'
            break
    if capture:
        from PIL import Image
        scene = np.asarray(env.render(mode='rgb_array', height=512, width=512, camera_name='agentview'))
        terminal_input = make_policy_observation(raw, keys, factor)['agentview_image']
        enlarged = np.asarray(Image.fromarray(terminal_input).resize((512,512), Image.Resampling.NEAREST))
        frames.append(np.concatenate([scene, enlarged], axis=1))
    count = step+1
    assert math.isfinite(reward_sum)
    if factor == 1.0:
        assert int(success) == int(clean_row['success']), (
            'Clean control success differs from stored reference; stop before dark evaluation')
    row = {
        'case_id': case['case_id'], 'factor': factor, 'success': int(success), 'steps': count,
        'return': reward_sum, 'termination': reason, 'state_restore_max_abs_error': error,
        'raw_initial_observation_sha256': array_fingerprint(snapshot),
        'transformed_initial_observation_sha256': input_hash,
        'reference_clean_success': int(clean_row['success']),
        'reference_clean_steps': int(clean_row['steps']),
        'input_transform_checks': count, 'mean_raw_pixel': mean_raw_sum/count,
        'mean_policy_input_pixel': mean_input_sum/count,
        'episode_seconds_excluding_reset': time.perf_counter()-start,
    }
    return row, {'raw':snapshot, 'input':initial_input}, frames, previews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=Path('paired_eval_models.json'))
    parser.add_argument('--initial-states', type=Path, default=Path('outputs/baseline_clean_eval_20261102_172658/rollouts.hdf5'))
    parser.add_argument('--clean-reference', type=Path, default=Path('outputs/paired_clean_main_20261103_142328'))
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--factor', type=float, default=0.8)
    parser.add_argument('--trials', type=int, default=50)
    parser.add_argument('--seed', type=int, default=2001)
    parser.add_argument('--horizon', type=int, default=400)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--save-videos', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    assert math.isfinite(args.factor) and 0 < args.factor <= 1 and args.horizon > 0 and args.trials > 0
    artifacts = verify_artifacts(args)
    registry, labels, paths, cases, env_meta, old_summary, old_manifest, old_rows = artifacts
    if args.check_only:
        print(json.dumps({'status':'preflight_passed', 'models':labels, 'trials':len(cases),
                          'checks':'checkpoint hashes, initial archive hash, clean reference counts and case identity',
                          'not_checked':'CUDA, real reset/input matching and actual rollouts'}, indent=2))
        return
    assert args.output_dir is not None and not args.output_dir.exists(), 'Choose a NEW output directory'
    args.output_dir.mkdir(parents=True,exist_ok=False)
    manifest = {
        'status':'running', 'purpose':'constant brightness development evaluation; no training',
        'factor':args.factor, 'transformation':'clip(round(raw uint8 RGB * factor), 0, 255)',
        'applied_to':'agentview_image before EVERY policy action; robot state unchanged',
        'trials_per_model':len(cases), 'runtime_seed':args.seed, 'horizon':args.horizon,
        'initial_state_archive':str(args.initial_states.resolve()),
        'initial_state_archive_sha256':sha256_file(args.initial_states),
        'clean_reference':str(args.clean_reference.resolve()),
        'clean_reference_manifest_sha256':sha256_file(args.clean_reference/'run_manifest.json'),
        'clean_reference_csv_sha256':sha256_file(args.clean_reference/'episode_results.csv'),
        'script_sha256':sha256_file(__file__),
        'helper_sha256':sha256_file(Path(__file__).with_name('evaluate_paired_checkpoints.py')),
        'registry_sha256':sha256_file(args.registry), 'models':{},
        'cases':[{k:v for k,v in c.items() if k!='initial'} for c in cases],
        'limits':['One training seed; previously used development initial cases',
                  'Pixel darkening, not physical light simulation',
                  '0.8 is within the existing augmentation range, not unseen-range generalization',
                  'Raw initial observations checked against clean run; archive lacks ep_meta',
                  'Video right panel is the 84x84 policy view enlarged; final frame is terminal observation without another action',
                  'No training or proposed scheduler is run'],
    }
    def save_manifest():
        (args.output_dir/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    save_manifest()
    env = None
    try:
        import numpy as np
        import torch
        import robosuite
        import robosuite.macros as macros
        import robomimic.utils.file_utils as FileUtils
        assert torch.cuda.is_available(), 'Activate the project virtual environment'
        assert macros.IMAGE_CONVENTION == 'opengl', 'Do not change the trained image convention'
        runtime = {'torch':str(torch.__version__),'numpy':np.__version__,
                   'robosuite':robosuite.__version__,'image_convention':macros.IMAGE_CONVENTION,
                   'gpu':torch.cuda.get_device_name(0)}
        for key in ['torch','numpy','robosuite','image_convention','gpu']:
            assert runtime[key] == old_manifest['runtime'][key], f'Runtime differs from clean reference: {key}'
        manifest['runtime']=runtime; save_manifest()
        device=torch.device('cuda:0')
        references={}; all_rows=[]; reference_meta=None; reference_keys=None
        fields=['model','factor','case_id','success','steps','return','termination','state_restore_max_abs_error',
                'raw_initial_observation_sha256','transformed_initial_observation_sha256',
                'reference_clean_success','reference_clean_steps','input_transform_checks',
                'mean_raw_pixel','mean_policy_input_pixel','episode_seconds_excluding_reset','video']
        with (args.output_dir/'episode_results.csv').open('x',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for label in labels:
                policy,checkpoint=FileUtils.policy_from_checkpoint(ckpt_path=str(paths[label]),device=device,verbose=False)
                config,_=FileUtils.config_from_checkpoint(ckpt_dict=checkpoint)
                assert config.algo.rnn.enabled and not config.algo.rnn.open_loop
                assert not config.algo.gmm.enabled and not config.algo.gaussian.enabled
                assert config.train.frame_stack == 1
                assert list(config.observation.modalities.obs.rgb)==['agentview_image']
                keys=list(config.observation.modalities.obs.low_dim)+['agentview_image']
                assert 'object' not in keys
                meta=checkpoint['env_metadata']
                assert meta==old_manifest['models'][label]['environment_metadata']
                assert meta['env_name']==env_meta['env_name']=='Lift'
                if reference_meta is None:
                    reference_meta=copy.deepcopy(meta);reference_keys=keys
                    env,_=FileUtils.env_from_checkpoint(ckpt_dict=checkpoint,render=False,render_offscreen=True,verbose=False)
                else:
                    assert meta==reference_meta and keys==reference_keys
                manifest['models'][label]={**registry['models'][label], 'sha256':sha256_file(paths[label]),
                                          'training_seed':int(config.train.seed),'environment_metadata':meta}
                save_manifest()
                print(f'START {label}: factor={args.factor}, cases={len(cases)}',flush=True)
                for index,case in enumerate(cases):
                    episode_seed=args.seed+index
                    random.seed(episode_seed);np.random.seed(episode_seed);torch.manual_seed(episode_seed)
                    clean_row=old_rows[(label,case['case_id'])]
                    with torch.inference_mode():
                        row,reference,frames,previews=evaluate_episode(
                            policy,env,case,keys,args.factor,args.horizon,clean_row,
                            reference=references.get(case['case_id']),capture=args.save_videos)
                    references.setdefault(case['case_id'],reference)
                    if index<2:
                        from PIL import Image
                        preview_dir=args.output_dir/'input_previews'/label
                        preview_dir.mkdir(parents=True,exist_ok=True)
                        for kind,pixels in previews.items():
                            Image.fromarray(pixels).save(preview_dir/f'{case["case_id"]}_{kind}_84.png')
                    video_path=''
                    if args.save_videos and (index<2 or not row['success']):
                        import imageio
                        from PIL import Image,ImageDraw
                        video_dir=args.output_dir/'videos'/label;video_dir.mkdir(parents=True,exist_ok=True)
                        dest=video_dir/f'{case["case_id"]}_success{row["success"]}.mp4'
                        with imageio.get_writer(str(dest),fps=4) as video:
                            for frame in frames:
                                canvas=Image.new('RGB',(1024,544),'white');canvas.paste(Image.fromarray(frame),(0,32))
                                draw=ImageDraw.Draw(canvas)
                                draw.text((8,6),f'{label}: raw scene (512)',fill='black')
                                draw.text((520,6),f'policy RGB view (84), factor={args.factor}, success={row["success"]}',fill='black')
                                video.append_data(np.asarray(canvas))
                        video_path=str(dest.relative_to(args.output_dir))
                    row={'model':label,**row,'video':video_path}
                    writer.writerow(row);stream.flush();all_rows.append(row)
                    print(f'[{label}] {index+1}/{len(cases)} {case["case_id"]}: success={row["success"]} steps={row["steps"]} raw_input_match=passed factor={args.factor}',flush=True)
                del policy,checkpoint;torch.cuda.empty_cache()
        summary={'status':'completed','factor':args.factor,'trials_per_model':len(cases),
                 'runtime_seed':args.seed,'initial_state_and_input_checks':'passed',
                 'models':{},'limits':manifest['limits']}
        for label in labels:
            rows=[r for r in all_rows if r['model']==label]
            total=len(rows);current=sum(r['success'] for r in rows);clean=sum(r['reference_clean_success'] for r in rows)
            summary['models'][label]={
                'successes':current,'trials':total,'success_rate':current/total,
                'reference_clean_successes_same_cases':clean,'reference_clean_success_rate':clean/total,
                'change_from_clean_percentage_points':100*(current-clean)/total,
                'lost_successes':sum(r['reference_clean_success'] and not r['success'] for r in rows),
                'gained_successes':sum(not r['reference_clean_success'] and r['success'] for r in rows),
                'both_success':sum(r['reference_clean_success'] and r['success'] for r in rows),
                'both_failure':sum(not r['reference_clean_success'] and not r['success'] for r in rows),
                'failed_cases':[r['case_id'] for r in rows if not r['success']],
            }
        (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        manifest['status']='completed';save_manifest()
        print(json.dumps(summary,indent=2),flush=True)
        print('EVALUATION_COMPLETED: no training was performed',flush=True)
    except Exception as exc:
        manifest['status']='failed';manifest['error']=f'{type(exc).__name__}: {exc}';save_manifest();raise
    finally:
        if env is not None:dispose_environment(env)


if __name__=='__main__':
    main()
