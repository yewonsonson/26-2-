"""Fixed-count clean/dark evaluation: 3 policies x 10 cases x 2 factors x 3 repeats.

Outcome changes are measured, never used as a stopping rule. Checkpoint/archive
identity, reset state, observation schema and the actual image transform remain
checked. A small predeclared INITIAL RGB tolerance is recorded explicitly; robot
state still has to match exactly across conditions. No training or extra render
calls are performed. Historical success is reference metadata, not the control
used to compute the clean-vs-dark result of THIS experiment.
"""
import argparse
import copy
import csv
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from evaluate_dark_policies import make_policy_observation, verify_artifacts
from evaluate_paired_checkpoints import (
    array_fingerprint, dispose_environment, initial_observations, sha256_file,
)

FACTORS = (1.0, 0.8)
MAX_RGB_CHANNEL_DIFFERENCE = 1
MAX_CHANGED_PIXEL_FRACTION = 0.001


def make_plan(labels, cases, repeats=3):
    """Rotate model blocks and alternate factor order before seeing outcomes."""
    assert labels and cases and repeats > 0
    plan = []
    for repeat_index in range(repeats):
        offset = repeat_index % len(labels)
        model_order = labels[offset:] + labels[:offset]
        for model in model_order:
            model_index = labels.index(model)
            for case_index, case in enumerate(cases):
                order = FACTORS if (repeat_index + model_index + case_index) % 2 == 0 else FACTORS[::-1]
                for factor in order:
                    plan.append({'repeat':repeat_index+1, 'model':model,
                                 'case_id':case['case_id'], 'case_index':case_index,
                                 'factor':factor})
    return plan


def check_initial_observation(actual, reference,
                              max_channel_difference=MAX_RGB_CHANNEL_DIFFERENCE,
                              max_changed_fraction=MAX_CHANGED_PIXEL_FRACTION):
    import numpy as np
    assert actual.keys() == reference.keys(), 'Observation keys changed'
    for key in actual:
        if key != 'agentview_image':
            assert np.array_equal(actual[key], reference[key]), f'Initial robot observation mismatch: {key}'
    a, b = actual['agentview_image'], reference['agentview_image']
    assert a.shape == b.shape == (84,84,3) and a.dtype == b.dtype == np.uint8
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    changed = np.any(diff != 0, axis=-1)
    report = {'initial_rgb_exact':bool(np.array_equal(a,b)),
              'initial_rgb_changed_pixels':int(changed.sum()),
              'initial_rgb_changed_fraction':float(changed.mean()),
              'initial_rgb_max_channel_difference':int(diff.max())}
    assert report['initial_rgb_max_channel_difference'] <= max_channel_difference, (
        f'Initial RGB difference exceeds the predeclared bound: {report}')
    assert report['initial_rgb_changed_fraction'] <= max_changed_fraction, (
        f'Initial RGB difference exceeds the predeclared bound: {report}')
    return report


def run_episode(policy, env, case, keys, factor, horizon, historical=None,
                initial_reference=None, observer=None):
    import numpy as np
    policy.start_episode()
    raw = env.reset_to(copy.deepcopy(case['initial']))
    restored = np.asarray(env.get_state()['states'], dtype=np.float64)
    expected = case['initial']['states']
    assert restored.shape == expected.shape
    error = float(np.max(np.abs(restored-expected)))
    assert np.allclose(restored, expected, rtol=0, atol=1e-10), 'Simulator state restoration mismatch'
    snapshot = initial_observations(raw, keys)
    reference = snapshot if initial_reference is None else initial_reference
    rgb_check = check_initial_observation(snapshot, reference)
    assert not bool(env.is_success()['task']), 'Already successful at reset'
    transformed = make_policy_observation(raw, keys, factor)
    raw_hash = array_fingerprint(snapshot)
    input_hash = array_fingerprint(transformed)
    reward_sum, raw_mean_sum, input_mean_sum = 0., 0., 0.
    success, termination = False, 'horizon'
    start = time.perf_counter()
    for step in range(horizon):
        obs = make_policy_observation(raw, keys, factor)
        # make_policy_observation checks uint8 RGB and exact robot-state copying.
        if factor == 1.0:
            assert np.array_equal(obs['agentview_image'], raw['agentview_image'])
        else:
            expected_image = np.clip(np.rint(raw['agentview_image'].astype(np.float32)*factor),0,255).astype(np.uint8)
            assert np.array_equal(obs['agentview_image'], expected_image)
        raw_mean_sum += float(np.mean(raw['agentview_image']))
        input_mean_sum += float(np.mean(obs['agentview_image']))
        action = np.asarray(policy(ob=obs))
        assert action.shape == (7,) and np.isfinite(action).all(), 'Invalid policy action'
        if observer is not None:
            observer(event='pre_action',step=step,raw=raw,policy_input=obs,action=action)
        raw, reward, done, _ = env.step(action)
        reward_sum += float(reward)
        success = bool(env.is_success()['task'])
        if success or done:
            termination = 'success' if success else 'environment_done'
            break
    if observer is not None:
        observer(event='terminal_observation',step=step+1,raw=raw,
                 policy_input=make_policy_observation(raw,keys,factor),action=None)
    assert math.isfinite(reward_sum)
    steps = step+1
    row = {
        'case_id':case['case_id'], 'factor':factor, 'success':int(success),
        'steps':steps, 'return':reward_sum, 'termination':termination,
        'state_restore_max_abs_error':error, **rgb_check,
        'raw_initial_observation_sha256':raw_hash,
        'transformed_initial_observation_sha256':input_hash,
        'input_transform_checks':steps,
        'mean_raw_pixel':raw_mean_sum/steps, 'mean_policy_input_pixel':input_mean_sum/steps,
        'episode_seconds_excluding_reset':time.perf_counter()-start,
    }
    if historical is not None:
        # Historical outcomes are metadata for the legacy evaluator only.
        row.update(historical_raw_initial_hash_match=raw_hash == historical['initial_policy_observation_sha256'],
                   historical_clean_success=int(historical['success']),
                   historical_clean_outcome_changed=factor == 1.0 and int(success) != int(historical['success']))
    return row, snapshot, transformed


def summarize(rows, labels, case_ids, repeats):
    expected={(r,m,c,f) for r in range(1,repeats+1) for m in labels for c in case_ids for f in FACTORS}
    observed=[(int(x['repeat']),x['model'],x['case_id'],float(x['factor'])) for x in rows]
    assert len(observed)==len(set(observed)), 'Duplicate evaluation records'
    assert set(observed)==expected, 'Missing or unexpected evaluation records; do not report as complete'
    index={key:row for key,row in zip(observed,rows)}
    result={'status':'completed','models':{},'unique_initial_cases':len(case_ids),
            'repeats':repeats,'factors':list(FACTORS),'completed_rollouts':len(rows),
            'interpretation':'Repeated rollouts of the SAME cases and trained models, not new independent cases or training seeds',
            'small_initial_rgb_variation_rows':sum(not bool(x['initial_rgb_exact']) for x in rows),
            'limits':['One training seed; development initial cases',
                      '0.8 pixel brightness is inside the existing augmentation range',
                      'Do not treat repeated runs of a case as independent initial cases',
                      'Root cause of renderer variation is not claimed; no causal attribution from repeat changes',
                      'Clean-vs-dark comparisons use THIS run, not historical clean success']}
    for model in labels:
        per_factor={}
        for factor in FACTORS:
            rep_counts=[sum(int(index[(r,model,c,factor)]['success']) for c in case_ids) for r in range(1,repeats+1)]
            by_case={c:sum(int(index[(r,model,c,factor)]['success']) for r in range(1,repeats+1)) for c in case_ids}
            rates=[n/len(case_ids) for n in rep_counts]
            per_factor[str(factor)]={
                'successes_by_repeat':rep_counts,'success_rates_by_repeat':rates,
                'mean_success_rate':sum(rates)/repeats,
                'min_success_rate':min(rates),'max_success_rate':max(rates),
                'unique_initial_cases':len(case_ids),'total_rollouts':len(case_ids)*repeats,
                'successes_out_of_repeats_by_case':by_case,
                'cases_with_changing_success':[c for c,n in by_case.items() if 0<n<repeats],
            }
        paired=[]
        for r in range(1,repeats+1):
            clean=[int(index[(r,model,c,1.0)]['success']) for c in case_ids]
            dark=[int(index[(r,model,c,.8)]['success']) for c in case_ids]
            paired.append({'repeat':r,'clean_successes':sum(clean),'dark_successes':sum(dark),
                           'dark_minus_clean_percentage_points':100*(sum(dark)-sum(clean))/len(case_ids),
                           'lost_successes':sum(a and not b for a,b in zip(clean,dark)),
                           'gained_successes':sum(not a and b for a,b in zip(clean,dark))})
        result['models'][model]={'by_factor':per_factor,'paired_clean_dark_by_repeat':paired,
                                'mean_dark_minus_clean_percentage_points':sum(x['dark_minus_clean_percentage_points'] for x in paired)/repeats}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',type=Path,default=Path('paired_eval_models.json'))
    p.add_argument('--initial-states',type=Path,default=Path('outputs/baseline_clean_eval_20261102_172658/rollouts.hdf5'))
    p.add_argument('--clean-reference',type=Path,default=Path('outputs/paired_clean_main_20261103_142328'))
    p.add_argument('--models',nargs='+')
    p.add_argument('--trials',type=int,default=10)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=2001)
    p.add_argument('--horizon',type=int,default=400)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    assert args.trials>0 and args.repeats>0 and args.horizon>0
    registry,labels,paths,cases,env_meta,_,old_manifest,old_rows=verify_artifacts(args)
    plan=make_plan(labels,cases,args.repeats)
    if args.check_only:
        print(json.dumps({'status':'preflight_passed','models':labels,'unique_initial_cases':len(cases),
                          'repeats':args.repeats,'factors':list(FACTORS),'planned_rollouts':len(plan),
                          'success_outcome_changes':'recorded, not a failure condition',
                          'initial_rgb_tolerance':{'max_channel_difference':MAX_RGB_CHANNEL_DIFFERENCE,
                                                   'max_changed_pixel_fraction':MAX_CHANGED_PIXEL_FRACTION},
                          'not_checked':'Actual GPU and simulator execution'},indent=2))
        return
    assert args.output_dir is not None and not args.output_dir.exists(), 'Choose a NEW result directory'
    args.output_dir.mkdir(parents=True,exist_ok=False)
    manifest={'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),
              'purpose':'Fixed-count clean/dark repeated development evaluation; no training or root-cause tracing',
              'unique_initial_cases':len(cases),'repeats':args.repeats,'factors':list(FACTORS),
              'planned_rollouts':len(plan),'completed_rollouts':0,'horizon':args.horizon,
              'runtime_seed':args.seed,'episode_seed_rule':'runtime_seed + case_index; same across factors/models/repeats',
              'model_order':'cyclic rotation by repeat','factor_order':'alternates by repeat, model index and case index',
              'video_recording':False,'extra_env_render_calls':False,
              'stop_rule':'Complete predeclared plan; outcome changes never extend or stop it',
              'initial_rgb_tolerance':{'max_channel_difference':MAX_RGB_CHANNEL_DIFFERENCE,
                                       'max_changed_pixel_fraction':MAX_CHANGED_PIXEL_FRACTION},
              'initial_reference':'First raw observation per archived case in THIS run; exact robot obs and bounded RGB comparison thereafter',
              'historical_hash_policy':'Record match/mismatch only; historical image arrays are unavailable',
              'initial_archive_sha256':sha256_file(args.initial_states),
              'registry_sha256':sha256_file(args.registry),
              'script_sha256':sha256_file(__file__),
              'helper_sha256':sha256_file(Path(__file__).with_name('evaluate_paired_checkpoints.py')),
              'brightness_helper_sha256':sha256_file(Path(__file__).with_name('evaluate_dark_policies.py')),
              'cases':[{k:v for k,v in c.items() if k!='initial'} for c in cases],
              'models':{},'plan':plan,
              'protocol_change':'Historical exact RGB hash and historical outcome equality replaced by explicit within-run bounded initial RGB comparison and outcome recording. Physical state and model checks retained.'}
    def save_manifest():
        (args.output_dir/'run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    save_manifest()
    env=None
    try:
        import numpy as np
        import torch
        import robosuite
        import robosuite.macros as macros
        import robomimic.utils.file_utils as FileUtils
        assert torch.cuda.is_available(), 'Activate the project virtual environment'
        assert macros.IMAGE_CONVENTION=='opengl', 'Image convention changed'
        runtime={'torch':str(torch.__version__),'numpy':np.__version__,'robosuite':robosuite.__version__,
                 'gpu':torch.cuda.get_device_name(0),'image_convention':macros.IMAGE_CONVENTION,
                 'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
                 'cudnn_benchmark':torch.backends.cudnn.benchmark,
                 'cudnn_deterministic':torch.backends.cudnn.deterministic,
                 'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                 'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32}
        for key in ['torch','numpy','robosuite','gpu','image_convention']:
            assert runtime[key]==old_manifest['runtime'][key], f'Runtime changed: {key}'
        manifest['runtime']=runtime;save_manifest()
        device=torch.device('cuda:0');policies={};reference_meta=None;keys=None
        for model in labels:
            policy,checkpoint=FileUtils.policy_from_checkpoint(ckpt_path=str(paths[model]),device=device,verbose=False)
            config,_=FileUtils.config_from_checkpoint(ckpt_dict=checkpoint)
            assert config.algo.rnn.enabled and not config.algo.rnn.open_loop
            assert not config.algo.gmm.enabled and not config.algo.gaussian.enabled
            assert config.train.frame_stack==1
            assert list(config.observation.modalities.obs.rgb)==['agentview_image']
            current_keys=list(config.observation.modalities.obs.low_dim)+['agentview_image']
            assert 'object' not in current_keys
            meta=checkpoint['env_metadata']
            assert meta==old_manifest['models'][model]['environment_metadata']
            assert meta['env_name']==env_meta['env_name']=='Lift'
            if env is None:
                env,_=FileUtils.env_from_checkpoint(ckpt_dict=checkpoint,render=False,render_offscreen=True,verbose=False)
                keys=current_keys;reference_meta=copy.deepcopy(meta)
            else:assert current_keys==keys and meta==reference_meta
            policies[model]=policy
            manifest['models'][model]={**registry['models'][model],'sha256':sha256_file(paths[model]),
                                       'training_seed':int(config.train.seed),'environment_metadata':meta}
            del checkpoint
        save_manifest()
        cases_by_id={c['case_id']:c for c in cases};references={};rows=[]
        fieldnames=['sequence','repeat','model','case_id','factor','success','steps','return','termination',
                    'state_restore_max_abs_error','initial_rgb_exact','initial_rgb_changed_pixels',
                    'initial_rgb_changed_fraction','initial_rgb_max_channel_difference',
                    'historical_raw_initial_hash_match','raw_initial_observation_sha256',
                    'transformed_initial_observation_sha256','historical_clean_success',
                    'historical_clean_outcome_changed','input_transform_checks','mean_raw_pixel',
                    'mean_policy_input_pixel','episode_seconds_excluding_reset']
        with (args.output_dir/'episode_results.csv').open('x',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=fieldnames);writer.writeheader()
            for seq,item in enumerate(plan,1):
                episode_seed=args.seed+item['case_index']
                random.seed(episode_seed);np.random.seed(episode_seed);torch.manual_seed(episode_seed)
                model=item['model'];case=cases_by_id[item['case_id']]
                with torch.inference_mode():
                    result,snapshot,initial_input=run_episode(
                        policies[model],env,case,keys,item['factor'],args.horizon,
                        old_rows[(model,item['case_id'])],initial_reference=references.get(item['case_id']))
                references.setdefault(item['case_id'],snapshot)
                # Save native initial inputs after the rollout. No extra render is requested.
                if item['repeat']==1 and item['case_index']<2:
                    from PIL import Image
                    preview=args.output_dir/'initial_inputs'/model;preview.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(initial_input['agentview_image']).save(preview/f'{item["case_id"]}_factor{item["factor"]}.png')
                row={'sequence':seq,'repeat':item['repeat'],'model':model,**result}
                writer.writerow(row);stream.flush();rows.append(row)
                manifest['completed_rollouts']=len(rows);save_manifest()
                print(f'[{seq}/{len(plan)}] repeat={item["repeat"]}/{args.repeats} model={model} factor={item["factor"]} case={item["case_id"]} success={row["success"]} steps={row["steps"]}',flush=True)
        summary=summarize(rows,labels,[c['case_id'] for c in cases],args.repeats)
        (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        manifest['status']='completed';manifest['finished_utc']=datetime.now(timezone.utc).isoformat();save_manifest()
        print('\nFIXED_COUNT_EVALUATION_COMPLETED',flush=True)
        for model,data in summary['models'].items():
            for factor,values in data['by_factor'].items():
                print(f'{model} factor={factor}: success counts {values["successes_by_repeat"]} / {len(cases)} each; mean={values["mean_success_rate"]:.1%}; range={values["min_success_rate"]:.1%}..{values["max_success_rate"]:.1%}',flush=True)
    except Exception as exc:
        manifest['status']='failed';manifest['error']=f'{type(exc).__name__}: {exc}';save_manifest();raise
    finally:
        if env is not None:dispose_environment(env)


if __name__=='__main__':main()
