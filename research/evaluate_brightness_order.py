"""Frozen nine-model Lift evaluation; reuse the measured fixed-count rollout core.

Check-only is CPU artifact verification. Smoke is 36 rollouts; main is 2700.
No training, extra renders, videos, best-checkpoint selection, or outcome gating.
"""
import argparse
import copy
import csv
import json
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path

from evaluate_brightness_repeats import (
    FACTORS, MAX_CHANGED_PIXEL_FRACTION, MAX_RGB_CHANNEL_DIFFERENCE,
    make_plan, run_episode, summarize,
)
from evaluate_paired_checkpoints import load_initial_cases, sha256_file, dispose_environment

MODES = ('shuffled', 'brightening', 'darkening')


def metadata_snapshot(checkpoint):
    """EnvUtils may add env_kwargs.env_name IN PLACE during env creation.

    Compare independent snapshots of SAVED metadata, never a live dictionary
    that has already been passed through environment construction.
    """
    return copy.deepcopy(checkpoint['env_metadata'])


def assert_matching_metadata(actual, reference):
    def differences(a, b, prefix=''):
        if isinstance(a, dict) and isinstance(b, dict):
            result=[]
            for key in sorted(set(a)|set(b)):
                path=f'{prefix}.{key}' if prefix else key
                if key not in a or key not in b:
                    result.append(dict(path=path,actual=a.get(key,'<missing>'),reference=b.get(key,'<missing>')))
                else: result.extend(differences(a[key],b[key],path))
            return result
        return [] if a==b else [dict(path=prefix,actual=a,reference=b)]
    assert actual==reference, 'Saved environment metadata differ across new models: '+json.dumps(differences(actual,reference))


def verify(args):
    root = args.experiment_dir.resolve()
    reference = json.loads(args.reference.read_text(encoding='utf-8'))
    assert str(root) == reference['training_experiment'], 'Unexpected training experiment directory'
    manifest_path = root/'manifest.json'
    assert sha256_file(manifest_path) == reference['training_manifest_sha256'], 'Training manifest changed'
    training_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert training_manifest['status'] == 'audit_passed'
    assert sha256_file(args.initial_states) == reference['initial_archive_sha256'], 'Initial archive changed'
    count, repeats = (2, 1) if args.phase == 'smoke' else (50, 3)
    cases, archive_meta = load_initial_cases(args.initial_states, count)
    for case, frozen in zip(cases, reference['cases']):
        for key in ('case_id','state_sha256','model_xml_sha256','ep_meta_present'):
            assert case[key] == frozen[key], f'Archived case changed: {key}'
    models, configs = {}, {}
    for seed in (1, 2, 3):
        record = json.loads((root/f'main_seed{seed}_completed.json').read_text(encoding='utf-8'))
        assert record['status'] == 'completed' and record['training_seed'] == seed
        assert record['manifest_sha256'] == reference['training_manifest_sha256']
        assert len(record['runs']) == 3 and {r['mode'] for r in record['runs']} == set(MODES)
        by_mode = {r['mode']:r for r in record['runs']}
        # Conditions occupy different positions in each training-seed block.
        offset = seed - 1
        for mode in MODES[offset:] + MODES[:offset]:
            label = f'{mode}_seed{seed}'; run = by_mode[mode]; frozen = reference['models'][label]
            path = Path(run['checkpoint']).resolve()
            assert path.is_relative_to(root) and path.name == 'model_epoch_50.pth'
            assert str(path) == frozen['path']
            assert sha256_file(path) == run['checkpoint_sha256'] == frozen['sha256'], f'Checkpoint changed: {label}'
            config_path = root/f'{mode}_seed{seed}.json'
            assert sha256_file(config_path) == run['config_sha256'] == frozen['config_sha256'] == training_manifest['configs'][config_path.name]
            config = json.loads(config_path.read_text(encoding='utf-8'))
            assert config['train']['seed'] == seed and config['train']['num_epochs'] == 50
            assert config['experiment']['epoch_every_n_steps'] == 100
            assert config['experiment']['ckpt_path'] is None and config['algo']['rnn']['enabled']
            assert not config['experiment']['rollout']['enabled']
            models[label] = dict(path=str(path),sha256=frozen['sha256'],condition=mode,training_seed=seed,
                                 epoch=50,config_sha256=frozen['config_sha256'])
            configs[label] = config
    assert len(models) == 9
    if args.phase == 'main':
        assert not (root/'evaluation/main_completed.json').exists(), 'Main evaluation already completed; inspect existing results'
        gate_path = root/'evaluation/smoke_passed.json'
        assert gate_path.is_file(), 'Complete the order evaluation smoke phase first'
        gate = json.loads(gate_path.read_text(encoding='utf-8'))
        assert gate['status'] == 'completed' and gate['phase'] == 'smoke' and gate['rollouts'] == 36
        assert gate['training_manifest_sha256'] == reference['training_manifest_sha256']
        assert gate['reference_sha256'] == sha256_file(args.reference)
        assert gate['script_sha256'] == sha256_file(__file__)
        assert gate['helpers_sha256'] == helper_hashes()
        assert gate['checkpoints'] == {k:v['sha256'] for k,v in models.items()}
        smoke_folder = Path(gate['result_dir'])
        assert sha256_file(smoke_folder/'run_manifest.json') == gate['run_manifest_sha256']
        assert sha256_file(smoke_folder/'episode_results.csv') == gate['csv_sha256']
        smoke_manifest = json.loads((smoke_folder/'run_manifest.json').read_text(encoding='utf-8'))
        assert smoke_manifest['status'] == 'completed' and smoke_manifest['completed_rollouts'] == 36
    return reference, models, configs, cases, archive_meta, repeats


def helper_hashes():
    root = Path(__file__).resolve().parent
    return {name:sha256_file(root/name) for name in (
        'evaluate_brightness_repeats.py','evaluate_dark_policies.py','evaluate_paired_checkpoints.py')}


def summarize_order(rows, models, cases, repeats, phase, condition_names=MODES):
    result = summarize(rows,list(models),cases,repeats)
    result.update(phase=phase,training_seeds=[1,2,3],conditions={},
                  limits=['Three training seeds of one fixed augmentation dataset',
                          'Same development cases repeated, not independent 150-case samples',
                          'Constant input brightness 1.0 / 0.8; 0.8 is in training range',
                          'Order, adjacent variation and task-stage exposure are not independently isolated',
                          'No outcome equality stopping rule or renderer-cause claim'])
    for label, model in models.items():
        result['models'][label].update(condition=model['condition'],training_seed=model['training_seed'])
    for mode in condition_names:
        result['conditions'][mode] = {'by_factor':{}}
        for factor in FACTORS:
            seed_rates = [result['models'][f'{mode}_seed{seed}']['by_factor'][str(factor)]['mean_success_rate'] for seed in (1,2,3)]
            result['conditions'][mode]['by_factor'][str(factor)] = dict(seed_mean_success_rates=seed_rates,
                mean_success_rate=statistics.mean(seed_rates), sample_sd_across_training_seeds=statistics.stdev(seed_rates))
    return result


def main(verifier=None, condition_names=None, helper_hash_fn=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['smoke','main'],required=True)
    parser.add_argument('--reference',type=Path,default=Path('brightness_order_evaluation_reference.json'))
    parser.add_argument('--initial-states',type=Path,default=Path('outputs/baseline_clean_eval_20261102_172658/rollouts.hdf5'))
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    verify_fn=verifier or verify
    hash_helpers=helper_hash_fn or helper_hashes
    reference, models, configs, cases, archive_meta, repeats = verify_fn(args)
    labels = list(models); plan = make_plan(labels,cases,repeats)
    print(json.dumps(dict(status='preflight_passed',phase=args.phase,models=labels,cases=len(cases),
                          repeats=repeats,factors=list(FACTORS),planned_rollouts=len(plan),
                          not_checked='Actual CUDA and simulator execution until rollout phase'),indent=2),flush=True)
    if args.check_only: return
    assert args.output_dir is not None and not args.output_dir.exists(), 'Use a new output directory'
    args.output_dir.mkdir(parents=True,exist_ok=False)
    (args.output_dir/'frozen_reference.json').write_bytes(args.reference.read_bytes())
    (args.output_dir/'training_manifest.json').write_bytes((args.experiment_dir/'manifest.json').read_bytes())
    (args.output_dir/'training_configs.json').write_text(json.dumps(configs,indent=2),encoding='utf-8')
    manifest = dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),phase=args.phase,
                    purpose='Frozen epoch-50 brightness-order policies; no training',
                    training_experiment=str(args.experiment_dir.resolve()),training_manifest_sha256=reference['training_manifest_sha256'],
                    unique_initial_cases=len(cases),repeats=repeats,factors=list(FACTORS),planned_rollouts=len(plan),completed_rollouts=0,
                    horizon=400,runtime_seed=2001,episode_seed_rule='2001 + case_index; identical across models/factors/repeats',
                    model_order='Cyclic rotation of model blocks by repeat; conditions rotated inside seed blocks',
                    factor_order='Alternating by repeat/model/case parity',video_recording=False,extra_env_render_calls=False,
                    stop_rule='Complete fixed plan regardless of measured success; technical errors abort',
                    initial_rgb_tolerance=dict(max_channel_difference=MAX_RGB_CHANNEL_DIFFERENCE,max_changed_pixel_fraction=MAX_CHANGED_PIXEL_FRACTION),
                    initial_reference='First raw observation per case in THIS run; exact robot observations and bounded RGB checks',
                    initial_archive_sha256=reference['initial_archive_sha256'],reference_sha256=sha256_file(args.reference),
                    script_sha256=sha256_file(__file__),helpers_sha256=hash_helpers(),
                    cases=[{k:v for k,v in c.items() if k!='initial'} for c in cases],models=copy.deepcopy(models),plan=plan)
    def save(): (args.output_dir/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    save(); env=None
    try:
        import numpy as np
        import torch
        import robosuite
        import robosuite.macros as macros
        import robomimic.utils.file_utils as FileUtils
        assert torch.cuda.is_available(), 'CUDA unavailable: activate project .venv'
        runtime=dict(torch=str(torch.__version__),numpy=np.__version__,robosuite=robosuite.__version__,
                     gpu=torch.cuda.get_device_name(0),image_convention=macros.IMAGE_CONVENTION,
                     deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cudnn_benchmark=torch.backends.cudnn.benchmark,
                     cudnn_deterministic=torch.backends.cudnn.deterministic,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                     cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
        assert runtime == reference['runtime'], f'Runtime differs from the fixed protocol: {runtime}'
        manifest['runtime']=runtime;save()
        policies={};keys=None;meta_reference=None
        for label, model in models.items():
            policy,checkpoint=FileUtils.policy_from_checkpoint(ckpt_path=model['path'],device=torch.device('cuda:0'),verbose=False)
            config,_=FileUtils.config_from_checkpoint(ckpt_dict=checkpoint)
            assert int(config.train.seed)==model['training_seed']
            assert config.algo.rnn.enabled and not config.algo.rnn.open_loop
            assert not config.algo.gmm.enabled and not config.algo.gaussian.enabled and config.train.frame_stack==1
            assert list(config.observation.modalities.obs.rgb)==['agentview_image']
            current_keys=list(config.observation.modalities.obs.low_dim)+['agentview_image']
            assert current_keys==['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','agentview_image']
            meta=metadata_snapshot(checkpoint)
            assert meta['env_name']==archive_meta['env_name']=='Lift'
            assert meta['env_kwargs']['control_freq']==20
            if env is None:
                env,_=FileUtils.env_from_checkpoint(ckpt_dict=checkpoint,render=False,render_offscreen=True,verbose=False)
                keys=current_keys;meta_reference=copy.deepcopy(meta)
            else:
                assert current_keys==keys, 'Policy observation keys differ across new models'
                assert_matching_metadata(meta,meta_reference)
            policies[label]=policy;manifest['models'][label]['environment_metadata']=meta
            del checkpoint
        save();references={};by_id={c['case_id']:c for c in cases};rows=[]
        with (args.output_dir/'episode_results.csv').open('x',newline='',encoding='utf-8') as file:
            writer=None
            for sequence,item in enumerate(plan,1):
                episode_seed=2001+item['case_index']
                random.seed(episode_seed);np.random.seed(episode_seed);torch.manual_seed(episode_seed)
                with torch.inference_mode():
                    result,snapshot,initial_input=run_episode(policies[item['model']],env,by_id[item['case_id']],keys,item['factor'],400,
                                                             initial_reference=references.get(item['case_id']))
                references.setdefault(item['case_id'],snapshot)
                if item['repeat']==1 and item['case_index']<2:
                    from PIL import Image
                    folder=args.output_dir/'initial_inputs'/item['model'];folder.mkdir(parents=True,exist_ok=True)
                    Image.fromarray(initial_input['agentview_image']).save(folder/f'{item["case_id"]}_factor{item["factor"]}.png')
                row=dict(sequence=sequence,repeat=item['repeat'],model=item['model'],condition=models[item['model']]['condition'],
                         training_seed=models[item['model']]['training_seed'],**result)
                if writer is None: writer=csv.DictWriter(file,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);file.flush();rows.append(row)
                manifest['completed_rollouts']=len(rows)
                if sequence%10==0:save()
                print(f'[{sequence}/{len(plan)}] {item["model"]} repeat={item["repeat"]} factor={item["factor"]} {item["case_id"]} success={row["success"]} steps={row["steps"]}',flush=True)
        result=summarize_order(rows,models,[c['case_id'] for c in cases],repeats,args.phase,condition_names or MODES)
        (args.output_dir/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        with (args.output_dir/'seed_success_rates.csv').open('x',newline='',encoding='utf-8') as file:
            writer=csv.writer(file);writer.writerow(['condition','training_seed','factor','unique_cases','repeat_success_counts','mean_success_rate','variable_cases'])
            for label,model in models.items():
                for factor,values in result['models'][label]['by_factor'].items():
                    writer.writerow([model['condition'],model['training_seed'],factor,len(cases),json.dumps(values['successes_by_repeat']),values['mean_success_rate'],len(values['cases_with_changing_success'])])
        manifest.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());save()
        gate_dir=args.experiment_dir/'evaluation';gate_dir.mkdir(exist_ok=True)
        gate=dict(status='completed',phase=args.phase,rollouts=len(rows),result_dir=str(args.output_dir.resolve()),
                  training_manifest_sha256=reference['training_manifest_sha256'],reference_sha256=sha256_file(args.reference),
                  script_sha256=sha256_file(__file__),helpers_sha256=hash_helpers(),checkpoints={k:v['sha256'] for k,v in models.items()},
                  run_manifest_sha256=sha256_file(args.output_dir/'run_manifest.json'),csv_sha256=sha256_file(args.output_dir/'episode_results.csv'))
        gate_name='smoke_passed.json' if args.phase=='smoke' else 'main_completed.json'
        (gate_dir/gate_name).write_text(json.dumps(gate,indent=2),encoding='utf-8')
        print(f'ORDER_EVALUATION_{args.phase.upper()}_COMPLETED',flush=True)
        for mode,data in result['conditions'].items():
            for factor,values in data['by_factor'].items():
                print(f'{mode} factor={factor}: seed rates={values["seed_mean_success_rates"]}; mean={values["mean_success_rate"]:.1%}; seed SD={values["sample_sd_across_training_seeds"]:.1%}',flush=True)
    except BaseException as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}');save();raise
    finally:
        if env is not None:dispose_environment(env)


if __name__=='__main__':main()
