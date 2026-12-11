"""RQ2: freeze 9 epoch-50 policies; 36-rollout smoke then 2700 fixed rollouts.

Rollout body and reset/brightness checks reuse the proven RQ1 protocol.
No training, model selection, videos or outcome-equality gate.
"""
import argparse
import copy
import csv
import json
import random
import zipfile
from datetime import datetime,timezone
from pathlib import Path

import evaluate_brightness_order as engine
import run_brightness_variance_training as training
from evaluate_brightness_repeats import FACTORS,MAX_CHANGED_PIXEL_FRACTION,MAX_RGB_CHANNEL_DIFFERENCE,make_plan,run_episode
from evaluate_paired_checkpoints import load_initial_cases,sha256_file,dispose_environment

CONDITIONS=('sigma002','sigma005','sigma010')
EXPECTED_HELPERS={'evaluate_brightness_repeats.py': '3ad166996627c27adccb62447246875091f8b698d50a5cde930a652c1fc59411', 'evaluate_dark_policies.py': '161e9b03c90e6557c8c301ce78a7850a4cd862859c8b763fcfb5828e90aaf150', 'evaluate_paired_checkpoints.py': '1ff13a84c1aa0f2b77e0966d9643b078dba4dbb0a165e1a5b9968db45d482a17', 'evaluate_brightness_order.py': '1f02feee0e83013b7ada17e78ed2cf939883d31cc80015a1d0e3db6b8bc1b2b6', 'brightness_variance_pilot.py': 'd3792e1003a1a0c58022e0308a87ff6b16ea698bf41dce2dc41a910ea1dffde8', 'run_brightness_variance_training.py': 'c93466b412fdf5c64d16eaf77c8eeb3f9751588eed3c1930b52a21b5fff3f2e9'}
metadata_snapshot=engine.metadata_snapshot
assert_matching_metadata=engine.assert_matching_metadata


def helper_hashes():
    root=Path(__file__).resolve().parent
    actual={**engine.helper_hashes(),**{n:sha256_file(root/n) for n in (
        'evaluate_brightness_order.py','brightness_variance_pilot.py','run_brightness_variance_training.py')}}
    assert actual==EXPECTED_HELPERS, 'Shared evaluator/training helpers differ from the tested package'
    return actual


def summarize_order(rows,models,cases,repeats,phase,condition_names=CONDITIONS):
    result=engine.summarize_order(rows,models,cases,repeats,phase,condition_names)
    result['limits']=['Three training seeds per fixed coefficient distribution; no independent augmentation-data seeds',
                      'Same 50 development initial states repeated, not 150 independent cases',
                      'Constant digital input brightness 1.0/0.8; 0.8 is inside the training support',
                      'Distribution spread changes adjacent-frame variation; no noise/memory mechanism proof',
                      'Use only this evaluation batch for clean/dark and between-condition comparisons']
    return result


def build_reference(root,legacy_path,expected_manifest=training.EXPECTED_MANIFEST):
    root,legacy_path=Path(root).resolve(),Path(legacy_path).resolve()
    m,states=training.preflight(root,expected_manifest=expected_manifest)
    assert all(s['state']=='completed_verified_skip' for s in states), 'Complete all six new models first'
    old=json.loads(legacy_path.read_text(encoding='utf-8'))
    assert str(legacy_path)==m['reference'] and sha256_file(legacy_path)==m['reference_sha256']
    assert old['training_manifest_sha256']==m['parent_manifest_sha256']
    assert len(old['cases'])==50 and len({c['case_id'] for c in old['cases']})==50
    completed=json.loads((root/'main_completed.json').read_text(encoding='utf-8'))
    assert completed['status']=='completed' and completed['manifest_sha256']==sha256_file(root/'manifest.json')
    assert len(completed['runs'])==6
    ref=dict(training_experiment=str(root),training_manifest_sha256=sha256_file(root/'manifest.json'),
             parent_experiment=m['parent_experiment'],parent_manifest_sha256=m['parent_manifest_sha256'],
             legacy_reference=str(legacy_path),legacy_reference_sha256=sha256_file(legacy_path),
             initial_archive_sha256=old['initial_archive_sha256'],cases=old['cases'],runtime=old['runtime'],
             configured_distribution=m['distribution'],empirical_coefficients=m['empirical_coefficients'],
             evaluator_sha256=sha256_file(__file__),helpers_sha256=helper_hashes(),models={})
    for seed in (1,2,3):
        common=None;offset=seed-1
        for condition in CONDITIONS[offset:]+CONDITIONS[:offset]:
            if condition=='sigma005':
                saved=m['middle_models'][str(seed)];frozen=old['models'][f'shuffled_seed{seed}']
                assert saved['checkpoint_sha256']==frozen['sha256'] and saved['checkpoint']==frozen['path']
                assert saved['config_sha256']==frozen['config_sha256']
            else:
                saved=training.verify_run(root,condition,seed)
                assert [r for r in completed['runs'] if r['condition']==condition and r['training_seed']==seed]==[saved]
            config_path=Path(saved['config']).resolve();cfg=json.loads(config_path.read_text(encoding='utf-8'))
            assert sha256_file(config_path)==saved['config_sha256']
            assert sha256_file(saved['checkpoint'])==saved['checkpoint_sha256']
            assert Path(saved['checkpoint']).name=='model_epoch_50.pth'
            assert cfg['train']['seed']==seed and cfg['train']['num_epochs']==50
            assert cfg['experiment']['epoch_every_n_steps']==100 and cfg['experiment']['ckpt_path'] is None
            assert not cfg['experiment']['rollout']['enabled']
            normalized=copy.deepcopy(cfg);normalized['experiment'].pop('name')
            normalized['train'].pop('data');normalized['train'].pop('output_dir')
            if common is None:common=normalized
            else:assert common==normalized, 'Learning settings differ across conditions'
            ref['models'][f'{condition}_seed{seed}']=dict(condition=condition,training_seed=seed,epoch=50,
                path=str(Path(saved['checkpoint']).resolve()),sha256=saved['checkpoint_sha256'],
                config_path=str(config_path),config_sha256=saved['config_sha256'])
    assert len(ref['models'])==9
    return ref


def freeze(root,legacy):
    ref=build_reference(root,legacy);path=Path(root)/'variance_evaluation_reference.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==ref, 'Frozen reference differs; do not overwrite'
    else:path.write_text(json.dumps(ref,indent=2),encoding='utf-8')
    print('VARIANCE_EVALUATION_REFERENCE_FROZEN:',path,flush=True)
    return ref


def validate_result(folder,phase,models):
    folder=Path(folder).resolve();count,repeats=(2,1) if phase=='smoke' else (50,3)
    manifest=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='completed' and manifest['phase']==phase
    expected_count=9*count*2*repeats
    assert manifest['completed_rollouts']==manifest['planned_rollouts']==expected_count
    assert manifest['unique_initial_cases']==count and manifest['repeats']==repeats
    assert {k:v['sha256'] for k,v in manifest['models'].items()}=={k:v['sha256'] for k,v in models.items()}
    with (folder/'episode_results.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    for row in rows:
        for key in ('sequence','repeat','training_seed','success','steps','input_transform_checks','initial_rgb_changed_pixels'):
            row[key]=int(row[key])
        for key in ('factor','state_restore_max_abs_error','initial_rgb_changed_fraction','initial_rgb_max_channel_difference','mean_raw_pixel','mean_policy_input_pixel'):
            row[key]=float(row[key])
        assert row['initial_rgb_exact'] in ('True','False');row['initial_rgb_exact']=row['initial_rgb_exact']=='True'
        assert row['success'] in (0,1) and 1<=row['steps']<=400 and row['input_transform_checks']==row['steps']
        assert row['condition']==models[row['model']]['condition'] and row['training_seed']==models[row['model']]['training_seed']
        assert row['state_restore_max_abs_error']<=1e-10
        assert row['initial_rgb_max_channel_difference']<=MAX_RGB_CHANNEL_DIFFERENCE
        assert row['initial_rgb_changed_fraction']<=MAX_CHANGED_PIXEL_FRACTION
        assert abs(row['mean_policy_input_pixel']-row['mean_raw_pixel']*row['factor'])<=.500001
    assert [r['sequence'] for r in rows]==list(range(1,expected_count+1))
    cases=[c['case_id'] for c in manifest['cases']]
    result=summarize_order(rows,models,cases,repeats,phase)
    assert result==json.loads((folder/'summary.json').read_text(encoding='utf-8')), 'Saved summary differs from raw rows'
    return manifest,result


def verify_gate(root,phase,ref,reference):
    gate_path=Path(root)/'variance_evaluation'/('smoke_passed.json' if phase=='smoke' else 'main_completed.json')
    assert gate_path.is_file(), f'Complete variance {phase} evaluation first'
    gate=json.loads(gate_path.read_text(encoding='utf-8'))
    assert gate['status']=='completed' and gate['phase']==phase and gate['rollouts']==(36 if phase=='smoke' else 2700)
    assert gate['training_manifest_sha256']==ref['training_manifest_sha256'] and gate['reference_sha256']==sha256_file(reference)
    assert gate['script_sha256']==sha256_file(__file__) and gate['helpers_sha256']==helper_hashes()
    assert gate['checkpoints']=={k:v['sha256'] for k,v in ref['models'].items()}
    folder=Path(gate['result_dir'])
    assert gate['run_manifest_sha256']==sha256_file(folder/'run_manifest.json') and gate['csv_sha256']==sha256_file(folder/'episode_results.csv')
    validate_result(folder,phase,ref['models'])
    return gate


def verify(args):
    root=args.experiment_dir.resolve();ref=json.loads(args.reference.read_text(encoding='utf-8'))
    assert ref==build_reference(root,Path(ref['legacy_reference'])), 'Reference/model/helper identities changed'
    assert sha256_file(args.initial_states)==ref['initial_archive_sha256'], 'Initial archive changed'
    count,repeats=(2,1) if args.phase=='smoke' else (50,3)
    cases,meta=load_initial_cases(args.initial_states,count)
    for actual,saved in zip(cases,ref['cases']):
        assert all(actual[k]==saved[k] for k in ('case_id','state_sha256','model_xml_sha256','ep_meta_present'))
    configs={label:json.loads(Path(model['config_path']).read_text(encoding='utf-8')) for label,model in ref['models'].items()}
    gate_dir=root/'variance_evaluation'
    if args.phase=='main':
        assert not (gate_dir/'main_completed.json').exists(), 'Main already completed; collect existing results'
        verify_gate(root,'smoke',ref,args.reference)
    else:assert not (gate_dir/'smoke_passed.json').exists(), 'Smoke already completed; reuse its verified gate'
    return ref,ref['models'],configs,cases,meta,repeats


def collect(root,phase,reference):
    root=Path(root).resolve();reference=Path(reference).resolve();ref=json.loads(reference.read_text(encoding='utf-8'))
    assert ref==build_reference(root,Path(ref['legacy_reference']))
    gate=verify_gate(root,phase,ref,reference);folder=Path(gate['result_dir']).resolve()
    output=Path(f'outputs/brightness_variance_evaluation_{phase}_latest.zip').resolve();output.parent.mkdir(exist_ok=True)
    partial=output.with_suffix('.partial.zip')
    with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.rglob('*')):
            if path.is_file():z.write(path,Path(folder.name)/path.relative_to(folder))
        log=Path('logs')/f'{folder.name}.log'
        if log.is_file():z.write(log,Path(folder.name)/log.name)
        z.write(__file__,'scripts/evaluate_brightness_variance.py')
        for name in helper_hashes():z.write(Path(__file__).with_name(name),f'scripts/{name}')
        z.write(root/'variance_evaluation'/('smoke_passed.json' if phase=='smoke' else 'main_completed.json'),f'{folder.name}/evaluation_completion_gate.json')
    with zipfile.ZipFile(partial) as z:assert z.testzip() is None
    partial.replace(output)
    Path(f'outputs/latest_variance_eval_{phase}.txt').write_text(str(folder)+'\n',encoding='utf-8')
    print('VARIANCE_EVALUATION_RECORDS_READY:',output,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['smoke','main'],required=True)
    parser.add_argument('--reference',type=Path,default=Path('variance_evaluation_reference.json'))
    parser.add_argument('--initial-states',type=Path,default=Path('outputs/baseline_clean_eval_20261102_172658/rollouts.hdf5'))
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    verify_fn=verify
    hash_helpers=helper_hashes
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
                    purpose='Frozen epoch-50 brightness-variance policies; no training',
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
        result=summarize_order(rows,models,[c['case_id'] for c in cases],repeats,args.phase,CONDITIONS)
        (args.output_dir/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        with (args.output_dir/'seed_success_rates.csv').open('x',newline='',encoding='utf-8') as file:
            writer=csv.writer(file);writer.writerow(['condition','training_seed','factor','unique_cases','repeat_success_counts','mean_success_rate','variable_cases'])
            for label,model in models.items():
                for factor,values in result['models'][label]['by_factor'].items():
                    writer.writerow([model['condition'],model['training_seed'],factor,len(cases),json.dumps(values['successes_by_repeat']),values['mean_success_rate'],len(values['cases_with_changing_success'])])
        manifest.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());save()
        gate_dir=args.experiment_dir/'variance_evaluation';gate_dir.mkdir(exist_ok=True)
        gate=dict(status='completed',phase=args.phase,rollouts=len(rows),result_dir=str(args.output_dir.resolve()),
                  training_manifest_sha256=reference['training_manifest_sha256'],reference_sha256=sha256_file(args.reference),
                  script_sha256=sha256_file(__file__),helpers_sha256=hash_helpers(),checkpoints={k:v['sha256'] for k,v in models.items()},
                  run_manifest_sha256=sha256_file(args.output_dir/'run_manifest.json'),csv_sha256=sha256_file(args.output_dir/'episode_results.csv'))
        gate_name='smoke_passed.json' if args.phase=='smoke' else 'main_completed.json'
        (gate_dir/gate_name).write_text(json.dumps(gate,indent=2),encoding='utf-8')
        print(f'VARIANCE_EVALUATION_{args.phase.upper()}_COMPLETED',flush=True)
        for mode,data in result['conditions'].items():
            for factor,values in data['by_factor'].items():
                print(f'{mode} factor={factor}: seed rates={values["seed_mean_success_rates"]}; mean={values["mean_success_rate"]:.1%}; seed SD={values["sample_sd_across_training_seeds"]:.1%}',flush=True)
    except BaseException as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}');save();raise
    finally:
        if env is not None:dispose_environment(env)


if __name__=='__main__':
    import sys
    if '--freeze-only' in sys.argv or '--collect-only' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--freeze-only',action='store_true')
        parser.add_argument('--collect-only',action='store_true')
        parser.add_argument('--experiment-dir',type=Path,required=True)
        parser.add_argument('--legacy-reference',type=Path,default=Path('brightness_order_evaluation_reference.json'))
        parser.add_argument('--reference',type=Path)
        parser.add_argument('--phase',choices=['smoke','main'])
        args=parser.parse_args()
        assert args.freeze_only != args.collect_only
        if args.freeze_only:freeze(args.experiment_dir,args.legacy_reference)
        else:
            assert args.phase and args.reference
            collect(args.experiment_dir,args.phase,args.reference)
    else:main()
