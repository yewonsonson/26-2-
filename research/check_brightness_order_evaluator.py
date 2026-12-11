"""Synthetic CPU tests; no actual checkpoint, GPU, robot or measured success."""
import json
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from evaluate_brightness_order import MODES, helper_hashes, make_plan, summarize_order, verify, metadata_snapshot, assert_matching_metadata
from evaluate_brightness_repeats import run_episode
from evaluate_paired_checkpoints import load_initial_cases, sha256_file
import check_brightness_repeats


def main():
    check_brightness_repeats.main()  # Backward compatibility of the reused rollout core.
    # Regression: upstream env creation adds env_name to the first checkpoint's
    # nested metadata in place. This must not alter the saved comparison copy.
    original=dict(env_name='Lift',env_kwargs=dict(control_freq=20,controller_configs=dict(kp=150)))
    checkpoint=dict(env_metadata=copy.deepcopy(original))
    saved=metadata_snapshot(checkpoint)
    checkpoint['env_metadata']['env_kwargs']['env_name']='Lift'
    checkpoint['env_metadata']['env_kwargs']['controller_configs']['runtime_only']=True
    assert saved==original and saved!=checkpoint['env_metadata']
    assert_matching_metadata(metadata_snapshot(dict(env_metadata=copy.deepcopy(original))),saved)
    different=copy.deepcopy(original);different['env_kwargs']['control_freq']=10
    try:assert_matching_metadata(different,saved)
    except AssertionError as error:assert 'env_kwargs.control_freq' in str(error)
    else:raise AssertionError('A real environment difference was ignored')
    models={f'{mode}_seed{seed}':dict(condition=mode,training_seed=seed) for seed in (1,2,3) for mode in MODES}
    cases=[dict(case_id=f'demo_{i}') for i in range(50)]
    plan=make_plan(list(models),cases,3)
    assert len(plan)==2700
    rows=[]
    for item in plan:
        seed=models[item['model']]['training_seed'];limit=(10 if item['factor']==1. else 5)*seed
        success=int(item['case_index']<limit and not(item['case_index']==0 and item['repeat']==2))
        rows.append(dict(**item,success=success,initial_rgb_exact=True))
    summary=summarize_order(rows,models,[c['case_id'] for c in cases],3,'main')
    assert summary['completed_rollouts']==2700
    for mode in MODES:
        assert summary['models'][f'{mode}_seed1']['by_factor']['1.0']['successes_by_repeat']==[10,9,10]
        assert abs(summary['conditions'][mode]['by_factor']['1.0']['mean_success_rate']-59/150)<1e-12
        assert abs(summary['conditions'][mode]['by_factor']['0.8']['sample_sd_across_training_seeds']-.1)<1e-12
    for invalid in (rows[:-1],rows+[rows[0]]):
        try:summarize_order(invalid,models,[c['case_id'] for c in cases],3,'main')
        except AssertionError:pass
        else:raise AssertionError('Missing/duplicate trials accepted')
    with tempfile.TemporaryDirectory(prefix='order_eval_fixture_') as tmp:
        root=Path(tmp);experiment=root/'training_experiment';experiment.mkdir()
        archive=root/'initial.hdf5'
        with h5py.File(archive,'w') as file:
            data=file.create_group('data');data.attrs['env_args']=json.dumps(dict(env_name='Lift'))
            for i in range(50):
                group=data.create_group(f'demo_{i}');group.attrs['model_file']='<mujoco/>'
                group.create_dataset('states',data=np.array([[i*.001,0.]],dtype=np.float64))
        loaded,_=load_initial_cases(archive,50)
        training_manifest=dict(status='audit_passed',configs={})
        model_reference={};records=[]
        for seed in (1,2,3):
            runs=[]
            for mode in MODES:
                folder=experiment/f'{mode}_{seed}';folder.mkdir()
                path=folder/'model_epoch_50.pth';path.write_bytes(f'fake fixture {mode} {seed}'.encode())
                config=experiment/f'{mode}_seed{seed}.json'
                config.write_text(json.dumps(dict(train=dict(seed=seed,num_epochs=50),algo=dict(rnn=dict(enabled=True)),
                                                experiment=dict(epoch_every_n_steps=100,ckpt_path=None,rollout=dict(enabled=False)))))
                training_manifest['configs'][config.name]=sha256_file(config)
                runs.append(dict(mode=mode,checkpoint=str(path),checkpoint_sha256=sha256_file(path),config_sha256=sha256_file(config)))
                model_reference[f'{mode}_seed{seed}']=dict(path=str(path),sha256=sha256_file(path),config_sha256=sha256_file(config))
            records.append(dict(status='completed',training_seed=seed,runs=runs))
        mp=experiment/'manifest.json';mp.write_text(json.dumps(training_manifest))
        for seed,record in enumerate(records,1):
            record['manifest_sha256']=sha256_file(mp)
            (experiment/f'main_seed{seed}_completed.json').write_text(json.dumps(record))
        reference=root/'reference.json'
        reference.write_text(json.dumps(dict(training_experiment=str(experiment),training_manifest_sha256=sha256_file(mp),
                                             initial_archive_sha256=sha256_file(archive),models=model_reference,
                                             cases=[{k:v for k,v in c.items() if k!='initial'} for c in loaded])))
        args=SimpleNamespace(experiment_dir=experiment,reference=reference,initial_states=archive,phase='smoke')
        _,verified,_,small,_,repeats=verify(args)
        assert len(verified)==9 and len(small)==2 and repeats==1
        assert len(make_plan(list(verified),small,repeats))==36
        args.phase='main'
        try:verify(args)
        except AssertionError as e:assert 'smoke phase first' in str(e)
        else:raise AssertionError('Missing smoke gate accepted')
        smoke=root/'fake_smoke';smoke.mkdir()
        (smoke/'run_manifest.json').write_text(json.dumps(dict(status='completed',completed_rollouts=36)))
        (smoke/'episode_results.csv').write_text('synthetic gate fixture, not real rollouts')
        gate=dict(status='completed',phase='smoke',rollouts=36,training_manifest_sha256=sha256_file(mp),
                  reference_sha256=sha256_file(reference),script_sha256=sha256_file(Path(__file__).with_name('evaluate_brightness_order.py')),
                  helpers_sha256=helper_hashes(),checkpoints={k:v['sha256'] for k,v in verified.items()},result_dir=str(smoke),
                  run_manifest_sha256=sha256_file(smoke/'run_manifest.json'),csv_sha256=sha256_file(smoke/'episode_results.csv'))
        (experiment/'evaluation').mkdir()
        (experiment/'evaluation/smoke_passed.json').write_text(json.dumps(gate))
        _,main_models,_,main_cases,_,main_repeats=verify(args)
        assert len(main_cases)==50 and main_repeats==3 and len(make_plan(list(main_models),main_cases,main_repeats))==2700
        args.phase='smoke'
        path=Path(model_reference['darkening_seed3']['path']);path.write_bytes(b'changed')
        try:verify(args)
        except AssertionError as e:assert 'Checkpoint changed' in str(e)
        else:raise AssertionError('Changed checkpoint accepted')
    print('ORDER_EVALUATOR_CPU_CHECK_PASSED')
    print('Regression passed: environment-construction metadata mutation isolated; real saved metadata differences still rejected with field paths.')
    print('Verified legacy rollout checks, 2700 unique planned trials, grouped seed statistics, missing/duplicate rejection, nine-model preflight, 36-trial smoke plan, missing smoke gate and changed-checkpoint rejection.')
    print('NOT tested: actual CUDA, trained model loading, simulator or research success rates.')


if __name__=='__main__':main()
