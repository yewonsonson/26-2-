"""Synthetic CPU evaluation registry/plan/gate/summary tests; no real rollouts."""
import copy
import csv
import json
import os
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
import brightness_variance_pilot as pilot
import run_brightness_variance_training as training
import evaluate_brightness_variance as ev
from check_brightness_variance_main import fixture,log_text
from evaluate_paired_checkpoints import load_initial_cases,sha256_file


def rejects(fn):
    try:fn()
    except AssertionError:return
    raise AssertionError('Invalid evaluation accepted')


def evaluation_fixture(folder,phase,ref,cases,repeats):
    folder.mkdir()
    models=ref['models'];plan=ev.make_plan(list(models),cases,repeats);rows=[]
    for sequence,p in enumerate(plan,1):
        model=models[p['model']]
        rows.append(dict(sequence=sequence,repeat=p['repeat'],model=p['model'],condition=model['condition'],
            training_seed=model['training_seed'],case_id=p['case_id'],factor=p['factor'],
            success=int(p['case_index']<5 and not(p['repeat']==2 and p['case_index']==0)),steps=1,
            input_transform_checks=1,initial_rgb_exact=True,initial_rgb_changed_pixels=0,
            state_restore_max_abs_error=0.,initial_rgb_changed_fraction=0.,initial_rgb_max_channel_difference=0,
            mean_raw_pixel=100.,mean_policy_input_pixel=100.*p['factor']))
    manifest=dict(status='completed',phase=phase,planned_rollouts=len(plan),completed_rollouts=len(plan),
        unique_initial_cases=len(cases),repeats=repeats,models=models,cases=[{k:v for k,v in c.items() if k!='initial'} for c in cases])
    pilot.write(folder/'run_manifest.json',manifest)
    with (folder/'episode_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=ev.summarize_order(rows,models,[c['case_id'] for c in cases],repeats,phase)
    pilot.write(folder/'summary.json',result)
    return rows


def save_gate(experiment,folder,phase,ref,reference):
    gates=experiment/'variance_evaluation';gates.mkdir(exist_ok=True)
    gate=dict(status='completed',phase=phase,rollouts=36 if phase=='smoke' else 2700,result_dir=str(folder),
        training_manifest_sha256=ref['training_manifest_sha256'],reference_sha256=sha256_file(reference),
        script_sha256=sha256_file(ev.__file__),helpers_sha256=ev.helper_hashes(),
        checkpoints={k:v['sha256'] for k,v in ref['models'].items()},
        run_manifest_sha256=sha256_file(folder/'run_manifest.json'),csv_sha256=sha256_file(folder/'episode_results.csv'))
    pilot.write(gates/('smoke_passed.json' if phase=='smoke' else 'main_completed.json'),gate)


def main():
    ev.helper_hashes()
    original_meta=dict(env_name='Lift',env_kwargs=dict(control_freq=20))
    checkpoint=dict(env_metadata=copy.deepcopy(original_meta));snapshot=ev.metadata_snapshot(checkpoint)
    checkpoint['env_metadata']['env_kwargs']['env_name']='Lift'
    assert snapshot==original_meta
    different=copy.deepcopy(original_meta);different['env_kwargs']['control_freq']=10
    rejects(lambda:ev.assert_matching_metadata(different,snapshot))
    with tempfile.TemporaryDirectory(prefix='variance_eval_cpu_') as tmp:
        root=Path(tmp);experiment=fixture(root)
        m=pilot.read(experiment/'manifest.json');legacy=Path(m['reference']);old=pilot.read(legacy)
        archive=root/'initial.hdf5'
        with h5py.File(archive,'w') as f:
            d=f.create_group('data');d.attrs['env_args']=json.dumps(dict(env_name='Lift'))
            for i in range(50):
                g=d.create_group(f'demo_{i}');g.attrs['model_file']='<mujoco/>'
                g.create_dataset('states',data=np.array([[i*.001,0.]],dtype=np.float64))
        cases,_=load_initial_cases(archive,50)
        old.update(initial_archive_sha256=sha256_file(archive),runtime={},
                   cases=[{k:v for k,v in c.items() if k!='initial'} for c in cases])
        pilot.write(legacy,old);m['reference_sha256']=sha256_file(legacy);pilot.write(experiment/'manifest.json',m)
        manifest_sha=sha256_file(experiment/'manifest.json')
        smoke_records=[]
        for condition in pilot.CONDITIONS:
            path=experiment/f'smoke_{condition}.json';r=pilot.read(path);r['manifest_sha256']=manifest_sha
            pilot.write(path,r);smoke_records.append(r)
        pilot.write(experiment/'smoke_completed.json',dict(status='completed',manifest_sha256=manifest_sha,runs=smoke_records))
        records=[]
        for condition,seed in training.PLAN:
            cfgpath=experiment/f'{condition}_seed{seed}.json';cfg=pilot.read(cfgpath)
            ckpt=Path(cfg['train']['output_dir'])/cfg['experiment']['name']/'timestamp/models/model_epoch_50.pth'
            ckpt.parent.mkdir(parents=True);ckpt.write_bytes(f'CPU FAKE {condition} {seed}'.encode())
            log=experiment/'logs'/f'main_{condition}_seed{seed}.log';log.write_text(log_text(),encoding='utf-8')
            record=dict(status='completed',phase='main',condition=condition,training_seed=seed,updates=5000,
                manifest_sha256=manifest_sha,runner_sha256=sha256_file(training.__file__),pilot_sha256=sha256_file(pilot.__file__),
                config=str(cfgpath),config_sha256=sha256_file(cfgpath),checkpoint=str(ckpt),checkpoint_sha256=sha256_file(ckpt),
                log=str(log),log_sha256=sha256_file(log),final_metrics=training.metrics(log_text()))
            pilot.write(training.marker(experiment,condition,seed),record);records.append(record)
        pilot.write(experiment/'main_completed.json',dict(status='completed',manifest_sha256=manifest_sha,runs=records))
        build=ev.build_reference
        # Only synthetic CPU fixtures bypass the production experiment manifest pin.
        ev.build_reference=lambda r,l:build(r,l,expected_manifest=None)
        previous=Path.cwd()
        try:
            os.chdir(root)
            ref=ev.freeze(experiment,legacy);reference=experiment/'variance_evaluation_reference.json'
            assert ev.freeze(experiment,legacy)==ref
            args=SimpleNamespace(experiment_dir=experiment,reference=reference,initial_states=archive,phase='smoke')
            _,models,_,small,_,repeats=ev.verify(args)
            assert len(models)==9 and len(ev.make_plan(list(models),small,repeats))==36
            args.phase='main';rejects(lambda:ev.verify(args))
            smoke=root/'outputs/fake_smoke';smoke.parent.mkdir()
            evaluation_fixture(smoke,'smoke',ref,cases[:2],1)
            save_gate(experiment,smoke,'smoke',ref,reference)
            ev.validate_result(smoke,'smoke',models)
            _,models,_,full,_,repeats=ev.verify(args)
            plan=ev.make_plan(list(models),full,repeats)
            assert len(plan)==2700 and len({(r['repeat'],r['model'],r['case_id'],r['factor']) for r in plan})==2700
            folder=root/'outputs/fake_main';rows=evaluation_fixture(folder,'main',ref,full,3)
            result=ev.summarize_order(rows,models,[c['case_id'] for c in full],3,'main')
            assert all(len(v['by_factor']['1.0']['seed_mean_success_rates'])==3 for v in result['conditions'].values())
            assert result['models']['sigma002_seed1']['by_factor']['1.0']['successes_by_repeat']==[5,4,5]
            for invalid in (rows[:-1],rows+[rows[0]]):
                rejects(lambda:ev.summarize_order(invalid,models,[c['case_id'] for c in full],3,'main'))
            save_gate(experiment,folder,'main',ref,reference);ev.validate_result(folder,'main',models)
            ev.collect(experiment,'main',reference)
            with zipfile.ZipFile(root/'outputs/brightness_variance_evaluation_main_latest.zip') as z:
                assert z.testzip() is None and any(n.endswith('/episode_results.csv') for n in z.namelist())
                assert not any(n.endswith('.pth') for n in z.namelist())
            csvpath=folder/'episode_results.csv';before=csvpath.read_bytes();csvpath.write_bytes(before+b'changed')
            rejects(lambda:ev.verify_gate(experiment,'main',ref,reference));csvpath.write_bytes(before)
            ckpt=Path(models['sigma010_seed3']['path']);before=ckpt.read_bytes();ckpt.write_bytes(b'changed')
            rejects(lambda:ev.build_reference(experiment,legacy));ckpt.write_bytes(before)
        finally:ev.build_reference=build;os.chdir(previous)
    print('VARIANCE_EVALUATOR_CPU_CHECK_PASSED')
    print('Synthetic only: nine-model identities and configs, fixed 36/2700 plans, strict smoke gate, metadata snapshot regression, seed grouping, changing outcomes retained, incomplete/duplicate/tampered results rejected, full ZIP packaging.')
    print('NOT tested: actual server paths/checkpoints, CUDA, MuJoCo, real policy inference, success rates.')


if __name__=='__main__':main()
