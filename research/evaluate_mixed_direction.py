"""Freeze and evaluate 3 mixed models against 3 existing shuffled controls.

Uses the same rollout engine. Smoke=24, main=1800; old 2700 results stay intact.
"""
import argparse
import json
import sys
from pathlib import Path

import evaluate_brightness_order as engine
from evaluate_paired_checkpoints import sha256_file,load_initial_cases


def helpers():
    return {**engine.helper_hashes(),'evaluate_mixed_direction.py':sha256_file(__file__)}


def freeze(root,legacy_path):
    root=Path(root).resolve();m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    old=json.loads(Path(legacy_path).read_text(encoding='utf-8'))
    assert m['status']=='audit_passed' and m['condition']=='mixed_direction'
    assert m['parent_manifest_sha256']==old['training_manifest_sha256']
    parent=Path(m['parent_experiment']);assert sha256_file(parent/'manifest.json')==m['parent_manifest_sha256']
    ref=dict(training_experiment=str(root),training_manifest_sha256=sha256_file(root/'manifest.json'),
             parent_experiment=str(parent),parent_manifest_sha256=m['parent_manifest_sha256'],
             initial_archive_sha256=old['initial_archive_sha256'],cases=old['cases'],runtime=old['runtime'],models={})
    for seed in (1,2,3):
        record=json.loads((root/f'main_seed{seed}_completed.json').read_text(encoding='utf-8'))
        assert record['status']=='completed' and record['phase']=='main' and record['training_seed']==seed
        assert record['manifest_sha256']==ref['training_manifest_sha256']
        for mode,ckpt,config_path,ckpt_sha,cfg_sha in (
            ('shuffled',old['models'][f'shuffled_seed{seed}']['path'],str(parent/f'shuffled_seed{seed}.json'),
             old['models'][f'shuffled_seed{seed}']['sha256'],old['models'][f'shuffled_seed{seed}']['config_sha256']),
            ('mixed_direction',record['checkpoint'],record['config'],record['checkpoint_sha256'],record['config_sha256'])):
            assert Path(ckpt).name=='model_epoch_50.pth' and sha256_file(ckpt)==ckpt_sha
            assert sha256_file(config_path)==cfg_sha
            cfg=json.loads(Path(config_path).read_text(encoding='utf-8'))
            assert cfg['train']['seed']==seed and cfg['train']['num_epochs']==50
            assert cfg['experiment']['epoch_every_n_steps']==100 and not cfg['experiment']['rollout']['enabled']
            ref['models'][f'{mode}_seed{seed}']=dict(condition=mode,training_seed=seed,epoch=50,path=ckpt,sha256=ckpt_sha,
                                                 config_path=config_path,config_sha256=cfg_sha)
    path=root/'mixed_evaluation_reference.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==ref,'Frozen evaluation reference changed'
    else:path.write_text(json.dumps(ref,indent=2),encoding='utf-8')
    print('MIXED_EVALUATION_REFERENCE_FROZEN:',path,flush=True)
    return ref


def verify(args):
    root=args.experiment_dir.resolve();ref=json.loads(args.reference.read_text(encoding='utf-8'))
    assert str(root)==ref['training_experiment']
    assert sha256_file(root/'manifest.json')==ref['training_manifest_sha256']
    assert sha256_file(Path(ref['parent_experiment'])/'manifest.json')==ref['parent_manifest_sha256']
    assert sha256_file(args.initial_states)==ref['initial_archive_sha256']
    count,repeats=(2,1) if args.phase=='smoke' else (50,3)
    cases,archive_meta=load_initial_cases(args.initial_states,count)
    for case,saved in zip(cases,ref['cases']):
        assert all(case[k]==saved[k] for k in ('case_id','state_sha256','model_xml_sha256','ep_meta_present'))
    models={};configs={}
    for seed in (1,2,3):
        order=('shuffled','mixed_direction') if seed%2 else ('mixed_direction','shuffled')
        common=None
        for mode in order:
            label=f'{mode}_seed{seed}';model=ref['models'][label]
            assert sha256_file(model['path'])==model['sha256']
            assert sha256_file(model['config_path'])==model['config_sha256']
            config=json.loads(Path(model['config_path']).read_text(encoding='utf-8'))
            assert config['train']['seed']==seed and config['train']['num_epochs']==50
            assert config['experiment']['ckpt_path'] is None
            # Only experiment naming and data/output paths may differ within seed.
            normalized=json.loads(json.dumps(config));normalized['experiment'].pop('name')
            normalized['train'].pop('data');normalized['train'].pop('output_dir')
            if common is None:common=normalized
            else:assert normalized==common,'Learning settings differ between mixed/control'
            models[label]=model;configs[label]=config
    assert len(models)==6
    if args.phase=='main':
        assert not (root/'evaluation/main_completed.json').exists(),'Mixed/control main already completed'
        gate_path=root/'evaluation/smoke_passed.json'
        assert gate_path.is_file(),'Complete mixed/control evaluation smoke first'
        gate=json.loads(gate_path.read_text(encoding='utf-8'))
        assert gate['status']=='completed' and gate['phase']=='smoke' and gate['rollouts']==24
        assert gate['training_manifest_sha256']==ref['training_manifest_sha256']
        assert gate['reference_sha256']==sha256_file(args.reference)
        assert gate['script_sha256']==sha256_file(Path(engine.__file__)) and gate['helpers_sha256']==helpers()
        assert gate['checkpoints']=={k:v['sha256'] for k,v in models.items()}
        folder=Path(gate['result_dir'])
        assert sha256_file(folder/'run_manifest.json')==gate['run_manifest_sha256']
        assert sha256_file(folder/'episode_results.csv')==gate['csv_sha256']
        smoke=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
        assert smoke['status']=='completed' and smoke['completed_rollouts']==24
    return ref,models,configs,cases,archive_meta,repeats


if __name__=='__main__':
    if '--freeze-only' in sys.argv:
        parser=argparse.ArgumentParser()
        parser.add_argument('--freeze-only',action='store_true');parser.add_argument('--experiment-dir',type=Path,required=True)
        parser.add_argument('--legacy-reference',type=Path,default=Path('brightness_order_evaluation_reference.json'))
        args=parser.parse_args();freeze(args.experiment_dir,args.legacy_reference)
    else:
        engine.main(verifier=verify,condition_names=('shuffled','mixed_direction'),helper_hash_fn=helpers)
