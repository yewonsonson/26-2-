"""Add one bidirectional condition by copying existing ascending/descending replicas.

No coefficient resampling, frame reordering, model training or old-file writes.
Every source demo has at least one ascending and one descending replica.
The extra direction is balanced by source-demo count, not exactly by frame count.
"""
import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

from build_brightness_order_datasets import sha256_file, assert_group_equal


def assign_directions(mapping, seed=3101):
    import numpy as np
    grouped=defaultdict(list)
    for row in mapping:grouped[row['source']].append(row)
    assert len(grouped)%2==0
    rng=np.random.default_rng(seed);sources=list(grouped)
    extras=np.array(['brightening']*(len(sources)//2)+['darkening']*(len(sources)//2),dtype=object)
    rng.shuffle(extras);result=[]
    for source,extra in zip(sources,extras):
        replicas=sorted(grouped[source],key=lambda row:row['replica'])
        assert len(replicas)==3 and {r['replica'] for r in replicas}=={0,1,2}
        directions=np.array(['brightening','darkening',extra],dtype=object);rng.shuffle(directions)
        result.extend(dict(**row,direction=str(direction)) for row,direction in zip(replicas,directions))
    assert Counter(r['direction'] for r in result)==dict(brightening=len(result)//2,darkening=len(result)//2)
    return result


def build(parent_dir,output_dir,reference,assignment_seed=3101):
    import h5py
    import numpy as np
    parent_dir,output_dir,reference=map(Path,(parent_dir,output_dir,reference))
    ref=json.loads(reference.read_text(encoding='utf-8'));mp=parent_dir/'manifest.json'
    assert str(parent_dir.resolve())==ref['training_experiment']
    assert sha256_file(mp)==ref['training_manifest_sha256']
    parent=json.loads(mp.read_text(encoding='utf-8'));assert parent['status']=='audit_passed'
    assert not output_dir.exists(),'Choose a NEW mixed experiment directory'
    paths={mode:Path(parent['outputs'][mode]['path']) for mode in ('brightening','darkening')}
    for mode,path in paths.items():assert sha256_file(path)==parent['outputs'][mode]['sha256'],f'Parent dataset changed: {mode}'
    mapping=assign_directions(parent['train_mapping'],assignment_seed)
    output_dir.mkdir(parents=True,exist_ok=False);dataset=output_dir/'mixed_direction.hdf5'
    manifest=dict(status='building',condition='mixed_direction',parent_experiment=str(parent_dir.resolve()),
                  parent_manifest_sha256=sha256_file(mp),parent_dataset_sha256={k:sha256_file(p) for k,p in paths.items()},
                  builder_sha256=sha256_file(__file__),assignment_seed=assignment_seed,augmentation_seed=parent['augmentation_seed'],
                  distribution=parent['distribution'],train_mapping=mapping,valid_mapping=parent['valid_mapping'],
                  notes=['Same stored coefficient pool per source/replica as original three conditions',
                         'Each source demo has both directions; total replica counts are 50/50',
                         'Direction counts balanced by demos, frame-weighted proportions recorded separately',
                         'Selection is fixed for all training seeds; no new Gaussian draws',
                         'Original images/actions/state files and training manifest remain unchanged'])
    def save():(output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    save()
    with h5py.File(paths['brightening'],'r') as up,h5py.File(paths['darkening'],'r') as down:
        handles=dict(brightening=up,darkening=down)
        assert up['data'].attrs['env_args']==down['data'].attrs['env_args']
        with h5py.File(dataset,'x') as target:
            for k,v in up.attrs.items():target.attrs[k]=v
            target.create_group('data');target.create_group('mask')
            for k,v in up['data'].attrs.items():target['data'].attrs[k]=v
            for key in ('train','valid'):
                assert np.array_equal(up[f'mask/{key}'][:],down[f'mask/{key}'][:])
                target['mask'].create_dataset(key,data=up[f'mask/{key}'][:])
            for item in mapping:
                name=item['derived'];source=handles[item['direction']]
                source.copy(source[f'data/{name}'],target['data'],name=name)
                target[f'data/{name}'].attrs['augmentation_mode']='mixed_direction'
                target[f'data/{name}'].attrs['augmentation_direction']=item['direction']
            for item in parent['valid_mapping']:
                name=item['derived'];up.copy(up[f'data/{name}'],target['data'],name=name)
        coefficients=[];frame_counts=Counter();direction_counts=Counter();abs_change=0.;adjacent_count=0
        with h5py.File(dataset,'r') as target:
            tr=target['mask/train'].asstr()[:].tolist();va=target['mask/valid'].asstr()[:].tolist()
            assert set(tr).isdisjoint(va) and set(tr)|set(va)==set(target['data'])
            assert len(tr)==len(mapping)==parent['derived_train_demos'] and len(va)==parent['derived_valid_demos']
            assert target['data'].attrs['total']==sum(len(target[f'data/{n}/actions']) for n in tr+va)
            for item in mapping:
                name=item['derived'];a=up[f'data/{name}'];b=down[f'data/{name}'];mixed=target[f'data/{name}']
                assert_group_equal(a,b,skip=('obs/agentview_image','brightness_factors'))
                assert_group_equal(handles[item['direction']][f'data/{name}'],mixed)
                factors=mixed['brightness_factors'][:];original=a['brightness_factors'][:]
                assert np.array_equal(np.sort(factors),np.sort(original))
                assert np.all(np.diff(factors)>=0) if item['direction']=='brightening' else np.all(np.diff(factors)<=0)
                coefficients.append(factors);direction_counts[item['direction']]+=1;frame_counts[item['direction']]+=len(factors)
                abs_change+=float(np.abs(np.diff(factors)).astype(np.float64).sum());adjacent_count+=len(factors)-1
            for name in va:
                assert_group_equal(up[f'data/{name}'],target[f'data/{name}'])
                assert_group_equal(down[f'data/{name}'],target[f'data/{name}'])
        values=np.concatenate(coefficients)
        assert abs(float(values.mean())-parent['empirical_coefficients']['brightening']['mean'])<1e-6
        assert abs(float(values.std())-parent['empirical_coefficients']['brightening']['std'])<1e-6
    for mode,path in paths.items():assert sha256_file(path)==manifest['parent_dataset_sha256'][mode]
    assert sha256_file(mp)==manifest['parent_manifest_sha256']
    configs={}
    for seed in (1,2,3):
        path=parent_dir/f'shuffled_seed{seed}.json'
        assert sha256_file(path)==parent['configs'][path.name]
        config=json.loads(path.read_text(encoding='utf-8'))
        assert config['experiment']['validate'] and config['train']['hdf5_validation_filter_key']=='valid'
        assert config['experiment']['ckpt_path'] is None and not config['experiment']['rollout']['enabled']
        config['experiment']['name']=f'{output_dir.name}_mixed_seed{seed}'
        config['train'].update(data=[dict(path=str(dataset.resolve()))],output_dir=str((output_dir/'training').resolve()))
        filename=f'mixed_seed{seed}.json';(output_dir/filename).write_text(json.dumps(config,indent=2),encoding='utf-8')
        configs[filename]=sha256_file(output_dir/filename)
        if seed==1:
            smoke=copy.deepcopy(config)
            smoke['experiment'].update(name=f'{output_dir.name}_SMOKE',validate=False,epoch_every_n_steps=10)
            smoke['experiment']['save'].update(every_n_epochs=1,epochs=[1])
            smoke['train'].update(num_epochs=1,hdf5_validation_filter_key=None,output_dir=str((output_dir/'smoke_training').resolve()))
            (output_dir/'mixed_smoke.json').write_text(json.dumps(smoke,indent=2),encoding='utf-8')
            configs['mixed_smoke.json']=sha256_file(output_dir/'mixed_smoke.json')
    manifest.update(status='audit_passed',source_train_demos=parent['source_train_demos'],source_valid_demos=parent['source_valid_demos'],
                    derived_train_demos=len(mapping),derived_valid_demos=len(parent['valid_mapping']),
                    direction_demo_counts=dict(direction_counts),direction_frame_counts=dict(frame_counts),
                    empirical_coefficients=dict(mean=float(values.mean()),std=float(values.std()),min=float(values.min()),max=float(values.max()),count=len(values)),
                    mean_abs_coefficient_step=abs_change/adjacent_count,dataset=dict(path=str(dataset.resolve()),sha256=sha256_file(dataset)),configs=configs)
    save()
    print(json.dumps({k:manifest[k] for k in ('status','derived_train_demos','derived_valid_demos','direction_demo_counts','direction_frame_counts','empirical_coefficients','mean_abs_coefficient_step')},indent=2))
    print('MIXED_DIRECTION_DATA_AUDIT_PASSED; training NOT started.',flush=True)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-dir',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path('brightness_order_evaluation_reference.json'))
    parser.add_argument('--assignment-seed',type=int,default=3101)
    args=parser.parse_args();build(args.parent_dir,args.output_dir,args.reference,args.assignment_seed)
