"""Synthetic CPU regression tests for tracing and one mixed-direction dataset."""
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from diagnose_order_failures import KEYS,Trace,diagnostic_record
from evaluate_brightness_repeats import run_episode
from build_brightness_order_datasets import build as build_parent,sha256_file
from build_mixed_direction_dataset import build as build_mixed,assign_directions
from evaluate_mixed_direction import freeze,verify as verify_mixed
from evaluate_mixed_direction import helpers as mixed_helpers
import evaluate_brightness_order as evaluation_engine
from evaluate_brightness_order import summarize_order,make_plan
from evaluate_paired_checkpoints import load_initial_cases
from run_mixed_direction_training import verify_training_log


class Env:
    def __init__(self):
        self.cube_body_id=0;self.sim=SimpleNamespace(data=SimpleNamespace(body_xpos=np.zeros((1,3))))
        self.model=SimpleNamespace(mujoco_arena=SimpleNamespace(table_offset=np.array([0,0,.8])))
    def reset_to(self,initial):self.state=initial['states'].copy();self.t=0;self.geometry();return self.obs()
    def geometry(self):self.sim.data.body_xpos[0]=[0.,0.,.85 if self.state[0]>=.4 else .82]
    def obs(self):return dict(robot0_eef_pos=np.array([self.state[0],0.,.85]),robot0_eef_quat=np.array([0.,0.,0.,1.]),
                             robot0_gripper_qpos=np.zeros(2),agentview_image=np.full((84,84,3),100+self.t,dtype=np.uint8))
    def get_state(self):return dict(states=self.state.copy())
    def is_success(self):return dict(task=self.state[0]>=.4)
    def step(self,action):self.state[0]+=action[0];self.t+=1;self.geometry();return self.obs(),float(self.is_success()['task']),False,{}
    def render(self,**kwargs):raise AssertionError('Extra render forbidden')


class Policy:
    def __init__(self,delta):self.delta=delta;self.inputs=[];self.resets=0
    def start_episode(self):self.inputs=[];self.resets+=1
    def __call__(self,ob):self.inputs.append(copy.deepcopy(ob));return np.array([self.delta,0,0,0,0,0,0],dtype=np.float32)


def main():
    verify_training_log('Train Epoch 1\n{"Loss":0.5}\n',1,False)
    try:verify_training_log('Train Epoch 1\n{"Loss":NaN}\n',1,False)
    except AssertionError:pass
    else:raise AssertionError('NaN loss accepted')
    case=dict(case_id='demo_3',initial=dict(states=np.zeros(2),model='<mujoco/>'))
    with tempfile.TemporaryDirectory(prefix='order_followup_check_') as tmp:
        root=Path(tmp)
        for delta in (0.,.25):
            p1,p2=Policy(delta),Policy(delta);e1,e2=Env(),Env()
            a,_,_=run_episode(p1,e1,case,KEYS,.8,5)
            trace=Trace(e2);b,_,_=run_episode(p2,e2,case,KEYS,.8,5,observer=trace)
            assert a['success']==b['success'] and a['steps']==b['steps']
            assert len(trace.rows)==b['steps']+1 and trace.rows[-1]['event']=='terminal_observation'
            record=diagnostic_record(dict(model='fixture',case_id='demo_3',factor=.8,archive_index=3),b,'fixture_trace',trace.rows)
            assert record['factor']==.8 and record['case_id']=='demo_3' and record['success']==b['success']
            json.dumps(record)
            try:diagnostic_record(dict(case_id='demo_3',factor=1.),b,'fixture_trace',trace.rows)
            except AssertionError:pass
            else:raise AssertionError('Mismatched plan/rollout factor accepted')
            assert p1.resets==p2.resets==1
            assert all(np.array_equal(x['agentview_image'],y['agentview_image']) for x,y in zip(p1.inputs,p2.inputs))
            assert all(list(x)==KEYS and 'object' not in x for x in p2.inputs)
            trace.save(root/f'trace_{delta}')
            with np.load(root/f'trace_{delta}'/'native_observations.npz') as native:
                assert native['images'].shape==(b['steps']+1,84,84,3)
                assert native['terminal'].sum()==1
        source=root/'source.hdf5';rng=np.random.default_rng(77)
        with h5py.File(source,'w') as f:
            data=f.create_group('data');data.attrs['env_args']=json.dumps(dict(env_name='Lift'));total=0
            for index,length in enumerate((36,45,40)):
                g=data.create_group(f'demo_{index}');g.attrs['num_samples']=length;total+=length
                g.create_dataset('actions',data=rng.normal(size=(length,7)).astype(np.float32))
                g.create_dataset('states',data=rng.normal(size=(length,12)))
                g.create_dataset('rewards',data=np.zeros(length));g.create_dataset('dones',data=np.zeros(length))
                obs=g.create_group('obs');obs.create_dataset('agentview_image',data=rng.integers(0,256,(length,84,84,3),dtype=np.uint8),compression='gzip')
                obs.create_dataset('robot0_eef_pos',data=rng.normal(size=(length,3)))
            data.attrs['total']=total;mask=f.create_group('mask')
            mask.create_dataset('train',data=np.array(['demo_0','demo_1'],dtype='S'));mask.create_dataset('valid',data=np.array(['demo_2'],dtype='S'))
        template=Path(__file__).with_name('order_baseline_template.json')
        parent=root/'parent';pm=build_parent(source,template,parent)
        frozen=root/'reference.json';frozen.write_text(json.dumps(dict(training_experiment=str(parent),training_manifest_sha256=sha256_file(parent/'manifest.json'))))
        original={mode:sha256_file(parent/f'{mode}.hdf5') for mode in ('brightening','darkening')}
        mixed=root/'mixed';m=build_mixed(parent,mixed,frozen)
        assert m['status']=='audit_passed' and m['direction_demo_counts']==dict(brightening=3,darkening=3)
        assert m['derived_train_demos']==6 and m['derived_valid_demos']==1
        assert assign_directions(pm['train_mapping'])==assign_directions(pm['train_mapping'])
        for mode in original:assert sha256_file(parent/f'{mode}.hdf5')==original[mode]
        assert abs(m['empirical_coefficients']['mean']-pm['empirical_coefficients']['brightening']['mean'])<1e-6
        smoke=json.loads((mixed/'mixed_smoke.json').read_text())
        assert not smoke['experiment']['validate'] and smoke['train']['hdf5_validation_filter_key'] is None
        runner=Path(__file__).with_name('run_mixed_direction_training.py')
        p=subprocess.run([sys.executable,str(runner),'--experiment-dir',str(mixed),'--phase','smoke','--check-only'],capture_output=True,text=True)
        assert p.returncode==0,p.stderr
        # Freeze six fake final-model identities and check the new evaluation adapter.
        archive=root/'initial_archive.hdf5'
        with h5py.File(archive,'w') as f:
            data=f.create_group('data');data.attrs['env_args']=json.dumps(dict(env_name='Lift'))
            for i in range(50):
                g=data.create_group(f'demo_{i}');g.attrs['model_file']='<mujoco/>';g.create_dataset('states',data=np.array([[i*.001,0.]]))
        initial,_=load_initial_cases(archive,50)
        old=json.loads(frozen.read_text());old.update(initial_archive_sha256=sha256_file(archive),runtime={},
            cases=[{k:v for k,v in c.items() if k!='initial'} for c in initial],models={})
        for seed in (1,2,3):
            old_ckpt=parent/f'fake{seed}'/'model_epoch_50.pth';old_ckpt.parent.mkdir();old_ckpt.write_bytes(f'fake old {seed}'.encode())
            new_ckpt=mixed/f'fake{seed}'/'model_epoch_50.pth';new_ckpt.parent.mkdir();new_ckpt.write_bytes(f'fake new {seed}'.encode())
            cfg=mixed/f'mixed_seed{seed}.json'
            record=dict(status='completed',phase='main',training_seed=seed,manifest_sha256=sha256_file(mixed/'manifest.json'),
                        checkpoint=str(new_ckpt),checkpoint_sha256=sha256_file(new_ckpt),config=str(cfg),config_sha256=sha256_file(cfg))
            (mixed/f'main_seed{seed}_completed.json').write_text(json.dumps(record))
            old['models'][f'shuffled_seed{seed}']=dict(path=str(old_ckpt),sha256=sha256_file(old_ckpt),config_sha256=sha256_file(parent/f'shuffled_seed{seed}.json'))
        frozen.write_text(json.dumps(old));freeze(mixed,frozen)
        args=SimpleNamespace(experiment_dir=mixed,reference=mixed/'mixed_evaluation_reference.json',initial_states=archive,phase='smoke')
        _,models,_,small,_,repeats=verify_mixed(args)
        assert len(models)==6 and len(make_plan(list(models),small,repeats))==24
        args.phase='main'
        try:verify_mixed(args)
        except AssertionError as error:assert 'smoke first' in str(error)
        else:raise AssertionError('Mixed main accepted without real smoke evidence')
        smoke_dir=mixed/'fake_smoke_eval';smoke_dir.mkdir()
        (smoke_dir/'run_manifest.json').write_text(json.dumps(dict(status='completed',completed_rollouts=24)))
        (smoke_dir/'episode_results.csv').write_text('synthetic smoke-gate fixture, not actual rollouts')
        gate=dict(status='completed',phase='smoke',rollouts=24,training_manifest_sha256=sha256_file(mixed/'manifest.json'),
                  reference_sha256=sha256_file(args.reference),script_sha256=sha256_file(Path(evaluation_engine.__file__)),
                  helpers_sha256=mixed_helpers(),checkpoints={k:v['sha256'] for k,v in models.items()},result_dir=str(smoke_dir),
                  run_manifest_sha256=sha256_file(smoke_dir/'run_manifest.json'),csv_sha256=sha256_file(smoke_dir/'episode_results.csv'))
        (mixed/'evaluation').mkdir();(mixed/'evaluation/smoke_passed.json').write_text(json.dumps(gate))
        _,full_models,_,full_cases,_,full_repeats=verify_mixed(args)
        assert len(full_models)==6 and len(full_cases)==50 and full_repeats==3
        plan=make_plan(list(models),[dict(case_id=f'demo_{i}') for i in range(50)],3)
        assert len(plan)==1800
        rows=[dict(**p,success=int('mixed_direction' in p['model']),initial_rgb_exact=True) for p in plan]
        s=summarize_order(rows,models,[f'demo_{i}' for i in range(50)],3,'main',('shuffled','mixed_direction'))
        assert s['conditions']['mixed_direction']['by_factor']['1.0']['mean_success_rate']==1.
        assert s['conditions']['shuffled']['by_factor']['0.8']['mean_success_rate']==0.
        config=mixed/'mixed_smoke.json';config.write_text(config.read_text()+'\n')
        p=subprocess.run([sys.executable,str(runner),'--experiment-dir',str(mixed),'--phase','smoke','--check-only'],capture_output=True,text=True)
        assert p.returncode!=0,'Changed config accepted'
    print('ORDER_FOLLOWUP_CPU_CHECK_PASSED')
    print('Synthetic only: traced/untraced action equality, native frame/terminal record, no extra rendering, copied coefficient pools/pixels/labels/valid, balanced assignments, unchanged parents, smoke config and runner file integrity.')
    print('NOT checked: actual CUDA, Lift geometry APIs on server, real dataset conversion, trained policy loading or performance.')


if __name__=='__main__':main()
