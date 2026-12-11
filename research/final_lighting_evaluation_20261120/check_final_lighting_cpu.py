"""Synthetic checks of pairing, state/image guards, pause/resume and completeness. No real rollouts."""
import contextlib
import copy
import json
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace

import evaluate_final_lighting as evaluator


def rejects(fn):
    try:fn()
    except (AssertionError,FileNotFoundError):return
    raise AssertionError('Invalid input accepted')


def main():
    import h5py
    import numpy as np
    common=evaluator.common
    registry=common.read(Path(__file__).parent/'model_registry.json')
    assert common.sha(common.__file__)=='819d59de2e17e466a11d4a99a3e547e8742f3937a1d6a0349299729b648d297d'
    a=np.array([0.,1.,2.]);b=a.copy();b[0]=99
    assert evaluator.physical_duplicate(a,b)
    b[1]+=.1;assert not evaluator.physical_duplicate(a,b)
    keys=['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','agentview_image']
    def obs():return dict(robot0_eef_pos=np.zeros(3),robot0_eef_quat=np.array([0.,0.,0.,1.]),
                          robot0_gripper_qpos=np.zeros(2),agentview_image=np.zeros((84,84,3),dtype=np.uint8))
    reference=obs();actual=copy.deepcopy(reference);actual['agentview_image'][0,0,0]=1
    assert evaluator.compare_obs(actual,reference)['rgb_max_channel_difference']==1
    actual['agentview_image'][0,0,0]=2;rejects(lambda:evaluator.compare_obs(actual,reference))
    actual=copy.deepcopy(reference);actual['robot0_eef_pos'][0]=1e-5
    rejects(lambda:evaluator.compare_obs(actual,reference))
    smoke_cases=[dict(case_id=f'smoke_{i:03d}',index=i) for i in range(2)]
    main_cases=[dict(case_id=f'main_{i:03d}',index=i+2) for i in range(50)]
    smoke=evaluator.make_trials(registry['models'],smoke_cases,'smoke')
    main=evaluator.make_trials(registry['models'],main_cases,'main')
    assert len(smoke)==12 and len(main)==2100
    assert not {r['case_id'] for r in smoke}&{r['case_id'] for r in main}
    for model in registry['models']:
        rows=[r for r in main if r['model_id']==model['model_id']]
        assert len(rows)==100 and len({r['case_id'] for r in rows})==50
        assert all(sum(r['lighting']==mode for r in rows)==50 for mode in evaluator.CONDITIONS)
        assert sum(rows[i]['lighting']=='native' for i in range(0,100,2))==25
    class Policy:
        def __init__(self,name):self.name=name
        def start_episode(self):pass
        def __call__(self,ob):return np.array([0. if self.name=='darkening_seed1' else 1.,0,0,0,0,0,0])
    class Env:
        total_steps=0
        pause_once=False
        def __init__(self):self.steps=0;self.state=None;self.success=False
        def reset_to(self,state):self.steps=0;self.success=False;self.state=state['states'].copy();return obs()
        def get_state(self):return dict(states=self.state.copy())
        def is_success(self):return {'task':self.success}
        def step(self,action):
            self.steps+=1;Env.total_steps+=1
            self.success=self.steps>=3 and action[0]>0
            if Env.pause_once:
                Env.pause_once=False;evaluator.signal_stop(None,None)
            return obs(),0.,False,{}
        def close(self):pass
    def env_from_checkpoint(ckpt_dict,**kwargs):
        ckpt_dict['env_metadata']['mutated_in_constructor']=True
        return Env(),None
    fake_torch=SimpleNamespace(inference_mode=contextlib.nullcontext,manual_seed=lambda n:None,
                               cuda=SimpleNamespace(empty_cache=lambda:None))
    with tempfile.TemporaryDirectory(prefix='final_lighting_cpu_') as tmp:
        project=Path(tmp);root=project/'outputs/final_lighting_eval_fixture';root.mkdir(parents=True)
        common.write(root/'registry.json',registry)
        meta=dict(env_name='Lift')
        plan=dict(status='frozen_before_performance',project=str(project),environment_metadata=meta,
                  runtime={'test':'CPU_ONLY'},trial_plan=dict(smoke=smoke,main=main))
        common.write(root/'plan.json',plan)
        with h5py.File(root/'cases.hdf5','w') as f:
            for group,cc in [('smoke',smoke_cases),('main',main_cases)]:
                dest=f.create_group(group)
                for c in cc:
                    g=dest.create_group(c['case_id']);g.create_dataset('state',data=np.array([0.,float(c['index']),1.]))
                    g.attrs.update(index=c['index'],native_model_xml='<mujoco/>',external_model_xml='<mujoco/>',ep_meta='{}',lighting_seed=100+c['index'])
                    observed=g.create_group('observations')
                    for mode in evaluator.CONDITIONS:
                        subgroup=observed.create_group(mode)
                        for k,v in obs().items():subgroup.create_dataset(k,data=v)
        assert len(evaluator.read_cases(root/'cases.hdf5','main'))==50
        rejects(lambda:evaluator.require_smoke(root,plan,registry))
        old_runtime=evaluator.get_runtime;old_load=common.load_policy
        evaluator.get_runtime=lambda *args:dict(test='CPU_ONLY')
        common.load_policy=lambda m,*args:(Policy(m['model_id']),dict(env_metadata=copy.deepcopy(meta)))
        old_handler=signal.getsignal(signal.SIGINT)
        try:
            Env.pause_once=True
            evaluator.run(root,'smoke',plan,registry,fake_torch,SimpleNamespace(env_from_checkpoint=env_from_checkpoint),None)
            assert len(evaluator.records(root,'smoke',plan,registry,False))==1
            assert common.read(root/'smoke_progress.json')['status']=='paused'
            evaluator.run(root,'smoke',plan,registry,fake_torch,SimpleNamespace(env_from_checkpoint=env_from_checkpoint),None)
            gate=evaluator.require_smoke(root,plan,registry)
            assert len(gate['trial_records'])==12 and sum(r['success']==0 for r in gate['trial_records'])==4
            steps=Env.total_steps
            evaluator.run(root,'smoke',plan,registry,fake_torch,SimpleNamespace(env_from_checkpoint=env_from_checkpoint),None)
            assert Env.total_steps==steps
            assert meta=={'env_name':'Lift'}, 'Environment-construction mutation escaped deepcopy'
        finally:
            evaluator.get_runtime=old_runtime;common.load_policy=old_load;signal.signal(signal.SIGINT,old_handler)
        model_map={m['model_id']:m for m in registry['models']};plan_hash=common.sha(root/'plan.json')
        directory=root/'trials/main';directory.mkdir()
        for t in main:
            r=dict(t,status='completed',plan_sha256=plan_hash,checkpoint_sha256=model_map[t['model_id']]['checkpoint_sha256'],
                success=0,steps=400,termination='horizon',state_restore_max_abs_error=0.,
                initial_checks=dict(robot_max_abs_error=0.,rgb_max_channel_difference=0,rgb_changed_pixel_fraction=0.))
            common.write(directory/f'{t["trial_id"]}.json',r)
        rows=evaluator.records(root,'main',plan,registry)
        assert len(rows)==2100
        first=directory/f'{main[0]["trial_id"]}.json';original=first.read_bytes();first.unlink()
        rejects(lambda:evaluator.collect(root,plan,registry));first.write_bytes(original)
        bad=json.loads(original);bad['checkpoint_sha256']='wrong';common.write(first,bad)
        rejects(lambda:evaluator.records(root,'main',plan,registry));first.write_bytes(original)
        extra=directory/'unexpected.json';common.write(extra,json.loads(original))
        rejects(lambda:evaluator.records(root,'main',plan,registry));extra.unlink()
        evaluator.collect(root,plan,registry)
        summary=common.read(root/'summary.json')
        assert len(summary['models'])==42 and len(summary['conditions'])==14
        assert all(r['mean_success_rate']==0 for r in summary['conditions'])
    print('FINAL_LIGHTING_CPU_CHECK_PASSED')
    print('Synthetic only: 12/2100 unique trials, paired/balanced lighting order, disjoint states, state/RGB guards, failures retained, pause/resume without replay, metadata deepcopy, strict completeness and unchanged-model checks.')
    print('NOT tested: server paths, actual fresh-state generation, CUDA models, renderer, real rollouts or research success rates.')


if __name__=='__main__':main()
