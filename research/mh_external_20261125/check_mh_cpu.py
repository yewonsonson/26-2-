"""Real file audit plus synthetic MH restore/render/policy execution contract tests. No GPU."""
import contextlib
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import prepare_and_probe_mh as e


def rejects(fn):
    try:fn()
    except (AssertionError,FileNotFoundError):return
    raise AssertionError('Invalid input accepted')


def main():
    parent=Path(__file__).resolve().parent.parent
    ph=parent/'analysis/external_lift_data_audit_20261125/lift_ph_raw_v15.hdf5'
    rows=e.audit_dataset(ph)
    assert len(rows)==102 and sum(r['frames'] for r in rows if r['phase']=='main')==7228
    spec=e.common.read(e.HERE/'dataset_spec.json');registry=e.common.read(e.HERE/'model_registry.json')
    assert len(registry['models'])==21 and set(spec['primary_demos']).isdisjoint(spec['probe_demos'])
    meta=e.common.read(e.HERE/'expected_environment_metadata.json')
    class Env:
        steps=0
        def __init__(self):self.state=None
        def observation(self):
            image=np.full((84,84,3),180,dtype=np.uint8);image[:42,:,0]=200
            return dict(agentview_image=image,robot0_eef_pos=self.state[1:4].copy(),
                robot0_eef_quat=np.array([0.,0.,0.,1.]),robot0_gripper_qpos=self.state[8:10].copy())
        def reset_to(self,state):self.state=np.array(state['states'],copy=True);return self.observation()
        def get_state(self):return dict(states=self.state.copy())
        def step(self,action):Env.steps+=1;self.state[0]+=.05;return self.observation(),0.,False,{}
        def is_success(self):return {'task':False}
        def close(self):pass
    class Policy:
        def __init__(self):self.seen=[]
        def start_episode(self):pass
        def __call__(self,ob):
            value=float(ob['agentview_image'].mean());self.seen.append(value)
            return np.array([0.,0.,0.,0.,0.,0.,(value-128)/128],dtype=np.float32)
    def env_factory(ckpt_dict,**kwargs):
        ckpt_dict['env_metadata']['mutated_constructor']=True
        return Env(),None
    def fake_load(model,*args):return Policy(),dict(env_metadata=copy.deepcopy(meta))
    def fake_predict(policy,raw,torch,ObsUtils):
        image=raw['agentview_image'];p=np.zeros((*image.shape[:2],7),dtype=np.float32)
        p[:,:,6]=(image.mean(axis=(-3,-2,-1))-128)/128
        return p
    checkpoint=dict(env_metadata=copy.deepcopy(meta));env=e.make_env(checkpoint,SimpleNamespace(env_from_checkpoint=env_factory))
    assert checkpoint['env_metadata']==meta
    import h5py
    with h5py.File(e.SOURCE,'r') as f:state=e.state_for(f['data'][spec['probe_demos'][0]],0)
    raw,error=e.restore(env,state);assert error==0
    bad=copy.deepcopy(raw);bad['robot0_eef_pos'][0]+=.1
    rejects(lambda:e.compare_observations(bad,raw))
    bad=copy.deepcopy(raw);bad['agentview_image'][0,0,0]+=2
    rejects(lambda:e.compare_observations(bad,raw))
    policy=Policy();native=e.short_rollout(policy,env,state,raw,1.)
    dark=e.short_rollout(policy,env,state,raw,.8)
    assert native['steps']==dark['steps']==5 and native['actual_inputs'][0]['actual_rgb_mean']>dark['actual_inputs'][0]['actual_rgb_mean']
    assert native['actual_inputs'][0]['raw_rgb_mean']==dark['actual_inputs'][0]['raw_rgb_mean']
    fake_torch=SimpleNamespace(inference_mode=contextlib.nullcontext,cuda=SimpleNamespace(empty_cache=lambda:None))
    old_load=e.common.load_policy;old_predict=e.common.predict;old_runtime=e.get_runtime
    e.common.load_policy=fake_load;e.common.predict=fake_predict;e.get_runtime=lambda *args:dict(synthetic_cpu_only=True)
    try:
        with tempfile.TemporaryDirectory(prefix='mh_probe_cpu_') as tmp:
            project=Path(tmp);root=project/'outputs/mh_external_fixture';root.mkdir(parents=True)
            plan=dict(project=str(project),probe_demos=spec['probe_demos'])
            e.common.write(root/'plan.json',plan);e.common.write(root/'registry.json',registry)
            e.probe(root,plan,registry,fake_torch,SimpleNamespace(env_from_checkpoint=env_factory),None)
            report=e.common.read(root/'compatibility_report.json')
            assert report['status']=='passed' and len(report['inference_checks'])==42 and len(report['short_executions'])==12
            assert all(r['steps']==5 and not r['success_flag_after_five_steps'] for r in report['short_executions'])
            assert meta==checkpoint['env_metadata']
            files=list(Path(report['attempt']).glob('*.png'));assert len(files)==8
            calls=Env.steps;e.probe(root,plan,registry,fake_torch,SimpleNamespace(env_from_checkpoint=env_factory),None);assert Env.steps==calls
            bad=copy.deepcopy(report);bad['inference_checks']=bad['inference_checks'][:-1];e.common.write(root/'compatibility_report.json',bad)
            rejects(lambda:e.collect(root,plan));e.common.write(root/'compatibility_report.json',report)
            data=Path(report['attempt'])/report['inference_checks'][0]['prediction_file'];data.write_bytes(data.read_bytes()+b'changed')
            rejects(lambda:e.collect(root,plan))
    finally:e.common.load_policy=old_load;e.common.predict=old_predict;e.get_runtime=old_runtime
    print('MH_EXTERNAL_CPU_CHECK_PASSED')
    print('Real public files: hashes, better-100/7228, disjoint probe demos, PH trajectory/state duplicates and physical metadata checked.')
    print('Synthetic only: native/dark actual inputs, state/observation guards, 42 inference paths, 12 five-step paths, metadata isolation, resume, missing/changed record rejection and ZIP collection.')
    print('NOT tested: actual server PH image file, CUDA checkpoints, actual MH rendering or main performance.')


if __name__=='__main__':main()
