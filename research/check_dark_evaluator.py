"""CPU fake-environment checks only. These are not robot performance results."""
import numpy as np
from evaluate_dark_policies import scale_rgb, make_policy_observation, evaluate_episode, load_reference
from evaluate_paired_checkpoints import array_fingerprint


def main():
    keys=['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','agentview_image']
    class Env:
        def reset_to(self,initial):
            self.state=initial['states'].copy();self.steps=0;return self.obs()
        def obs(self):
            return {'agentview_image':np.full((84,84,3),100+self.steps,dtype=np.uint8),
                    'robot0_eef_pos':np.array([self.state[0],0.,0.]),
                    'robot0_eef_quat':np.array([0.,0.,0.,1.]),'robot0_gripper_qpos':np.zeros(2)}
        def get_state(self):return {'states':self.state.copy()}
        def is_success(self):return {'task':self.state[0]>=.4}
        def step(self,action):
            self.state[0]+=action[0];self.steps+=1
            return self.obs(),float(self.is_success()['task']),False,{}
        def render(self,**kw):return np.full((512,512,3),100+self.steps,dtype=np.uint8)
    class Policy:
        def __init__(self,delta):self.delta=delta;self.seen=[];self.resets=0
        def start_episode(self):self.resets+=1;self.seen=[]
        def __call__(self,ob):
            self.seen.append({k:v.copy() for k,v in ob.items()})
            return np.array([self.delta,0,0,0,0,0,0],dtype=np.float32)
    case={'case_id':'demo_0','initial':{'states':np.zeros(2),'model':'<mujoco/>'}}
    env=Env();raw=env.reset_to(case['initial']);raw_copy={k:v.copy() for k,v in raw.items()}
    for factor in [1.,.8,.1]:
        transformed=make_policy_observation(raw,keys,factor)
        assert np.array_equal(transformed['agentview_image'],scale_rgb(raw['agentview_image'],factor))
        for k in keys:
            assert np.array_equal(raw[k],raw_copy[k])
            if k!='agentview_image':assert np.array_equal(transformed[k],raw[k])
    assert np.array_equal(scale_rgb(raw['agentview_image'],1),raw['agentview_image'])
    assert np.all(scale_rgb(raw['agentview_image'],.8)==80)
    for factor in [0,-1,1.2,float('nan')]:
        try:scale_rgb(raw['agentview_image'],factor)
        except ValueError:pass
        else:raise AssertionError('invalid factor accepted')
    clean={'initial_policy_observation_sha256':array_fingerprint(raw),'success':'1','steps':'2'}
    policy=Policy(.25)
    row,ref,_,previews=evaluate_episode(policy,env,case,keys,.8,5,clean)
    assert row['success']==1 and row['steps']==row['input_transform_checks']==2
    assert policy.resets==1 and np.all(policy.seen[0]['agentview_image']==80)
    assert np.all(policy.seen[1]['agentview_image']==81), 'Brightness not applied at later steps'
    assert np.all(previews['raw']==100) and np.all(previews['input']==80)
    assert row['mean_policy_input_pixel']<row['mean_raw_pixel']
    assert row['raw_initial_observation_sha256']!=row['transformed_initial_observation_sha256']
    clean_policy=Policy(.25)
    row1,_,_,_=evaluate_episode(clean_policy,env,case,keys,1.,5,clean)
    assert row1['raw_initial_observation_sha256']==row1['transformed_initial_observation_sha256']
    row2,_,_,_=evaluate_episode(Policy(0),env,case,keys,.8,5,clean,reference=ref)
    assert row2['success']==0 and row2['steps']==5 and row2['termination']=='horizon'
    captured,_,frames,_=evaluate_episode(Policy(.25),env,case,keys,.8,5,clean,capture=True)
    assert frames[0].shape==(512,1024,3)
    assert np.all(frames[0][:,:512]==100) and np.all(frames[0][:,512:]==80)
    assert len(frames)==2 and captured['success']==1
    try:evaluate_episode(Policy(0),env,case,keys,1.,5,clean)
    except AssertionError as e:assert 'Clean control success differs' in str(e)
    else:raise AssertionError('changed clean outcome accepted')
    wrong={**clean,'initial_policy_observation_sha256':'wrong'}
    try:evaluate_episode(Policy(.25),env,case,keys,.8,5,wrong)
    except AssertionError as e:assert 'Raw initial policy observation differs' in str(e)
    else:raise AssertionError('wrong raw input accepted')
    assert np.array_equal(case['initial']['states'],np.zeros(2))
    print('PASS: every-step actual policy darkening; rounding; factor=1 identity; no source/robot-state mutation; RNN reset; raw-reference rejection; common input checking; success/timeout bookkeeping; clean-control mismatch rejection.')
    print('NOT tested locally: real GPU/checkpoints, MuJoCo, previous raw frame matching, or video encoding. Run server smoke first.')


if __name__=='__main__':main()
