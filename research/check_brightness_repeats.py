"""CPU checks for fixed-count evaluation, not research performance measurements."""
import copy
import numpy as np
from evaluate_brightness_repeats import make_plan, check_initial_observation, run_episode, summarize
from evaluate_paired_checkpoints import array_fingerprint


def main():
    keys=['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','agentview_image']
    class Env:
        def __init__(self,jitter=0):self.jitter=jitter
        def reset_to(self,initial):self.state=initial['states'].copy();self.t=0;return self.obs()
        def obs(self):
            pixels=np.full((84,84,3),100+self.t,dtype=np.uint8);pixels[0,0,0]+=self.jitter
            return {'agentview_image':pixels,'robot0_eef_pos':np.array([self.state[0],0.,0.]),
                    'robot0_eef_quat':np.array([0.,0.,0.,1.]),'robot0_gripper_qpos':np.zeros(2)}
        def get_state(self):return {'states':self.state.copy()}
        def is_success(self):return {'task':self.state[0]>=.4}
        def step(self,action):
            self.state[0]+=action[0];self.t+=1
            return self.obs(),float(self.is_success()['task']),False,{}
        def render(self,**kw):raise AssertionError('Measurement must not request an extra render')
    class Policy:
        def __init__(self,delta):self.delta=delta;self.resets=0;self.inputs=[]
        def start_episode(self):self.resets+=1;self.inputs=[]
        def __call__(self,ob):
            self.inputs.append(copy.deepcopy(ob))
            return np.array([self.delta,0,0,0,0,0,0],dtype=np.float32)
    case={'case_id':'demo_0','initial':{'states':np.zeros(2),'model':'<mujoco/>'}}
    env=Env();raw=env.reset_to(case['initial']);before=copy.deepcopy(raw)
    historical={'initial_policy_observation_sha256':array_fingerprint(raw),'success':'1'}
    # A changed clean success is a VALID measured outcome.
    failed,ref,_=run_episode(Policy(0),env,case,keys,1.,5,historical)
    assert failed['success']==0 and failed['historical_clean_outcome_changed']
    assert failed['steps']==5 and failed['termination']=='horizon'
    policy=Policy(.25)
    dark,_,_=run_episode(policy,env,case,keys,.8,5,historical,initial_reference=ref)
    assert dark['success']==1 and dark['steps']==dark['input_transform_checks']==2
    assert policy.resets==1
    assert np.all(policy.inputs[0]['agentview_image']==80) and np.all(policy.inputs[1]['agentview_image']==81)
    assert all(np.array_equal(raw[k],before[k]) for k in raw)
    # New order policies have no historical policy-success reference.
    fresh,_,_=run_episode(Policy(.25),env,case,keys,.8,5,initial_reference=ref)
    assert fresh['success']==1 and fresh['input_transform_checks']==2
    assert not any(key.startswith('historical_') for key in fresh)
    # Tiny RGB changes are measured with fixed bounds, not silently ignored.
    jittered,_,_=run_episode(Policy(.25),Env(1),case,keys,1.,5,historical,initial_reference=ref)
    assert jittered['initial_rgb_changed_pixels']==1 and jittered['initial_rgb_max_channel_difference']==1
    assert not jittered['historical_raw_initial_hash_match']
    try:run_episode(Policy(.25),Env(2),case,keys,1.,5,historical,initial_reference=ref)
    except AssertionError as e:assert 'predeclared bound' in str(e)
    else:raise AssertionError('Large RGB mismatch accepted')
    wrong=copy.deepcopy(ref);wrong['robot0_eef_pos'][0]+=.001
    try:run_episode(Policy(.25),env,case,keys,.8,5,historical,initial_reference=wrong)
    except AssertionError as e:assert 'robot observation mismatch' in str(e)
    else:raise AssertionError('Robot mismatch accepted')
    many=copy.deepcopy(ref);many['agentview_image'][0:2,:,0]+=1
    try:check_initial_observation(many,ref)
    except AssertionError as e:assert 'predeclared bound' in str(e)
    else:raise AssertionError('Excessive changed-pixel fraction accepted')
    class WrongState(Env):
        def get_state(self):return {'states':self.state+.01}
    try:run_episode(Policy(.25),WrongState(),case,keys,1.,5,historical)
    except AssertionError as e:assert 'state restoration mismatch' in str(e)
    else:raise AssertionError('Bad state restoration accepted')
    labels=['baseline50','fixed50','random50'];cases=[{**case,'case_id':f'demo_{i}'} for i in range(10)]
    plan=make_plan(labels,cases,3)
    assert len(plan)==180
    assert len({(x['repeat'],x['model'],x['case_id'],x['factor']) for x in plan})==180
    for r in range(1,4):
        for model in labels:
            subset=[x for x in plan if x['repeat']==r and x['model']==model]
            assert sum(x['factor']==1.0 for x in subset)==10
            assert sum(x['factor']==.8 for x in subset)==10
            assert sum(subset[i]['factor']==1.0 for i in range(0,20,2))==5
    # Deliberate success changes must stay in the result and its denominator.
    rows=[]
    for item in plan:
        success=int(item['factor']==.8 or item['repeat']!=2)
        rows.append({**item,'success':success,'initial_rgb_exact':True})
    s=summarize(rows,labels,[x['case_id'] for x in cases],3)
    assert s['completed_rollouts']==180 and s['unique_initial_cases']==10
    for model in labels:
        a=s['models'][model]
        assert a['by_factor']['1.0']['successes_by_repeat']==[10,0,10]
        assert len(a['by_factor']['1.0']['cases_with_changing_success'])==10
        assert a['by_factor']['0.8']['successes_by_repeat']==[10,10,10]
        assert a['paired_clean_dark_by_repeat'][1]['gained_successes']==10
    for invalid in [rows[:-1],rows+[rows[0]]]:
        try:summarize(invalid,labels,[x['case_id'] for x in cases],3)
        except AssertionError:pass
        else:raise AssertionError('Incomplete or duplicate results accepted')
    print('PASS: 180 predeclared unique runs; balanced factor order; changed successes retained; exact state/robot checks; bounded RGB comparison; actual every-step dark inputs; no extra render calls; repeat/case summaries and incomplete-result rejection.')
    print('NOT tested locally: real GPU, checkpoints, MuJoCo or server file paths. No research performance results produced.')


if __name__=='__main__':main()
