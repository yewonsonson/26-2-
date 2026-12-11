"""Synthetic checks of input intervention, masking, metrics and immutable reference gates."""
from pathlib import Path
import copy
import json
import tempfile
from types import SimpleNamespace

import numpy as np
import evaluate_sensitivity as e


def rejects(fn):
    try:fn()
    except (AssertionError,FileNotFoundError):return
    raise AssertionError('Invalid input accepted')


def main():
    assert e.common.sha(e.common.__file__)=='819d59de2e17e466a11d4a99a3e547e8742f3937a1d6a0349299729b648d297d'
    raw=dict(agentview_image=np.full((2,10,84,84,3),150,dtype=np.uint8),robot0_eef_pos=np.zeros((2,10,3)))
    raw['agentview_image'].setflags(write=False)
    original=raw['agentview_image'].copy();unchanged=e.transform(raw,1.);dark=e.transform(raw,.8)
    assert np.array_equal(unchanged['agentview_image'],original) and np.all(dark['agentview_image']==120)
    assert dark['robot0_eef_pos'] is raw['robot0_eef_pos'] and np.array_equal(raw['agentview_image'],original)
    rejects(lambda:e.transform(raw,.7))
    # A direction reversal on one of 26 frames has exact gripper SSE 4, total SSE 4.
    ids=np.repeat(['a','b'],13);frames=np.tile(np.arange(13),2)
    target=np.zeros((26,7),dtype=np.float32);target[:,6]=np.where(frames<6,-1,1)
    pred=target.copy();pred[0,6]*=-1
    measured=e.metrics(pred,target,target,ids,frames)
    assert measured['gripper_mse']==4/26 and measured['mse']==4/(26*7)
    assert measured['direction_error_rate']==1/26 and measured['direction_change_from_native_rate']==1/26
    assert measured['phases']['before']['frames']==6 and measured['phases']['transition']['frames']==14 and measured['phases']['after']['frames']==6
    assert e.metrics(target,target,target,ids,frames)['prediction_drift_mse']==0
    rejects(lambda:e.check_reference(pred,target,ids,frames,dict(predictions=target,targets=target,demo_ids=ids,frame_indices=frames)))
    cache={};names=[f'demo_{i}' for i in range(20)]
    lengths=[51]*19+[57]
    for name,length in zip(names,lengths):
        actions=np.zeros((length,7),dtype=np.float32);actions[:,6]=np.where(np.arange(length)<30,-1,1)
        cache[name]=dict(actions=actions,obs=dict(agentview_image=np.full((length,84,84,3),150,dtype=np.uint8),robot0_eef_pos=np.zeros((length,3),dtype=np.float32)))
    windows=e.common.make_windows(names,lengths);target,ids,frames=e.frame_arrays(cache,names)
    native=np.zeros_like(target);native[:,6]=.5
    ref=dict(predictions=native,targets=target,demo_ids=ids,frame_indices=frames)
    model=dict(model_id='noaug_seed1',condition='noaug',seed=1,checkpoint_sha256='fixture-sha')
    calls=[]
    def predict(policy,raw,torch,ObsUtils):
        image=raw['agentview_image'];calls.append(int(image[0,0,0,0,0]))
        p=np.zeros((*image.shape[:2],7),dtype=np.float32)
        p[:,:,6]=np.where(image[:,:,0,0,0]>128,.5,-.5)
        return p
    old_predict=e.common.predict;old_agreement=e.common.agreement;old_reference=e.reference
    e.common.predict=predict;e.common.agreement=lambda *args:0.
    e.reference=lambda *args:(copy.deepcopy(ref),dict(predictions_sha256='frozen-reference'))
    try:
        with tempfile.TemporaryDirectory(prefix='brightness_sensitivity_cpu_') as tmp:
            root=Path(tmp)/'outputs/fixture';root.mkdir(parents=True)
            plan=dict(project=str(Path(tmp)),demos=names,windows=windows,original_common_root='fixture-reference')
            e.common.write(root/'plan.json',plan)
            a=e.evaluate_pair(root,model,1.,plan,cache,None,None,None,None)
            assert np.array_equal(a,native)
            b=e.evaluate_pair(root,model,.8,plan,cache,None,None,None,a)
            assert np.all(b[:,6]==-.5) and calls.count(120)>0
            r,_=e.verify_record(root,model,.8,plan,a)
            assert r['metrics']['real_frames']==1026 and r['metrics']['direction_change_from_native_rate']==1
            assert r['actual_rgb_mean']==120 and r['actual_changed_pixel_fraction']==1
            # Repeat invocation must verify/skip without a single predictor call.
            before=len(calls);e.evaluate_pair(root,model,.8,plan,cache,None,None,None,a);assert len(calls)==before
            file=root/'models/noaug_seed1__b080.json';content=file.read_bytes()
            bad=json.loads(content);bad['factor']=.85;e.common.write(file,bad)
            rejects(lambda:e.verify_record(root,model,.8,plan,a));file.write_bytes(content)
            bad_model=dict(model,checkpoint_sha256='different');rejects(lambda:e.verify_record(root,bad_model,.8,plan,a))
            registry=dict(models=[dict(model,model_id=f'{c}_seed{s}',condition=c,seed=s) for c in e.CONDITIONS for s in [1,2,3]])
            rejects(lambda:e.collect(root,plan,registry))
            # Collector fixture only: synthesize all 60 records, then independently
            # exercise completeness, target/reference checks and final ZIP writing.
            for entry in registry['models']:
                for factor in e.FACTORS:
                    rid=e.record_id(entry,factor);data=root/'predictions'/f'{rid}.npz'
                    pp=native.copy()
                    if factor<=.85:pp[:,6]=-.5
                    with data.open('wb') as f:np.savez_compressed(f,predictions=pp,targets=target,demo_ids=ids,frame_indices=frames)
                    record=dict(status='completed',model_id=entry['model_id'],condition=entry['condition'],seed=entry['seed'],factor=factor,
                        checkpoint_sha256=entry['checkpoint_sha256'],plan_sha256=e.common.sha(root/'plan.json'),
                        predictions_sha256=e.common.sha(data),original_reference_predictions_sha256='frozen-reference',
                        native_reference_max_error=0. if factor==1. else None,batch_vs_rollout_max_abs_error=0.,
                        metrics=e.metrics(pp,target,native,ids,frames))
                    e.common.write(root/'models'/f'{rid}.json',record)
            extra=root/'models/unexpected.json';e.common.write(extra,{})
            rejects(lambda:e.collect(root,plan,registry));extra.unlink()
            e.collect(root,plan,registry)
            assert len(e.common.read(root/'summary.json')['records'])==60
            import zipfile
            with zipfile.ZipFile(Path(tmp)/'outputs/brightness_sensitivity_latest.zip') as z:assert z.testzip() is None
            assert all(np.all(v['obs']['agentview_image']==150) for v in cache.values())
    finally:e.common.predict=old_predict;e.common.agreement=old_agreement;e.reference=old_reference
    print('BRIGHTNESS_SENSITIVITY_CPU_CHECK_PASSED')
    print('Synthetic only: actual altered RGB reached predictor; native identity; unchanged labels/proprio; padding exclusion; phase/sign/drift metrics; strict reference gate; changed-factor/model rejection; resume without inference; incomplete/extra collection rejected; 60-record collection and ZIP verified.')
    print('NOT tested: actual CUDA, model weights, server paths, actual robomimic inference or research performance.')


if __name__=='__main__':main()
