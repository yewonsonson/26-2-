"""Bounded numerical diagnostic for the first common-validation policy.

Never edits the frozen plan, model, smoke gate or evaluation implementation.
No task rollouts, training or primary MSE is produced.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
from datetime import datetime
import zipfile


def compare(a,b):
    import numpy as np
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    difference=np.abs(a.astype(np.float64)-b.astype(np.float64))
    return dict(max_abs=float(difference.max()),mean_abs=float(difference.mean()),
                worst_index=[int(v) for v in np.unravel_index(np.argmax(difference),difference.shape)])


def flags(torch):
    return dict(matmul_precision=torch.get_float32_matmul_precision(),
                matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
                cudnn_benchmark=bool(torch.backends.cudnn.benchmark))


def sequential(policy,raw,torch):
    import numpy as np
    batches=[]
    with torch.inference_mode():
        for b in range(len(next(iter(raw.values())))):
            policy.start_episode()
            batches.append(np.stack([policy(ob={k:v[b,t] for k,v in raw.items()}) for t in range(10)]))
    return np.stack(batches)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path.cwd());a=p.parse_args();project=a.project.resolve()
    assert Path(sys.prefix).resolve()==project/'.venv', 'Activate project .venv'
    sys.path.insert(0,str(project/'common_validation_20261120'))
    import evaluate_common_validation as evaluator
    root=Path((project/evaluator.POINTER).read_text(encoding='utf-8').strip()).resolve()
    assert root.parent==project/'outputs' and root.name.startswith('common_validation_')
    out=project/'outputs'/f'common_mse_diagnostic_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',purpose='Numerical compatibility diagnosis only; no main validation or task success evaluation',
                plan_sha256=evaluator.sha(root/'plan.json'),modes={},not_checked=['all 21 policies','main MSE','task success rates'])
    torch=None;original=None
    try:
        plan,registry,cache=evaluator.preflight(root)
        assert not (root/'smoke_completed.json').exists(), 'This diagnostic is for an unfinished smoke'
        assert not (root/'summary.json').exists() and not list((root/'models').glob('*.json')), 'Main evaluation already has records'
        import numpy as np
        import torch
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.obs_utils as ObsUtils
        assert torch.cuda.is_available()
        original=flags(torch)
        torch.manual_seed(20261120)
        model=registry['models'][0]
        assert model['model_id']=='noaug_seed1'
        selected=[next(w for w in plan['windows'] if w['demo']==n) for n in plan['demos'][:2]]
        raw,_,lengths=evaluator.window_arrays(cache,selected)
        assert lengths==[10,10]
        policy,ckpt=evaluator.load_policy(model,torch,FileUtils)
        report.update(model_id=model['model_id'],checkpoint_sha256=model['checkpoint_sha256'],selected_windows=selected,
                      original_flags=original,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
                      original_tolerance=evaluator.AGREEMENT_TOLERANCE)
        # Compare actual tensors immediately before the network, independently of
        # convolution/LSTM execution. No hidden-state update happens in this check.
        tensors={k:torch.as_tensor(v,device=policy.policy.device).float() for k,v in raw.items()}
        manual=ObsUtils.process_obs_dict(tensors)
        preprocessing={k:0. for k in raw}
        with torch.inference_mode():
            for b in range(2):
                for t in range(10):
                    official=policy._prepare_observation({k:v[b,t] for k,v in raw.items()})
                    for k in raw:
                        expected=manual[k][b:b+1,t]
                        assert official[k].shape==expected.shape and official[k].dtype==expected.dtype
                        delta=float(torch.max(torch.abs(official[k]-expected)).item())
                        preprocessing[k]=max(preprocessing[k],delta)
        report['preprocessing_max_abs_by_key']=preprocessing
        assert all(v==0. for v in preprocessing.values()), 'Input preprocessing genuinely differs; do not change tolerance'
        for mode in ('original_settings','strict_fp32'):
            if mode=='strict_fp32':
                torch.set_float32_matmul_precision('highest')
                torch.backends.cuda.matmul.allow_tf32=False
                torch.backends.cudnn.allow_tf32=False
                torch.backends.cudnn.benchmark=False
            first=sequential(policy,raw,torch)
            repeated=sequential(policy,raw,torch)
            batch2=evaluator.predict(policy,raw,torch,ObsUtils)
            chunks=np.concatenate([evaluator.predict(policy,{k:v[b:b+1] for k,v in raw.items()},torch,ObsUtils) for b in range(2)],axis=0)
            measurements=dict(flags=flags(torch),sequential_repeat=compare(first,repeated),
                              batch2_vs_sequential=compare(batch2,first),
                              chunk1_vs_sequential=compare(chunks,first),batch2_vs_chunk1=compare(batch2,chunks))
            report['modes'][mode]=measurements
            np.savez_compressed(out/f'{mode}_predictions.npz',sequential=first,sequential_repeat=repeated,
                                batched_two=batch2,batched_one=chunks)
            evaluator.write(out/'diagnostic.json',report)
            print(json.dumps({mode:measurements},indent=2),flush=True)
        assert evaluator.sha(root/'plan.json')==report['plan_sha256']
        assert evaluator.sha(model['checkpoint'])==model['checkpoint_sha256']
        report['status']='diagnostic_completed'
        report['frozen_plan_unchanged']=True
        report['checkpoint_unchanged']=True
        print('COMMON_MSE_DIAGNOSTIC_COMPLETED; smoke gate NOT bypassed; main evaluation NOT started.',flush=True)
    except BaseException as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}')
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        if torch is not None and original is not None:
            torch.set_float32_matmul_precision(original['matmul_precision'])
            torch.backends.cuda.matmul.allow_tf32=original['matmul_tf32']
            torch.backends.cudnn.allow_tf32=original['cudnn_tf32']
            torch.backends.cudnn.benchmark=original['cudnn_benchmark']
        evaluator.write(out/'diagnostic.json',report)
        target=project/'outputs/common_mse_diagnostic_latest.zip'
        partial=target.with_suffix('.partial.zip')
        with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED) as z:
            for file in sorted(out.iterdir()):
                if file.is_file():z.write(file,(Path(out.name)/file.name).as_posix())
            z.write(__file__,'scripts/diagnose_common_mse_smoke.py')
        os.replace(partial,target)
        print(f'COMMON_MSE_DIAGNOSTIC_RECORDS_READY: {target}',flush=True)


if __name__=='__main__':main()
