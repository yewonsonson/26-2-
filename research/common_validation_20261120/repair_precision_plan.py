"""Preserve failed smoke plan and create a new strict-FP32 plan, before any main MSE."""
import argparse
import copy
import hashlib
import io
import os
from pathlib import Path
from datetime import datetime
import zipfile

import evaluate_common_validation as evaluator

OLD_EVALUATOR='5a41afc07d5547e29c084b377a824dbed898742913a6c3bed9f1abf5fe1cd724'
OBSERVED_PLAN='cdab5504f17e04ae3a3c2a43c59394e412d0a615af121e20e23acd5b840cc0e1'
DIAGNOSTIC_SHA='38b50371d591ffe30b8aca861b76ef300ad683869386b34561472ccb15d9f70f'


def assert_no_main(root):
    assert not (root/'smoke_completed.json').exists(), 'Old smoke already passed; inspect before changing protocol'
    assert not (root/'summary.json').exists() and not (root/'runtime.json').exists(), 'Main has already started'
    assert not any(p.is_file() for p in (root/'models').rglob('*')), 'Main model records present'
    assert not any(p.is_file() for p in (root/'predictions').rglob('*')), 'Main prediction artifacts present'


def revised_plan(old,new_hash,metadata):
    assert old['evaluator_sha256']==OLD_EVALUATOR and old['status']=='frozen_before_common_evaluation'
    assert old['agreement_tolerance']==1e-4
    result=copy.deepcopy(old)
    result['evaluator_sha256']=new_hash
    result['precision_policy']=copy.deepcopy(evaluator.PRECISION_POLICY)
    result['precision_repair']=metadata
    assert {k:v for k,v in result.items() if k not in ('evaluator_sha256','precision_policy','precision_repair')}=={
           k:v for k,v in old.items() if k not in ('evaluator_sha256','precision_policy','precision_repair')}
    return result


def verify_diagnostic(archive):
    import json
    import numpy as np
    assert evaluator.sha(archive)==DIAGNOSTIC_SHA, 'Different diagnostic archive; inspect it before applying repair'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        member,=[n for n in z.namelist() if n.endswith('/diagnostic.json')]
        prefix=member.rsplit('/',1)[0]+'/'
        report=json.loads(z.read(member))
        assert report['status']=='diagnostic_completed' and report['plan_sha256']==OBSERVED_PLAN
        assert report['model_id']=='noaug_seed1' and report['checkpoint_unchanged'] and report['frozen_plan_unchanged']
        assert all(v==0. for v in report['preprocessing_max_abs_by_key'].values())
        assert report['modes']['strict_fp32']['flags']==evaluator.PRECISION_POLICY
        maxima={}
        for mode in ('original_settings','strict_fp32'):
            with np.load(io.BytesIO(z.read(prefix+mode+'_predictions.npz')),allow_pickle=False) as a:
                assert all(a[k].shape==(2,10,7) and np.isfinite(a[k]).all() for k in a.files)
                assert np.array_equal(a['sequential'],a['sequential_repeat'])
                error=float(np.abs(a['batched_two'].astype(np.float64)-a['sequential'].astype(np.float64)).max())
                assert error==report['modes'][mode]['batch2_vs_sequential']['max_abs']
                maxima[mode]=error
        assert maxima['original_settings']>1e-4 and maxima['strict_fp32']<=1e-4
    return maxima


def repair(project,preflight_fn=None):
    project=Path(project).resolve()
    pointer=project/evaluator.POINTER
    current=Path(pointer.read_text(encoding='utf-8').strip()).resolve()
    assert current.parent==project/'outputs' and current.name.startswith('common_validation_')
    old=evaluator.read(current/'plan.json')
    new_hash=evaluator.sha(evaluator.__file__)
    preflight_fn=preflight_fn or evaluator.preflight
    if old.get('precision_policy')==evaluator.PRECISION_POLICY and old['evaluator_sha256']==new_hash:
        assert old['precision_repair']['diagnostic_sha256']==DIAGNOSTIC_SHA
        preflight_fn(current)
        print(f'COMMON_VALIDATION_PRECISION_ALREADY_REPAIRED: {current}',flush=True)
        return current
    with evaluator.lock(current):
        assert_no_main(current)
        assert evaluator.sha(current/'plan.json')==OBSERVED_PLAN
        assert evaluator.sha(current/'registry.json')==old['registry_sha256']==evaluator.sha(evaluator.HERE/'model_registry.json')
        legacy=evaluator.HERE/'legacy_evaluator_before_precision_fix.py.source.txt'
        assert evaluator.sha(legacy)==old['evaluator_sha256']==OLD_EVALUATOR
        diagnostic=project/'outputs/common_mse_diagnostic_latest.zip'
        maxima=verify_diagnostic(diagnostic)
        root=project/'outputs'/f'common_validation_fp32_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
        root.mkdir(parents=True,exist_ok=False)
        provenance=root/'provenance';provenance.mkdir()
        for name,data in [('original_plan.json',(current/'plan.json').read_bytes()),
                          ('original_pointer.txt',pointer.read_bytes()),
                          ('legacy_evaluator.py.source.txt',legacy.read_bytes()),
                          ('common_mse_diagnostic.zip',diagnostic.read_bytes())]:
            (provenance/name).write_bytes(data)
        (root/'registry.json').write_bytes((current/'registry.json').read_bytes())
        metadata=dict(reason='GPU batch/step discrepancy under original cuDNN TF32; fix precision, not tolerance',
            created_utc=evaluator.now(),original_folder=str(current),original_plan_sha256=OBSERVED_PLAN,
            original_evaluator_sha256=OLD_EVALUATOR,diagnostic_sha256=DIAGNOSTIC_SHA,
            observed_max_abs=maxima,main_evaluation_started=False,
            preserved='Original output folder untouched; models, validation data, windows, aggregation and 1e-4 tolerance unchanged')
        plan=revised_plan(old,new_hash,metadata)
        evaluator.write(root/'plan.json',plan)
        preflight_fn(root)
        temporary=pointer.with_name(pointer.name+'.tmp')
        temporary.write_text(str(root)+'\n',encoding='utf-8')
        os.replace(temporary,pointer)
        print(f'COMMON_VALIDATION_PRECISION_REPAIRED: {root}',flush=True)
        print('Original failed-smoke folder preserved. Repeat all-21-model smoke before main.',flush=True)
        return root


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path.cwd());a=p.parse_args()
    repair(a.project)


if __name__=='__main__':main()
