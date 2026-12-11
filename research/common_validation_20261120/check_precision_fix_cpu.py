"""CPU-only checks of precision policy and preservation of the original protocol."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace

import evaluate_common_validation as evaluator
import repair_precision_plan as repair


def rejects(fn):
    try:fn()
    except AssertionError:return
    raise AssertionError('Invalid protocol accepted')


def main():
    state={'mode':'high'}
    torch=SimpleNamespace(set_float32_matmul_precision=lambda v:state.update(mode=v),
        get_float32_matmul_precision=lambda:state['mode'],
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True,benchmark=True)))
    evaluator.configure_precision(torch)
    assert evaluator.precision_state(torch)==evaluator.PRECISION_POLICY
    old=dict(status='frozen_before_common_evaluation',evaluator_sha256=repair.OLD_EVALUATOR,
        agreement_tolerance=1e-4,windows=[dict(demo='demo_0',start=0,length=10)],
        registry_sha256='FIXTURE',validation_content_sha256='FIXTURE',real_frames=1026,
        sequence_length=10,stride=10,batch_size=8)
    original=copy.deepcopy(old)
    updated=repair.revised_plan(old,'NEW_FIXTURE_HASH',dict(reason='test'))
    assert old==original and updated['agreement_tolerance']==1e-4
    assert updated['windows']==old['windows'] and updated['real_frames']==1026
    assert {k for k in updated if updated.get(k)!=old.get(k)}=={'evaluator_sha256','precision_policy','precision_repair'}
    bad=copy.deepcopy(old);bad['agreement_tolerance']=1e-3
    rejects(lambda:repair.revised_plan(bad,'NEW',{}))
    bad=copy.deepcopy(old);bad['evaluator_sha256']='wrong'
    rejects(lambda:repair.revised_plan(bad,'NEW',{}))
    with tempfile.TemporaryDirectory(prefix='precision_fix_cpu_') as tmp:
        root=Path(tmp)
        repair.assert_no_main(root)
        (root/'models').mkdir();(root/'models/model.json').write_text('{}')
        rejects(lambda:repair.assert_no_main(root))
        (root/'models/model.json').unlink()
        (root/'smoke_completed.json').write_text('{}')
        rejects(lambda:repair.assert_no_main(root))
    diagnostic=Path.home()/'Downloads/common_mse_diagnostic_latest.zip'
    maxima=repair.verify_diagnostic(diagnostic)
    assert maxima['strict_fp32']<1e-4<maxima['original_settings']
    assert evaluator.sha(evaluator.HERE/'legacy_evaluator_before_precision_fix.py.source.txt')==repair.OLD_EVALUATOR
    print('COMMON_VALIDATION_PRECISION_CPU_CHECK_PASSED')
    print('Verified diagnostic arrays; original tolerance/data/windows preserved; legacy source identity; no-main guards; explicit precision configuration.')
    print('NOT tested: all-21 actual CUDA inference or real server plan migration. Repeat smoke before main.')


if __name__=='__main__':main()
