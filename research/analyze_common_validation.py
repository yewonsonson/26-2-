"""Recompute every common-validation MSE from saved predictions; no GPU execution."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics as st
import sys
from datetime import datetime
import zipfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.analysis_dependencies'))
import numpy as np


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    source=Path.home()/'Downloads/common_validation_latest.zip'
    rows=[];component_rows=[];all_targets=None;all_ids=None
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        summary_name,=[n for n in z.namelist() if n.count('/')==1 and n.endswith('/summary.json')]
        prefix=summary_name.rsplit('/',1)[0]+'/'
        planraw=z.read(prefix+'plan.json');plan=json.loads(planraw)
        regraw=z.read(prefix+'registry.json');reg=json.loads(regraw)
        summary=json.loads(z.read(summary_name));runtime=json.loads(z.read(prefix+'runtime.json'))
        smoke=json.loads(z.read(prefix+'smoke_completed.json'))
        assert summary['status']==smoke['status']=='completed'
        assert summary['plan_sha256']==smoke['plan_sha256']==sha(planraw)
        assert plan['registry_sha256']==sha(regraw)==sha((ROOT/'common_validation_20261120/model_registry.json').read_bytes())
        assert runtime==smoke['runtime'] and runtime['precision_policy']==plan['precision_policy']
        assert not runtime['precision_policy']['cudnn_tf32'] and not runtime['precision_policy']['matmul_tf32']
        assert sha(z.read('scripts/evaluate_common_validation.py'))==plan['evaluator_sha256']==runtime['evaluator_sha256']
        assert len(summary['models'])==len(smoke['models'])==len(reg['models'])==21
        assert plan['real_frames']==1026 and plan['sequence_length']==plan['stride']==10
        assert len(plan['demos'])==20 and len(plan['windows'])==110
        coverage={n:[] for n in plan['demos']}
        for w in plan['windows']:coverage[w['demo']].extend(range(w['start'],w['start']+w['length']))
        assert all(v==list(range(len(v))) for v in coverage.values()) and sum(map(len,coverage.values()))==1026
        for rec,model,gate in zip(summary['models'],reg['models'],smoke['models']):
            assert rec['model_id']==model['model_id']==gate['model_id']
            assert rec['checkpoint_sha256']==model['checkpoint_sha256']==gate['checkpoint_sha256']
            assert rec['status']=='completed' and rec['plan_sha256']==sha(planraw)
            assert gate['finite_predictions'] and gate['batch_vs_rollout_max_abs_error']<=1e-4
            assert rec['batch_vs_rollout_max_abs_error']<=1e-4
            assert json.loads(z.read(prefix+'models/'+rec['model_id']+'.json'))==rec
            data=z.read(prefix+'predictions/'+rec['model_id']+'.npz')
            assert sha(data)==rec['predictions_sha256']
            with np.load(io.BytesIO(data),allow_pickle=False) as a:
                pred,target=a['predictions'],a['targets'];ids=a['demo_ids'];indices=a['frame_indices']
                assert pred.shape==target.shape==(1026,7) and np.isfinite(pred).all() and np.isfinite(target).all()
                expected=[(n,t) for n in plan['demos'] for t in coverage[n]]
                assert list(zip(ids.tolist(),indices.tolist()))==expected
                assert len(set(expected))==1026
                if all_targets is None:all_targets=target.copy();all_ids=expected
                else:assert np.array_equal(all_targets,target) and all_ids==expected
                error=(pred.astype(np.float64)-target.astype(np.float64))**2
                sse=error.sum(axis=0)
                assert np.allclose(sse,rec['squared_error_by_action'],rtol=1e-12,atol=1e-10)
                mse=float(sse.sum()/7182)
                assert abs(mse-rec['mse'])<1e-12
                assert len(rec['per_demo'])==20
                for d in rec['per_demo']:
                    mask=ids==d['demo']
                    assert int(mask.sum())==d['real_frames']
                    assert abs(float(error[mask].mean())-d['mse'])<1e-12
            rows.append(dict(condition=model['condition'],seed=model['seed'],model_id=model['model_id'],common_mse=mse,
                logged_epoch50_mse=model['logged_epoch50_validation_mse'],
                first_six_action_mse=float(sse[:6].sum()/(1026*6)),gripper_action_mse=float(sse[6]/1026),
                gripper_share_of_total_squared_error_percent=float(100*sse[6]/sse.sum()),
                batch_vs_rollout_max_abs_error=rec['batch_vs_rollout_max_abs_error'],
                seconds=(datetime.fromisoformat(rec['finished_utc'])-datetime.fromisoformat(rec['started_utc'])).total_seconds()))
            for k,val in enumerate(sse):component_rows.append(dict(model_id=model['model_id'],action_index=k,mse=float(val/1026)))
        out=ROOT/'analysis'/prefix.rstrip('/');out.mkdir(parents=True,exist_ok=True)
        for name in ('plan.json','registry.json','runtime.json','summary.json','smoke_completed.json'):
            (out/name).write_bytes(z.read(prefix+name))
    groups=[]
    for condition in ('noaug','shuffled','brightening','darkening','mixed','sigma002','sigma010'):
        current=[r for r in rows if r['condition']==condition]
        groups.append(dict(condition=condition,n_training_seeds=3,mean_mse=st.mean(r['common_mse'] for r in current),
            seed_sample_sd=st.stdev(r['common_mse'] for r in current),
            first_six_action_mean_mse=st.mean(r['first_six_action_mse'] for r in current),
            gripper_mean_mse=st.mean(r['gripper_action_mse'] for r in current)))
    audit=dict(status='all_21_common_mse_recomputed',source=str(source),source_sha256=sha(source.read_bytes()),
        plan_sha256=sha(planraw),registry_sha256=sha(regraw),real_frames_per_model=1026,demos_per_model=20,
        padded_positions_excluded_per_model=110*10-1026,models=21,groups=groups,rows=rows,
        max_main_agreement=max(r['batch_vs_rollout_max_abs_error'] for r in rows),
        max_smoke_agreement=max(r['batch_vs_rollout_max_abs_error'] for r in smoke['models']),
        total_model_evaluation_seconds=sum(r['seconds'] for r in rows),
        limits=['Development validation only','Different from original logged 10-batch MSE','No task success measured by this evaluation',
                'Error-component analysis is descriptive and does not identify the policy learning mechanism'])
    (out/'verified_common_validation_analysis.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,data in [('model_mse.csv',rows),('condition_mse.csv',groups),('action_component_mse.csv',component_rows)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    package=ROOT/'final_lighting_evaluation_20261120';package.mkdir(exist_ok=True)
    (package/'model_registry.json').write_bytes(regraw)
    (package/'common_validation_runtime.json').write_text(json.dumps(runtime,indent=2),encoding='utf-8')
    (package/'common_validation_provenance.json').write_text(json.dumps(dict(archive_sha256=audit['source_sha256'],
        plan_sha256=audit['plan_sha256'],registry_sha256=audit['registry_sha256'],status='all_21_common_mse_verified'),indent=2),encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(dict(output=str(out),groups=groups,max_agreement=audit['max_main_agreement'],seconds=audit['total_model_evaluation_seconds'],source_sha256=audit['source_sha256']),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
