"""Audit all 60 brightness interventions against original saved native predictions."""
from pathlib import Path
import hashlib
import io
import json
import statistics as st
import sys
from datetime import datetime
import zipfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.analysis_dependencies'))
sys.path.insert(0,str(ROOT/'brightness_sensitivity_20261125'))
import numpy as np
import evaluate_sensitivity as evaluator

CONDITIONS=evaluator.CONDITIONS
LABELS={'noaug':'무증강','sigma002':'σ=0.02','shuffled':'σ=0.05','sigma010':'σ=0.10'}
COLORS={'noaug':'#777777','sigma002':'#379264','shuffled':'#356BBD','sigma010':'#D98126'}
KEYS=['mse','first_six_mse','gripper_mse','direction_error_rate','prediction_drift_mse','gripper_prediction_drift_mse','direction_change_from_native_rate']


def sha(raw):return hashlib.sha256(raw).hexdigest()


def stats(values):
    v=[float(x) for x in values]
    return dict(mean=st.mean(v),seed_sd=st.stdev(v),seed_values=v)


def main():
    source=Path.home()/'Downloads/brightness_sensitivity_latest.zip'
    original=Path.home()/'Downloads/common_validation_latest.zip'
    assert sha(original.read_bytes())=='be7ca312f7b17fd86b4814699b2ac67068af31d1cf26a9d42fd28a9e0faa29c8'
    loaded={};verified=[]
    with zipfile.ZipFile(source) as z,zipfile.ZipFile(original) as old:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        prefix,=[n[:-len('summary.json')] for n in z.namelist() if n.count('/')==1 and n.endswith('/summary.json')]
        oldprefix,=[n[:-len('summary.json')] for n in old.namelist() if n.count('/')==1 and n.endswith('/summary.json')]
        planraw=z.read(prefix+'plan.json');plan=json.loads(planraw);planhash=sha(planraw)
        registry=json.loads(z.read(prefix+'registry.json'));models={m['model_id']:m for m in evaluator.selected(registry)}
        summary=json.loads(z.read(prefix+'summary.json'));gate=json.loads(z.read(prefix+'smoke_completed.json'))
        assert summary['status']==gate['status']=='completed' and summary['plan_sha256']==gate['plan_sha256']==planhash
        assert plan['registry_sha256']==sha(z.read(prefix+'registry.json'))==sha(old.read(oldprefix+'registry.json'))
        assert plan['original_common_plan_sha256']==sha(old.read(oldprefix+'plan.json'))
        for filename,field in [('evaluate_sensitivity.py','evaluator_sha256'),('shared_validation.py','helper_sha256')]:
            assert sha(z.read('scripts/'+filename))==plan[field]==sha((ROOT/'brightness_sensitivity_20261125'/filename).read_bytes())
        assert plan['factors']==list(evaluator.FACTORS) and plan['real_frames']==1026
        assert plan['sequence_length']==plan['stride']==10 and plan['batch_size']==8
        assert gate['runtime']==plan['expected_runtime']==json.loads(old.read(oldprefix+'runtime.json'))
        assert plan['precision_policy']==evaluator.common.PRECISION_POLICY and plan['agreement_tolerance']==1e-4
        assert len(plan['windows'])==110 and sum(w['length'] for w in plan['windows'])==1026
        expected={(mid,f) for mid in models for f in evaluator.FACTORS}
        assert len(summary['records'])==len(expected)==60 and {(r['model_id'],r['factor']) for r in summary['records']}==expected
        assert len(gate['checks'])==24 and {(r['model_id'],r['factor']) for r in gate['checks']}=={(mid,f) for mid in models for f in [1.,.8]}
        assert not [n for n in z.namelist() if '/errors/' in n]
        for g in gate['checks']:
            assert g['checkpoint_sha256']==models[g['model_id']]['checkpoint_sha256'] and g['finite_predictions']
            assert g['batch_vs_rollout_max_abs_error']<=1e-4
            if g['factor']==1.:assert g['native_reference_max_error']<=1e-4
        old_arrays={}
        for mid in models:
            raw=old.read(oldprefix+'predictions/'+mid+'.npz');old_record=json.loads(old.read(oldprefix+'models/'+mid+'.json'))
            assert sha(raw)==old_record['predictions_sha256']
            with np.load(io.BytesIO(raw),allow_pickle=False) as a:old_arrays[mid]={k:a[k].copy() for k in a.files}
        expected_names={evaluator.record_id(models[mid],f) for mid,f in expected}
        assert {Path(n).stem for n in z.namelist() if n.startswith(prefix+'models/')}==expected_names
        assert {Path(n).stem for n in z.namelist() if n.startswith(prefix+'predictions/')}==expected_names
        for rec in summary['records']:
            mid=rec['model_id'];factor=rec['factor'];model=models[mid];rid=evaluator.record_id(model,factor)
            assert rec==json.loads(z.read(prefix+'models/'+rid+'.json'))
            assert rec['status']=='completed' and rec['plan_sha256']==planhash and rec['checkpoint_sha256']==model['checkpoint_sha256']
            assert rec['condition']==model['condition'] and rec['seed']==model['seed']
            raw=z.read(prefix+'predictions/'+rid+'.npz');assert sha(raw)==rec['predictions_sha256']
            with np.load(io.BytesIO(raw),allow_pickle=False) as a:arrays={k:a[k].copy() for k in a.files}
            assert arrays['predictions'].shape==arrays['targets'].shape==(1026,7)
            assert np.isfinite(arrays['predictions']).all()
            ref=old_arrays[mid]
            for k in ['targets','demo_ids','frame_indices']:assert np.array_equal(arrays[k],ref[k])
            assert rec['original_reference_predictions_sha256']==sha(old.read(oldprefix+'predictions/'+mid+'.npz'))
            loaded[(mid,factor)]=arrays
            verified.append(rec)
        for rec in verified:
            mid=rec['model_id'];f=rec['factor'];a=loaded[(mid,f)];native=loaded[(mid,1.)]['predictions']
            recomputed=evaluator.metrics(a['predictions'],a['targets'],native,a['demo_ids'],a['frame_indices'])
            assert recomputed==rec['metrics']
            # Independent basic metric recomputation in addition to full evaluator-metric replay.
            err=(a['predictions'].astype(np.float64)-a['targets'].astype(np.float64))**2
            diff=(a['predictions'].astype(np.float64)-native.astype(np.float64))**2
            assert abs(float(err.mean())-rec['metrics']['mse'])<1e-12
            assert abs(float(diff[:,6].mean())-rec['metrics']['gripper_prediction_drift_mse'])<1e-12
            direction=np.sign(a['predictions'][:,6])!=a['targets'][:,6]
            assert int(direction.sum())==round(rec['metrics']['direction_error_rate']*1026)
            if f==1.:
                reference_error=float(np.abs(a['predictions']-old_arrays[mid]['predictions']).max())
                assert reference_error==rec['native_reference_max_error'] and reference_error<=1e-4
                assert rec['actual_changed_pixel_fraction']==0 and rec['metrics']['prediction_drift_mse']==0
            else:assert rec['actual_changed_pixel_fraction']>0
            assert rec['batch_vs_rollout_max_abs_error']<=1e-4
        out=ROOT/'analysis'/prefix.rstrip('/');out.mkdir(parents=True,exist_ok=True)
        for name in ['plan.json','summary.json','registry.json','smoke_completed.json']:(out/name).write_bytes(z.read(prefix+name))
    rows={(r['model_id'],r['factor']):r for r in verified};groups=[]
    for c in CONDITIONS:
        for factor in evaluator.FACTORS:
            rr=[rows[(f'{c}_seed{s}',factor)] for s in [1,2,3]]
            row=dict(condition=c,label=LABELS[c],factor=factor,metrics={k:stats(r['metrics'][k] for r in rr) for k in KEYS},
                opening_direction_error=stats(r['metrics']['open_target']['direction_error_rate'] for r in rr),
                closing_direction_error=stats(r['metrics']['close_target']['direction_error_rate'] for r in rr),
                phases={p:{k:stats(r['metrics']['phases'][p][k] for r in rr) for k in ['gripper_mse','direction_error_rate','gripper_prediction_drift_mse']} for p in ['before','transition','after']},
                mean_first_three_close_lag=stats(st.mean(t['first_three_positive_lag'] for t in r['metrics']['timing'] if t['first_three_positive_lag'] is not None) for r in rr),
                missing_three_positive_runs=sum(t['first_three_positive_lag'] is None for r in rr for t in r['metrics']['timing']))
            groups.append(row)
    changes=[]
    for c in CONDITIONS:
        seeds=[]
        for seed in [1,2,3]:
            native=rows[(f'{c}_seed{seed}',1.)];dark=rows[(f'{c}_seed{seed}',.8)]
            native_lags={t['demo']:t['first_three_positive_lag'] for t in native['metrics']['timing']}
            shifts=[t['first_three_positive_lag']-native_lags[t['demo']] for t in dark['metrics']['timing']
                    if t['first_three_positive_lag'] is not None and native_lags[t['demo']] is not None]
            seeds.append(dict(seed=seed,mse_native=native['metrics']['mse'],mse_dark=dark['metrics']['mse'],
                mse_change=dark['metrics']['mse']-native['metrics']['mse'],
                direction_error_change_pp=100*(dark['metrics']['direction_error_rate']-native['metrics']['direction_error_rate']),
                gripper_prediction_drift_mse=dark['metrics']['gripper_prediction_drift_mse'],
                direction_change_from_native_rate=dark['metrics']['direction_change_from_native_rate'],
                paired_mean_close_lag_shift=float(np.mean(shifts)),paired_mean_absolute_close_lag_shift=float(np.mean(np.abs(shifts))),
                earlier_demos=sum(s<0 for s in shifts),unchanged_demos=sum(s==0 for s in shifts),later_demos=sum(s>0 for s in shifts)))
        changes.append(dict(condition=c,seeds=seeds,mean_mse_change=st.mean(s['mse_change'] for s in seeds),
            mean_absolute_close_lag_shift=st.mean(s['paired_mean_absolute_close_lag_shift'] for s in seeds)))
    comparisons=[]
    for factor in [.95,.9,.85,.8]:
        differences=[rows[(f'sigma010_seed{s}',factor)]['metrics']['gripper_prediction_drift_mse']-rows[(f'shuffled_seed{s}',factor)]['metrics']['gripper_prediction_drift_mse'] for s in [1,2,3]]
        comparisons.append(dict(factor=factor,metric='gripper prediction drift from same-model native',
            sigma010_minus_sigma005=stats(differences),seeds_with_lower_sigma005=sum(v>0 for v in differences),seeds_with_lower_sigma010=sum(v<0 for v in differences)))
    pixels=[]
    native_mean=rows[('noaug_seed1',1.)]['actual_rgb_mean']
    for f in evaluator.FACTORS:
        values=[r['actual_rgb_mean'] for r in verified if r['factor']==f]
        fractions=[r['actual_changed_pixel_fraction'] for r in verified if r['factor']==f]
        assert max(values)==min(values) and max(fractions)==min(fractions)
        assert abs(values[0]-f*native_mean)<=.50001
        pixels.append(dict(factor=f,actual_rgb_mean=values[0],changed_pixel_fraction=fractions[0]))
    start=min(datetime.fromisoformat(r['started_utc']) for r in verified);end=max(datetime.fromisoformat(r['finished_utc']) for r in verified)
    report=dict(status='all_60_brightness_pairs_recomputed',source=str(source),source_sha256=sha(source.read_bytes()),plan_sha256=planhash,
        checks=dict(models=12,factors=5,model_factor_pairs=60,frames_per_pair=1026,total_frame_predictions=61560,demos=20,
            missing_or_extra_records=0,technical_error_files=0,targets_and_frame_identity_unchanged=True,
            code_matches_local_package=True,native_max_reference_error=max(r['native_reference_max_error'] or 0 for r in verified),
            batch_vs_rollout_max_error=max(r['batch_vs_rollout_max_abs_error'] for r in verified),
            inference_wall_time_span_seconds=(end-start).total_seconds()),
        groups=groups,native_to_dark_changes=changes,sigma_comparisons=comparisons,actual_image_means=pixels,
        verified_model_factor_records=verified,
        limits=['Post-hoc original development validation, not a new test set',
                'Pixel scaling 0.8..1.0, not physical/color relighting or closed-loop task success',
                'Expert observations with RNN reset each ten-frame sequence, no autonomous trajectories',
                'Three training seeds and 20 shared demonstrations; no frame-independent significance tests',
                'Prediction drift is sensitivity, not competence; interpret with expert errors',
                'A mean ranking does not imply the same ordering in every training seed'])
    (out/'verified_brightness_sensitivity_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plots(out,groups,loaded)
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(dict(output=str(out),checks=report['checks'],changes=changes,comparisons=comparisons),ensure_ascii=False,indent=2))


def plots(out,groups,loaded):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    plt.rcParams.update({'font.family':FontProperties(fname=r'C:\Windows\Fonts\malgun.ttf').get_name(),'axes.unicode_minus':False,'font.size':10})
    factors=list(evaluator.FACTORS)
    fig,axes=plt.subplots(1,2,figsize=(12,5.5))
    for c in CONDITIONS:
        rr=[next(g for g in groups if g['condition']==c and g['factor']==f) for f in factors]
        for ax,key,mult in [(axes[0],'mse',1),(axes[1],'direction_error_rate',100)]:
            mean=np.array([r['metrics'][key]['mean'] for r in rr])*mult
            vals=np.array([r['metrics'][key]['seed_values'] for r in rr])*mult
            ax.plot(factors,mean,'o-',label=LABELS[c],c=COLORS[c]);ax.fill_between(factors,vals.min(1),vals.max(1),color=COLORS[c],alpha=.10)
    for ax in axes:
        ax.set_xticks(factors);ax.set_xlim(1.01,.79);ax.set_xlabel('평가 이미지의 밝기 계수 (오른쪽으로 갈수록 어두움)');ax.grid(alpha=.2);ax.set_ylim(bottom=0)
    axes[0].set_ylabel('7개 행동 명령의 전체 MSE');axes[1].set_ylabel('그리퍼 명령 방향 불일치율 (%)');axes[0].legend(frameon=False)
    fig.suptitle('입력 밝기에 따른 전문가 행동 예측 오차',fontsize=15)
    fig.text(.5,.025,'선: 학습 seed 3개 평균 · 음영: seed 최솟값~최댓값 (신뢰구간 아님) · 시연 20개 / 1026프레임',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.08,1,.94));fig.savefig(out/'밝기별_행동오차_비교.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5.5))
    for c in CONDITIONS[1:]:
        rr=[next(g for g in groups if g['condition']==c and g['factor']==f) for f in factors]
        for ax,key,mult in [(axes[0],'gripper_prediction_drift_mse',1),(axes[1],'direction_change_from_native_rate',100)]:
            vals=np.array([r['metrics'][key]['seed_values'] for r in rr])*mult
            ax.plot(factors,vals.mean(1),'o-',c=COLORS[c],label=LABELS[c])
            ax.fill_between(factors,vals.min(1),vals.max(1),color=COLORS[c],alpha=.10)
    for ax in axes:
        ax.set_xlim(1.01,.79);ax.set_xticks(factors);ax.set_xlabel('평가 이미지의 밝기 계수');ax.grid(alpha=.2);ax.set_ylim(bottom=0)
    axes[0].set_ylabel('동일 모델의 원본 예측 대비 그리퍼 명령 변화량 (MSE)');axes[1].set_ylabel('원본 예측과 명령 방향이 달라진 프레임 (%)');axes[0].legend(frameon=False)
    fig.suptitle('증강 분포 폭에 따른 그리퍼 예측 민감도',fontsize=15)
    fig.text(.5,.015,'선: seed 3개 평균 · 음영: seed 최솟값~최댓값 (신뢰구간 아님)\n출력의 안정성이 작업 성공을 뜻하지는 않음',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.94));fig.savefig(out/'증강분포폭별_그리퍼_민감도.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.5));offsets=np.arange(-20,11)
    ax.step(offsets,np.where(offsets<0,-1,1),where='post',c='black',lw=2.5,label='전문가')
    for c,f,color,style,label in [('noaug',1.,'#777777','--','무증강 / 원본 밝기'),('noaug',.8,'#C84942','-','무증강 / 0.8배 밝기'),
                                  ('shuffled',1.,'#356BBD','--','σ=0.05 / 원본 밝기'),('shuffled',.8,'#356BBD','-','σ=0.05 / 0.8배 밝기')]:
        curves=[]
        for seed in [1,2,3]:
            a=loaded[(f'{c}_seed{seed}',f)]
            for d in dict.fromkeys(a['demo_ids'].tolist()):
                mask=a['demo_ids']==d;target=a['targets'][mask,6];tau=int(np.flatnonzero(np.diff(target)!=0)[0]+1)
                assert tau>=20 and len(target)-tau>10
                curves.append(a['predictions'][mask,6][tau+offsets])
        ax.plot(offsets,np.stack(curves).mean(0),c=color,ls=style,lw=2,label=label)
    ax.axvline(0,c='black',ls=':',alpha=.6);ax.axhline(0,c='grey',lw=.7);ax.set_xlabel('전문가 닫기 전환 기준 상대 프레임');ax.set_ylabel('평균 그리퍼 명령 (음수: 열기 / 양수: 닫기)')
    ax.set_title('입력을 어둡게 했을 때 닫기 명령 예측의 변화',fontsize=15);ax.legend(ncol=2,frameon=False);ax.grid(alpha=.2)
    fig.text(.5,.025,'각 곡선은 시연 20개 × seed 3개 평균 · 전문가 관측에 대한 분할 예측이며 실제 집게 움직임이 아님',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.08,1,1));fig.savefig(out/'밝기변화와_닫기명령_예측.png',dpi=220);plt.close(fig)


if __name__=='__main__':main()
