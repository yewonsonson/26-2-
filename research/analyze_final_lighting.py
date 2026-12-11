"""Audit downloaded final-lighting records and recompute summaries; never contacts GPU."""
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
sys.path.insert(0,str(ROOT/'final_lighting_evaluation_20261120'))
import numpy as np
import h5py
import evaluate_final_lighting as evaluator


def sha(raw):return hashlib.sha256(raw).hexdigest()


def main():
    source=Path.home()/'Downloads/final_lighting_evaluation_latest.zip'
    common=json.loads((ROOT/'analysis/common_validation_fp32_20261120_205150_102891/verified_common_validation_analysis.json').read_text(encoding='utf-8'))
    with zipfile.ZipFile(source) as z:
        names=z.namelist();assert z.testzip() is None and len(names)==len(set(names))
        name,=[n for n in names if n.count('/')==1 and n.endswith('/plan.json')]
        prefix=name[:-len('plan.json')];planraw=z.read(name);plan=json.loads(planraw);planhash=sha(planraw)
        registry=json.loads(z.read(prefix+'registry.json'));summary=json.loads(z.read(prefix+'summary.json'))
        smoke=json.loads(z.read(prefix+'smoke_completed.json'))
        assert sha(z.read(prefix+'registry.json'))==plan['registry_sha256']==common['registry_sha256']
        for script,field in [('evaluate_final_lighting.py','evaluator_sha256'),('shared_common_validation.py','helper_sha256'),('external_lighting_rules.py','rule_sha256')]:
            raw=z.read('scripts/'+script)
            assert sha(raw)==plan[field]==sha((ROOT/'final_lighting_evaluation_20261120'/script).read_bytes())
        assert sha(z.read('scripts/upstream/saga_utils.py.source.txt'))==plan['upstream_rule_sha256']
        assert plan['status']=='frozen_before_performance' and summary['status']==smoke['status']=='completed'
        assert summary['plan_sha256']==smoke['plan_sha256']==planhash
        assert smoke['runtime']==plan['runtime'] and len(registry['models'])==21
        assert plan['runtime']['precision_policy']==json.loads((ROOT/'final_lighting_evaluation_20261120/common_validation_runtime.json').read_text())['precision_policy']
        assert plan['models']==21 and plan['main_cases']==50 and plan['smoke_cases']==2 and plan['horizon']==400 and plan['repeats']==1
        errors=[n for n in names if '/errors/' in n];assert not errors,errors
        rawcases=z.read(prefix+'cases.hdf5');assert sha(rawcases)==plan['case_archive_sha256']
        images=[];vectors=[]
        with h5py.File(io.BytesIO(rawcases),'r') as f:
            for phase,count in [('smoke',2),('main',50)]:
                assert len(f[phase])==count
                for case in [c for c in plan['cases'] if c['phase']==phase]:
                    g=f[phase][case['case_id']];state=g['state'][:]
                    assert sha(state.tobytes())==case['state_sha256'] and np.isfinite(state).all()
                    assert not any(evaluator.physical_duplicate(state,v) for v in vectors)
                    vectors.append(state)
                    native=str(g.attrs['native_model_xml']);external=str(g.attrs['external_model_xml'])
                    assert sha(native.encode())==case['native_xml_sha256'] and sha(external.encode())==case['external_xml_sha256']
                    actual,samples=evaluator.lighting_xml(native,case['lighting_seed'])
                    assert actual==external and samples==case['lighting_samples']
                    for k in ['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos']:
                        assert np.array_equal(g['observations/native'][k][:],g['observations/external_lighting'][k][:])
                    a=g['observations/native/agentview_image'][:];b=g['observations/external_lighting/agentview_image'][:]
                    assert a.shape==b.shape==(84,84,3) and a.dtype==b.dtype==np.uint8 and np.any(a!=b)
                    images.append(dict(case_id=case['case_id'],phase=phase,native_mean=float(a.mean()),external_mean=float(b.mean()),
                        mean_absolute_pixel_change=float(np.abs(a.astype(float)-b.astype(float)).mean())))
        assert len(vectors)==52
        bymodel={m['model_id']:m for m in registry['models']};rows={}
        for phase,count in [('smoke',12),('main',2100)]:
            cases=[c for c in plan['cases'] if c['phase']==phase]
            assert evaluator.make_trials(registry['models'],cases,phase)==plan['trial_plan'][phase]
            expected={prefix+'trials/'+phase+'/'+t['trial_id']+'.json' for t in plan['trial_plan'][phase]}
            assert expected=={n for n in names if n.startswith(prefix+'trials/'+phase+'/')}
            rr=[]
            for trial in plan['trial_plan'][phase]:
                row=json.loads(z.read(prefix+'trials/'+phase+'/'+trial['trial_id']+'.json'))
                evaluator.validate_record(row,trial,planhash,bymodel[trial['model_id']]['checkpoint_sha256'])
                assert np.isfinite(row['episode_seconds_excluding_reset']) and row['episode_seconds_excluding_reset']>=0
                rr.append(row)
            assert len(rr)==count;rows[phase]=rr
        assert rows['smoke']==smoke['trial_records']
        model_rows=[];transitions=[]
        for model in registry['models']:
            for lighting in evaluator.CONDITIONS:
                rr=[r for r in rows['main'] if r['model_id']==model['model_id'] and r['lighting']==lighting]
                assert len(rr)==50 and len({r['case_id'] for r in rr})==50
                n=sum(r['success'] for r in rr)
                model_rows.append(dict(model_id=model['model_id'],condition=model['condition'],seed=model['seed'],lighting=lighting,trials=50,successes=n,success_rate=n/50))
            paired={r['case_id']:{q['lighting']:q['success'] for q in rows['main'] if q['case_id']==r['case_id'] and q['model_id']==model['model_id']}
                    for r in rows['main'] if r['model_id']==model['model_id']}
            transitions.append(dict(model_id=model['model_id'],
                both_success=sum(v['native']==v['external_lighting']==1 for v in paired.values()),
                native_only=sum(v['native']==1 and v['external_lighting']==0 for v in paired.values()),
                external_only=sum(v['native']==0 and v['external_lighting']==1 for v in paired.values()),
                both_failure=sum(v['native']==v['external_lighting']==0 for v in paired.values())))
        assert model_rows==summary['models']
        mse={r['condition']:r for r in common['groups']}
        groups=[];conditions=[]
        for c in ('noaug','shuffled','brightening','darkening','mixed','sigma002','sigma010'):
            group=dict(condition=c,common_mse=mse[c]['mean_mse'],common_mse_seed_sd=mse[c]['seed_sample_sd'])
            for lighting in evaluator.CONDITIONS:
                rr=[r for r in model_rows if r['condition']==c and r['lighting']==lighting]
                mean=st.mean(r['success_rate'] for r in rr);sd=st.stdev(r['success_rate'] for r in rr)
                conditions.append(dict(condition=c,lighting=lighting,n_training_seeds=3,mean_success_rate=mean,seed_sample_sd=sd))
                group[lighting]=dict(mean=mean,seed_sd=sd,seeds=[r['success_rate'] for r in rr],success_counts=[r['successes'] for r in rr])
            group['external_minus_native_pp']=100*(group['external_lighting']['mean']-group['native']['mean'])
            groups.append(group)
        assert conditions==summary['conditions']
        lookup={(r['model_id'],r['lighting'],r['case_id']):r['success'] for r in rows['main']}
        comparisons=[]
        for c in ['shuffled','brightening','darkening','mixed','sigma002','sigma010']:
            for light in evaluator.CONDITIONS:
                differences=[];paired_counts=[]
                for seed in [1,2,3]:
                    pairs=[(lookup[(f'{c}_seed{seed}',light,case['case_id'])],lookup[(f'noaug_seed{seed}',light,case['case_id'])])
                           for case in plan['cases'] if case['phase']=='main']
                    differences.append(100*st.mean(a-b for a,b in pairs))
                    paired_counts.append(dict(seed=seed,augmentation_only_success=sum(a==1 and b==0 for a,b in pairs),
                        noaug_only_success=sum(a==0 and b==1 for a,b in pairs),both_success=sum(a==b==1 for a,b in pairs),both_failure=sum(a==b==0 for a,b in pairs)))
                comparisons.append(dict(condition=c,lighting=light,mean_difference_pp=st.mean(differences),seed_differences_pp=differences,paired_case_counts=paired_counts))
        timestamps=[datetime.fromisoformat(r['recorded_utc']) for r in rows['main']]
        report=dict(status='all_2100_results_recomputed',source=str(source),source_sha256=sha(source.read_bytes()),
            plan_sha256=planhash,checks=dict(main_trials=2100,smoke_trials=12,unique_main_states=50,unique_smoke_states=2,
                models=21,missing_trials=0,extra_trials=0,technical_error_files=0,all_model_hash_references_match=True,
                archived_code_matches_local_package=True,all_52_states_pairwise_distinct=True,
                every_external_xml_recomputed=True,nonvisual_observations_unchanged_by_lighting=True,
                max_state_restore_error=max(r['state_restore_max_abs_error'] for r in rows['main']),
                max_initial_rgb_channel_difference=max(r['initial_checks']['rgb_max_channel_difference'] for r in rows['main'])),
            timing=dict(first_completed_utc=min(timestamps).isoformat(),last_completed_utc=max(timestamps).isoformat(),
                completion_timestamp_span_minutes=(max(timestamps)-min(timestamps)).total_seconds()/60,
                sum_episode_seconds_excluding_reset=sum(r['episode_seconds_excluding_reset'] for r in rows['main'])),
            groups=groups,models=model_rows,lighting_transitions=transitions,comparisons_to_noaug=comparisons,
            initial_image_statistics=images,
            limits=['One execution per model/state/lighting, 50 shared states, not 150 independent states per condition',
                    'Three training seeds; no statistical significance or equivalence claim',
                    'Common MSE is native-observation development validation, not relit closed-loop performance',
                    'Published lighting rule adapted, not full RoboSaGA benchmark reproduction',
                    'State/light settings paired across models, but one lighting draw per physical state',
                    'Direction ordering also changes coefficient/frame/action association and temporal differences; mechanism not identified'])
        out=ROOT/'analysis'/prefix.rstrip('/');out.mkdir(parents=True,exist_ok=True)
        (out/'verified_final_lighting_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        for n in ['plan.json','registry.json','summary.json','smoke_completed.json']:
            (out/n).write_bytes(z.read(prefix+n))
    plot(out,groups)
    print(json.dumps(dict(output=str(out),checks=report['checks'],timing=report['timing'],groups=groups,comparisons=comparisons),ensure_ascii=False,indent=2))


def plot(out,groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname=r'C:\Windows\Fonts\malgun.ttf')
    plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':11})
    labels=['무증강','무작위\nσ=0.05','점차 밝아짐','점차 어두워짐','방향 혼합','무작위\nσ=0.02','무작위\nσ=0.10']
    fig,ax=plt.subplots(figsize=(13,6.5));x=np.arange(7);w=.36
    for mode,offset,color,label in [('native',-w/2,'#466DAF','기본 조명'),('external_lighting',w/2,'#E99337','외부 조명 규칙 적용')]:
        means=np.array([g[mode]['mean'] for g in groups])*100
        ax.bar(x+offset,means,w,color=color,label=label,alpha=.87,zorder=2)
        for i,g in enumerate(groups):
            ax.scatter(i+offset+np.array([-.07,0,.07]),np.array(g[mode]['seeds'])*100,s=20,color='#222222',zorder=3)
            ax.text(i+offset,max(means[i],max(g[mode]['seeds'])*100)+3,f'{means[i]:.1f}',ha='center',fontsize=10)
    ax.set_xticks(x,labels);ax.set_ylim(0,111);ax.set_yticks(np.arange(0,101,20));ax.set_ylabel('작업 성공률 (%)')
    ax.grid(axis='y',alpha=.2,zorder=0);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    ax.set_title('새 초기 상태에서의 기본·외부 조명 작업 성공률',fontsize=16,pad=18)
    ax.legend(loc='upper center',ncol=2,frameon=False)
    fig.text(.5,.025,'막대: 학습 seed 3개 평균 · 검은 점: 각 seed 결과 · 모든 모델이 초기 상태 50개 공유 · 모델별 각 조명 50회',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.065,1,1));fig.savefig(out/'최종_조명평가_성공률.png',dpi=220);plt.close(fig)


if __name__=='__main__':main()
