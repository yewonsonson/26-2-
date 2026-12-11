"""Post-hoc gripper analysis of frozen common-validation predictions. No inference/training."""
from pathlib import Path
import hashlib
import io
import json
import statistics as st
import sys
import zipfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.analysis_dependencies'))
import numpy as np

SOURCE_SHA='be7ca312f7b17fd86b4814699b2ac67068af31d1cf26a9d42fd28a9e0faa29c8'
CONDITIONS=('noaug','sigma002','shuffled','sigma010')
LABELS={'noaug':'무증강','sigma002':'σ=0.02','shuffled':'σ=0.05','sigma010':'σ=0.10'}
COLORS={'noaug':'#777777','sigma002':'#38936C','shuffled':'#356BC5','sigma010':'#D67B24'}
PRIMARY_HALF_WINDOW=3
REGIONS=('before','transition','after')


def sha(raw):return hashlib.sha256(raw).hexdigest()


def stats(values):
    values=[float(v) for v in values]
    return dict(mean=st.mean(values),seed_sd=st.stdev(values) if len(values)>1 else None,values=values)


def metrics(pred,target,mask):
    p=pred[mask];y=target[mask];e=(p-y)**2;correct=np.sign(p)==y
    assert len(p)>0
    return dict(frames=len(p),gripper_mse=float(e.mean()),direction_error_rate=float((~correct).mean()),
        direction_error_count=int((~correct).sum()),exact_zero_count=int((p==0).sum()),mean_prediction=float(p.mean()),
        same_direction_error_contribution=float(e[correct].sum()/len(p)),
        wrong_direction_error_contribution=float(e[~correct].sum()/len(p)),
        mean_absolute_command=float(np.abs(p).mean()))


def first_positive_run(pred,run):
    for i in range(len(pred)-run+1):
        if np.all(pred[i:i+run]>0):return i
    return None


def main():
    source=Path.home()/'Downloads/common_validation_latest.zip'
    assert sha(source.read_bytes())==SOURCE_SHA,'Common-validation archive changed'
    out=ROOT/'analysis/gripper_error_analysis_20261125';out.mkdir(parents=True,exist_ok=True)
    rules=dict(analysis='post-hoc descriptive analysis, no hypothesis-confirming held-out test',
        action_index=6,target_values=[-1.,1.],direction_threshold=0.,
        primary_transition_half_window=PRIMARY_HALF_WINDOW,sensitivity_half_windows=[1,3,5],
        transition_definition='first -1 to +1 expert action, exactly one per demo',
        phase_definition='before: t<tau-w; transition: abs(t-tau)<=w; after: t>tau+w',
        first_predicted_close_runs=[1,3,5],rnn_sequence_length=10,rnn_reset_every_sequence=True,
        warning='Concatenated segmented teacher-observation predictions, not continuous robot rollouts',
        gripper_source='https://raw.githubusercontent.com/ARISE-Initiative/robosuite/v1.5.1/robosuite/models/grippers/panda_gripper.py',
        gripper_semantics='-1 open, +1 close; format_action uses np.sign(action); output magnitude is not closing speed',
        examples='max and min per-demo mean gripper MSE difference (sigma010 minus shuffled), illustrative and outcome-selected')
    (out/'analysis_rules.json').write_text(json.dumps(rules,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    loaded={};common_target=None;common_ids=None;common_frames=None
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        prefix,=[n[:-len('plan.json')] for n in z.namelist() if n.count('/')==1 and n.endswith('/plan.json')]
        plan=json.loads(z.read(prefix+'plan.json'));registry=json.loads(z.read(prefix+'registry.json'))
        summary=json.loads(z.read(prefix+'summary.json'));planhash=sha(z.read(prefix+'plan.json'))
        assert plan['real_frames']==1026 and plan['sequence_length']==plan['stride']==10
        assert len(plan['demos'])==20 and len(plan['windows'])==110
        assert summary['status']=='completed' and summary['plan_sha256']==planhash
        assert sha(z.read(prefix+'registry.json'))==plan['registry_sha256']
        models={m['model_id']:m for m in registry['models']}
        for rec in summary['models']:
            if rec['condition'] not in CONDITIONS:continue
            mid=rec['model_id'];raw=z.read(prefix+'predictions/'+mid+'.npz')
            assert sha(raw)==rec['predictions_sha256'] and rec['checkpoint_sha256']==models[mid]['checkpoint_sha256']
            with np.load(io.BytesIO(raw),allow_pickle=False) as a:
                p=a['predictions'].astype(np.float64);y=a['targets'].astype(np.float64)
                ids=a['demo_ids'];frames=a['frame_indices']
                assert p.shape==y.shape==(1026,7) and np.isfinite(p).all() and np.isfinite(y).all()
                assert np.allclose(((p-y)**2).sum(0),rec['squared_error_by_action'],rtol=1e-12,atol=1e-10)
                if common_target is None:common_target=y.copy();common_ids=ids.copy();common_frames=frames.copy()
                else:assert np.array_equal(y,common_target) and np.array_equal(ids,common_ids) and np.array_equal(frames,common_frames)
                loaded[mid]=dict(condition=rec['condition'],seed=int(models[mid]['seed']),prediction=p,record=rec)
    assert len(loaded)==12 and set(np.unique(common_target[:,6]))=={-1.,1.}
    ids=common_ids;frames=common_frames;target=common_target[:,6]
    demo_order=list(dict.fromkeys(ids.tolist()));events=[];relative=np.zeros(1026,dtype=int)
    for d in demo_order:
        mask=ids==d;y=target[mask];idx=np.flatnonzero(np.diff(y)!=0)+1
        assert len(idx)==1 and y[0]==-1 and y[-1]==1
        tau=int(idx[0]);assert np.array_equal(frames[mask],np.arange(mask.sum()))
        relative[mask]=frames[mask]-tau
        events.append(dict(demo=d,frames=int(mask.sum()),expert_close_frame=tau,rnn_offset_at_transition=tau%10))
    assert len(events)==20
    masks={'before':relative < -3,'transition':np.abs(relative)<=3,'after':relative > 3}
    assert np.all(sum(masks.values())==1)
    per_model=[];per_demo=[];event_predictions={};aligned={};reset_offsets=[]
    for mid,m in loaded.items():
        p=m['prediction'][:,6];error=(p-target)**2;all_mask=np.ones(1026,dtype=bool)
        row=dict(model_id=mid,condition=m['condition'],seed=m['seed'],overall=metrics(p,target,all_mask),
            open_target=metrics(p,target,target==-1),close_target=metrics(p,target,target==1),
            phases={k:metrics(p,target,v) for k,v in masks.items()},
            near_transition_sensitivity={},first_close_lags={},prediction_min=float(p.min()),prediction_max=float(p.max()))
        assert abs(row['overall']['gripper_mse']-m['record']['squared_error_by_action'][6]/1026)<1e-12
        assert abs(sum(row['phases'][k]['gripper_mse']*row['phases'][k]['frames'] for k in REGIONS)-error.sum())<1e-10
        for w in [1,3,5]:
            near=np.abs(relative)<=w
            row['near_transition_sensitivity'][str(w)]=dict(near=metrics(p,target,near),far=metrics(p,target,~near),
                near_share_of_squared_error=float(error[near].sum()/error.sum()),
                near_contribution_to_overall_mse=float(error[near].sum()/1026))
        for offset in range(10):reset_offsets.append(dict(model_id=mid,offset=offset,**metrics(p,target,frames%10==offset)))
        lags={r:[] for r in [1,3,5]};demo_predictions=[]
        for event in events:
            d=event['demo'];mask=ids==d;pred=p[mask];truth=target[mask];rel=relative[mask];tau=event['expert_close_frame']
            timing={}
            for run in [1,3,5]:
                first=first_positive_run(pred,run);lag=None if first is None else int(first-tau)
                timing[str(run)]=dict(first_frame=first,lag_frames=lag)
                if lag is not None:lags[run].append(lag)
            per_demo.append(dict(model_id=mid,condition=m['condition'],seed=m['seed'],demo=d,expert_close_frame=tau,
                **metrics(pred,truth,np.ones(len(pred),dtype=bool)),timing=timing))
            window=np.arange(-10,11);assert all(np.any(rel==v) for v in window)
            demo_predictions.append(np.array([pred[rel==v][0] for v in window]))
        for run,values in lags.items():
            row['first_close_lags'][str(run)]=dict(observed=len(values),missing=20-len(values),
                mean=float(np.mean(values)) if values else None,median=float(np.median(values)) if values else None,
                mean_absolute_lag=float(np.mean(np.abs(values))) if values else None,
                early=sum(v<0 for v in values),on_frame=sum(v==0 for v in values),late=sum(v>0 for v in values))
        aligned[mid]=np.stack(demo_predictions)
        event_predictions[mid]=dict(offsets=list(range(-10,11)),demo_order=demo_order,predictions=aligned[mid].tolist())
        per_model.append(row)
    groups=[]
    for c in CONDITIONS:
        rr=sorted([r for r in per_model if r['condition']==c],key=lambda r:r['seed'])
        group=dict(condition=c,label=LABELS[c],
            overall={k:stats(r['overall'][k] for r in rr) for k in ['gripper_mse','direction_error_rate','same_direction_error_contribution','wrong_direction_error_contribution']},
            phases={region:{k:stats(r['phases'][region][k] for r in rr) for k in ['gripper_mse','direction_error_rate']} for region in REGIONS},
            near_transition_error_share=stats(r['near_transition_sensitivity']['3']['near_share_of_squared_error'] for r in rr),
            opening_direction_error_rate=stats(r['open_target']['direction_error_rate'] for r in rr),
            closing_direction_error_rate=stats(r['close_target']['direction_error_rate'] for r in rr),
            first_close_lag_summary={str(run):dict(seed_mean_lags=[r['first_close_lags'][str(run)]['mean'] for r in rr],
                missing_total=sum(r['first_close_lags'][str(run)]['missing'] for r in rr)) for run in [1,3,5]})
        groups.append(group)
    lookup={r['model_id']:r for r in per_model};demo_lookup={(r['model_id'],r['demo']):r for r in per_demo}
    comparisons=[]
    for c in ['sigma002','sigma010']:
        seed_rows=[]
        for seed in [1,2,3]:
            a=lookup[f'{c}_seed{seed}'];b=lookup[f'shuffled_seed{seed}']
            parts={region:(a['phases'][region]['gripper_mse']-b['phases'][region]['gripper_mse'])*a['phases'][region]['frames']/1026 for region in REGIONS}
            delta=a['overall']['gripper_mse']-b['overall']['gripper_mse']
            assert abs(sum(parts.values())-delta)<1e-12
            diffs=[demo_lookup[(f'{c}_seed{seed}',d)]['gripper_mse']-demo_lookup[(f'shuffled_seed{seed}',d)]['gripper_mse'] for d in demo_order]
            seed_rows.append(dict(seed=seed,gripper_mse_difference=delta,
                direction_error_difference_pp=100*(a['overall']['direction_error_rate']-b['overall']['direction_error_rate']),
                additive_phase_mse_differences=parts,demos_higher_mse=sum(v>0 for v in diffs),demos_lower_mse=sum(v<0 for v in diffs)))
        dd=[]
        for d in demo_order:
            differences=[demo_lookup[(f'{c}_seed{s}',d)]['gripper_mse']-demo_lookup[(f'shuffled_seed{s}',d)]['gripper_mse'] for s in [1,2,3]]
            dd.append(dict(demo=d,mean_gripper_mse_difference=st.mean(differences),seed_differences=differences))
        comparisons.append(dict(condition=c,reference='shuffled',seeds=seed_rows,per_demo=dd,
            mean_difference=st.mean(r['gripper_mse_difference'] for r in seed_rows),
            mean_phase_contributions={k:st.mean(r['additive_phase_mse_differences'][k] for r in seed_rows) for k in REGIONS},
            demos_higher_seed_mean=sum(r['mean_gripper_mse_difference']>0 for r in dd),
            demos_lower_seed_mean=sum(r['mean_gripper_mse_difference']<0 for r in dd)))
    primary=next(c for c in comparisons if c['condition']=='sigma010')
    phase_fraction={k:v/primary['mean_difference'] for k,v in primary['mean_phase_contributions'].items()}
    window_sensitivity=[]
    for w in [1,3,5]:
        summary_window=dict(half_window=w,near_frames=int((np.abs(relative)<=w).sum()),conditions={})
        for c in CONDITIONS:
            rr=[lookup[f'{c}_seed{s}']['near_transition_sensitivity'][str(w)] for s in [1,2,3]]
            summary_window['conditions'][c]=dict(near_mse=stats(r['near']['gripper_mse'] for r in rr),
                near_direction_error=stats(r['near']['direction_error_rate'] for r in rr))
        summary_window['sigma010_minus_sigma005_near_mse']=stats(
            lookup[f'sigma010_seed{s}']['near_transition_sensitivity'][str(w)]['near']['gripper_mse']-
            lookup[f'shuffled_seed{s}']['near_transition_sensitivity'][str(w)]['near']['gripper_mse'] for s in [1,2,3])
        window_sensitivity.append(summary_window)
    event_map={e['demo']:e for e in events}
    demo_contributions=[dict(demo=d['demo'],frames=event_map[d['demo']]['frames'],
        additive_mse_difference=d['mean_gripper_mse_difference']*event_map[d['demo']]['frames']/1026,
        fraction_of_net_difference=d['mean_gripper_mse_difference']*event_map[d['demo']]['frames']/1026/primary['mean_difference']) for d in primary['per_demo']]
    leave_one_out=[]
    for demo in demo_order:
        keep=ids!=demo;differences=[]
        for seed in [1,2,3]:
            a=loaded[f'sigma010_seed{seed}']['prediction'][keep,6]
            b=loaded[f'shuffled_seed{seed}']['prediction'][keep,6];y=target[keep]
            differences.append(float(((a-y)**2).mean()-((b-y)**2).mean()))
        leave_one_out.append(dict(excluded_demo=demo,remaining_frames=int(keep.sum()),mean_difference=st.mean(differences),seed_differences=differences))
    ordered=sorted(primary['per_demo'],key=lambda r:r['mean_gripper_mse_difference'])
    examples=[dict(selection='largest_sigma010_minus_sigma005_MSE',**ordered[-1]),dict(selection='smallest_sigma010_minus_sigma005_MSE',**ordered[0])]
    common_mses={c:st.mean(float(((m['prediction']-common_target)**2).mean()) for m in loaded.values() if m['condition']==c) for c in CONDITIONS}
    total_difference=common_mses['sigma010']-common_mses['shuffled']
    grip_contribution=primary['mean_difference']/7
    report=dict(status='verified_saved_prediction_analysis_completed',source_archive=str(source),source_sha256=SOURCE_SHA,
        analysis_script_sha256=sha(Path(__file__).read_bytes()),rules=rules,frames=1026,demos=20,models=12,
        open_frames=int((target==-1).sum()),close_frames=int((target==1).sum()),phase_frames={k:int(v.sum()) for k,v in masks.items()},
        events=events,groups=groups,per_model=per_model,per_demo=per_demo,paired_comparisons=comparisons,
        sigma010_minus_sigma005_total_MSE_difference=total_difference,
        gripper_additive_contribution_to_total_MSE_difference=grip_contribution,
        gripper_fraction_of_net_total_MSE_difference=grip_contribution/total_difference,
        example_selection=examples,rnn_offset_metrics=reset_offsets,window_sensitivity=window_sensitivity,
        phase_fractions_of_sigma010_minus_sigma005_net_difference=phase_fraction,
        per_demo_contributions_to_sigma010_minus_sigma005_net_difference=demo_contributions,
        leave_one_demo_out_sensitivity=leave_one_out,
        limits=['Original development validation, post-hoc analysis',
                '20 demos and three training seeds; frames are correlated, no frame-level significance tests',
                'Predictions use expert observations, not actual rollout states or measured physical gripper positions',
                'RNN resets every 10-frame chunk; joined traces are not continuous recurrent inference',
                'Command sign matters in PandaGripper; continuous MSE magnitude is not a direct physical opening/closing error',
                'Timing and sign metrics describe offline outputs and do not establish causes of rollout failures',
                'Selected examples are extremes for illustration, not unbiased evidence',
                'Near-transition MSE ranking reverses for half-window 1 versus 3/5; no window-independent inferiority claim',
                'Net error difference can be concentrated in a small number of demonstrations'])
    for name,data in [('verified_gripper_analysis.json',report),('event_aligned_predictions.json',event_predictions)]:
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plot(out,report,loaded,common_target,ids,frames,aligned)
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(dict(output=str(out),phase_frames=report['phase_frames'],groups=groups,comparisons=comparisons,examples=examples),ensure_ascii=False,indent=2))


def plot(out,report,loaded,truth,ids,frames,aligned):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    plt.rcParams.update({'font.family':FontProperties(fname=r'C:\Windows\Fonts\malgun.ttf').get_name(),
                         'axes.unicode_minus':False,'font.size':10})
    groups=report['groups'];x=np.arange(3);w=.19
    fig,axes=plt.subplots(1,2,figsize=(13,5.8))
    for k,g in enumerate(groups):
        c=g['condition'];xx=x+(k-1.5)*w
        for ax,metric,mult in [(axes[0],'gripper_mse',1),(axes[1],'direction_error_rate',100)]:
            yy=[g['phases'][r][metric]['mean']*mult for r in REGIONS]
            ax.bar(xx,yy,w,color=COLORS[c],alpha=.85,label=LABELS[c])
            for j,r in enumerate(REGIONS):
                ax.scatter(xx[j]+np.array([-.035,0,.035]),np.array(g['phases'][r][metric]['values'])*mult,c='#222222',s=12,zorder=4)
    for ax in axes:
        ax.set_xticks(x,['전환 이전\n671프레임','전환 ±3\n140프레임','전환 이후\n215프레임'])
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    axes[0].set_title('그리퍼 명령의 연속값 MSE');axes[0].set_ylabel('MSE')
    axes[1].set_title('그리퍼 명령의 방향 불일치');axes[1].set_ylabel('방향 불일치율 (%)')
    axes[0].legend(ncol=2,frameon=False)
    fig.suptitle('전문가의 닫기 명령 전환을 기준으로 나눈 오차',fontsize=15)
    fig.text(.5,.025,'막대: seed 3개 평균 · 점: 각 seed · 원본 검증 시연 20개 · 전문가 관측에 대한 10프레임 분할 예측',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.09,1,.93));fig.savefig(out/'그리퍼_구간별_오차.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.8));offsets=np.arange(-10,11)
    ax.step(offsets,np.where(offsets<0,-1,1),where='post',color='black',lw=2.5,label='전문가 명령')
    for c in CONDITIONS:
        curves=np.stack([aligned[f'{c}_seed{s}'].mean(0) for s in [1,2,3]])
        ax.plot(offsets,curves.mean(0),color=COLORS[c],label=LABELS[c],lw=2)
        ax.fill_between(offsets,curves.min(0),curves.max(0),color=COLORS[c],alpha=.12)
    ax.axvline(0,color='black',ls=':',alpha=.5);ax.axhline(0,color='grey',lw=.8)
    ax.set_xlabel('전문가의 닫기 전환 기준 상대 프레임 (0 = 전환)');ax.set_ylabel('예측 그리퍼 명령 (음수: 열기 / 양수: 닫기)')
    ax.set_title('닫기 전환 전후의 평균 명령 예측',fontsize=15);ax.legend(ncol=2,frameon=False);ax.grid(alpha=.2)
    fig.text(.5,.025,'선: 시연 20개·seed 3개 평균 · 음영: seed 최솟값~최댓값 (신뢰구간 아님) · 10프레임 분할 예측',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,1));fig.savefig(out/'그리퍼_전환시점_평균예측.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13,9.5),sharey=True)
    for column,example in enumerate(report['example_selection']):
        d=example['demo'];mask=ids==d;t=frames[mask];y=truth[mask,6]
        tau=next(e['expert_close_frame'] for e in report['events'] if e['demo']==d)
        for row,seed in enumerate([1,2,3]):
            ax=axes[row,column];ax.step(t,y,where='post',c='black',lw=2,label='전문가')
            for c in CONDITIONS[1:]:ax.plot(t,loaded[f'{c}_seed{seed}']['prediction'][mask,6],c=COLORS[c],label=LABELS[c])
            for b in range(10,len(t),10):ax.axvline(b,c='grey',ls=':',alpha=.28)
            ax.axvline(tau,c='black',ls='--',alpha=.7);ax.axhline(0,c='grey',lw=.5);ax.set_title(f'{d} / seed {seed}');ax.set_ylabel('그리퍼 명령')
            if row==2:ax.set_xlabel('시연 내 프레임')
    axes[0,0].legend(ncol=4,fontsize=8,loc='lower left')
    fig.suptitle('대조 사례: σ=0.10과 0.05의 시연별 평균 MSE 차이가 가장 큰 경우와 작은 경우',fontsize=13)
    fig.text(.5,.02,'검은 점선: 전문가 닫기 전환 · 회색 점선: RNN 분할 경계 · 설명용으로 선택한 극단 사례이며 전체 경향은 집계 결과로 판단',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.95));fig.savefig(out/'그리퍼_명령예측_대조사례.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,5))
    for i,seed in enumerate([1,2,3]):
        ax.plot([r['half_window'] for r in report['window_sensitivity']],
            [r['sigma010_minus_sigma005_near_mse']['values'][i] for r in report['window_sensitivity']],marker='o',label=f'seed {seed}')
    ax.axhline(0,c='black',lw=1);ax.set_xticks([1,3,5],['전환 ±1','전환 ±3','전환 ±5'])
    ax.set_ylabel('그리퍼 MSE 차이 (σ=0.10 - σ=0.05)');ax.set_title('분석 범위에 따른 전환 구간의 오차 비교',fontsize=14)
    ax.legend(frameon=False);ax.grid(alpha=.2)
    fig.text(.5,.025,'양수: σ=0.10의 오차가 큼 · 음수: σ=0.05의 오차가 큼 · 창 크기에 따라 순위가 달라짐',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,1));fig.savefig(out/'그리퍼_전환구간_범위민감도.png',dpi=210);plt.close(fig)


if __name__=='__main__':main()
