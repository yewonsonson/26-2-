"""Audit the 1800-rollout mixed/shuffled comparison and write meeting notes."""
import argparse
import copy
import csv
import hashlib
import io
import json
import math
import statistics as stats
import sys
import zipfile
from collections import Counter
from datetime import datetime,timedelta
from pathlib import Path

from analyze_brightness_order_training import parse_log

MODES=('shuffled','mixed_direction')
NAMES=dict(shuffled='무작위 순서',mixed_direction='방향 혼합')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--mixed-training',type=Path,required=True)
    p.add_argument('--parent-training',type=Path,required=True);p.add_argument('--previous-evaluation',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--plot-dependencies',type=Path)
    args=p.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    digest=lambda b:hashlib.sha256(b).hexdigest()
    seed_rows=[];groups=[];training_mse={};changing=[];paired={}
    with zipfile.ZipFile(args.archive) as z,zipfile.ZipFile(args.mixed_training) as mixed,zipfile.ZipFile(args.parent_training) as parent,zipfile.ZipFile(args.previous_evaluation) as previous:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        prefix=next(n for n in z.namelist() if n.endswith('/summary.json')).rsplit('/',1)[0]+'/'
        mp=next(n for n in mixed.namelist() if n.endswith('/manifest.json')).rsplit('/',1)[0]+'/'
        pp=next(n for n in parent.namelist() if n.endswith('/collection_audit.json')).rsplit('/',1)[0]+'/'
        ep=next(n for n in previous.namelist() if n.endswith('/summary.json')).rsplit('/',1)[0]+'/'
        read=lambda name:z.read(prefix+name)
        m=json.loads(read('run_manifest.json'));s=json.loads(read('summary.json'));ref=json.loads(read('frozen_reference.json'));configs=json.loads(read('training_configs.json'))
        old=json.loads(previous.read(ep+'summary.json'));old_manifest=json.loads(previous.read(ep+'run_manifest.json'))
        dataset_manifest=json.loads(mixed.read(mp+'manifest.json'))
        assert m['status']==s['status']=='completed' and m['phase']==s['phase']=='main'
        assert m['planned_rollouts']==m['completed_rollouts']==s['completed_rollouts']==1800
        assert m['unique_initial_cases']==s['unique_initial_cases']==50 and m['repeats']==s['repeats']==3
        assert digest(read('frozen_reference.json'))==m['reference_sha256']
        assert digest(read('training_manifest.json'))==m['training_manifest_sha256']==ref['training_manifest_sha256']
        assert read('training_manifest.json')==mixed.read(mp+'manifest.json')
        assert ref['parent_manifest_sha256']==digest(parent.read(pp+'manifest.json'))
        assert m['initial_archive_sha256']==ref['initial_archive_sha256']==old_manifest['initial_archive_sha256']
        assert m['runtime']==ref['runtime']==old_manifest['runtime']
        assert m['cases']==ref['cases']==old_manifest['cases']
        models=m['models'];labels=list(models);cases=[c['case_id'] for c in m['cases']]
        assert len(labels)==6 and len(cases)==len(set(cases))==50
        rows=list(csv.DictReader(io.StringIO(read('episode_results.csv').decode('utf-8-sig'))))
        keys=[(int(r['repeat']),r['model'],r['case_id'],float(r['factor'])) for r in rows]
        expected={(r,f'{mode}_seed{seed}',c,factor) for r in (1,2,3) for mode in MODES for seed in (1,2,3) for c in cases for factor in (1.,.8)}
        assert len(rows)==len(keys)==len(set(keys))==1800 and set(keys)==expected
        assert keys==[(x['repeat'],x['model'],x['case_id'],x['factor']) for x in m['plan']]
        assert [int(r['sequence']) for r in rows]==list(range(1,1801))
        for r in rows:
            assert r['condition']==models[r['model']]['condition'] and int(r['training_seed'])==models[r['model']]['training_seed']
            assert float(r['state_restore_max_abs_error'])==0 and int(r['input_transform_checks'])==int(r['steps'])
            assert r['success'] in ('0','1') and 1<=int(r['steps'])<=400
            assert r['termination']==('success' if r['success']=='1' else 'horizon')
            if r['success']=='0':assert int(r['steps'])==400
            if float(r['factor'])==1.:assert r['raw_initial_observation_sha256']==r['transformed_initial_observation_sha256']
            for key in ('return','mean_raw_pixel','mean_policy_input_pixel','episode_seconds_excluding_reset'):assert math.isfinite(float(r[key]))
            assert int(r['initial_rgb_max_channel_difference'])<=1 and float(r['initial_rgb_changed_fraction'])<=.001
        assert all(model['environment_metadata']==models[labels[0]]['environment_metadata'] for model in models.values())
        for seed in (1,2,3):
            new_record=json.loads(mixed.read(mp+f'main_seed{seed}_completed.json'))
            old_record=json.loads(parent.read(pp+f'main_seed{seed}_completed.json'))
            original=next(r for r in old_record['runs'] if r['mode']=='shuffled')
            for mode,archive,source_prefix,record,cfg_name,log_name in (
                ('shuffled',parent,pp,original,f'shuffled_seed{seed}.json',f'logs/main_shuffled_seed{seed}.log'),
                ('mixed_direction',mixed,mp,new_record,f'mixed_seed{seed}.json',f'logs/main_mixed_seed{seed}.log')):
                label=f'{mode}_seed{seed}';model=models[label]
                assert model['sha256']==ref['models'][label]['sha256']==record['checkpoint_sha256']
                assert model['path']==record['checkpoint']
                cb=archive.read(source_prefix+cfg_name)
                assert digest(cb)==model['config_sha256']==record['config_sha256']
                cfg,records=parse_log(archive.read(source_prefix+log_name).decode('utf-8'))
                assert cfg==json.loads(cb)==configs[label]
                training_mse[label]=records['Validation'][50]['Loss']
            def normalized(config):
                c=copy.deepcopy(config);c['experiment'].pop('name');c['train'].pop('data');c['train'].pop('output_dir');return c
            assert normalized(configs[f'shuffled_seed{seed}'])==normalized(configs[f'mixed_direction_seed{seed}'])
        index=dict(zip(keys,rows))
        for mode in MODES:
            for seed in (1,2,3):
                label=f'{mode}_seed{seed}';paired[label]=[]
                for factor in (1.,.8):
                    counts=[sum(int(index[(r,label,c,factor)]['success']) for c in cases) for r in (1,2,3)]
                    rate=sum(counts)/150;reported=s['models'][label]['by_factor'][str(factor)]
                    assert counts==reported['successes_by_repeat'] and math.isclose(rate,reported['mean_success_rate'],abs_tol=1e-12)
                    patterns={c:[int(index[(r,label,c,factor)]['success']) for r in (1,2,3)] for c in cases}
                    flips={c:p for c,p in patterns.items() if len(set(p))>1}
                    assert sorted(flips)==sorted(reported['cases_with_changing_success'])
                    assert {c:sum(p) for c,p in patterns.items()}==reported['successes_out_of_repeats_by_case']
                    changing.extend(dict(model=label,factor=factor,case=c,pattern=p) for c,p in flips.items())
                    seed_rows.append(dict(condition=mode,training_seed=seed,factor=factor,repeat1_success=counts[0],repeat2_success=counts[1],repeat3_success=counts[2],
                                          total_successes=sum(counts),rollouts=150,unique_cases=50,mean_success_rate=rate,variable_cases=len(flips),validation_mse=training_mse[label]))
                for r in (1,2,3):
                    transition=Counter((int(index[(r,label,c,1.)]['success']),int(index[(r,label,c,.8)]['success'])) for c in cases)
                    entry=dict(repeat=r,clean_successes=transition[(1,0)]+transition[(1,1)],dark_successes=transition[(0,1)]+transition[(1,1)],
                               dark_minus_clean_percentage_points=100*(transition[(0,1)]-transition[(1,0)])/50,lost_successes=transition[(1,0)],gained_successes=transition[(0,1)])
                    assert entry==s['models'][label]['paired_clean_dark_by_repeat'][r-1];paired[label].append(entry)
            for factor in (1.,.8):
                selected=[r for r in seed_rows if r['condition']==mode and r['factor']==factor]
                rates=[r['mean_success_rate'] for r in selected];g=dict(condition=mode,factor=factor,seed_rates=rates,mean_success_rate=stats.mean(rates),sample_sd_across_seeds=stats.stdev(rates),
                    total_successes=sum(r['total_successes'] for r in selected),total_rollouts=450,unique_cases=50)
                reported=s['conditions'][mode]['by_factor'][str(factor)]
                assert math.isclose(g['mean_success_rate'],reported['mean_success_rate'],abs_tol=1e-12)
                assert math.isclose(g['sample_sd_across_seeds'],reported['sample_sd_across_training_seeds'],abs_tol=1e-12)
                assert all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(rates,reported['seed_mean_success_rates']))
                groups.append(g)
        jitter=[{k:r[k] for k in ('model','case_id','repeat','factor','initial_rgb_changed_pixels','initial_rgb_max_channel_difference')} for r in rows if r['initial_rgb_exact']!='True']
        assert len(jitter)==s['small_initial_rgb_variation_rows']
        logname=next(n for n in z.namelist() if n.endswith('.log'));log=z.read(logname).decode('utf-8',errors='replace')
        assert 'ORDER_EVALUATION_MAIN_COMPLETED' in log and 'Traceback (most recent call last)' not in log
    get=lambda mode,factor:next(g for g in groups if g['condition']==mode and g['factor']==factor)
    sr=lambda mode,seed,factor:next(r for r in seed_rows if r['condition']==mode and r['training_seed']==seed and r['factor']==factor)
    differences=[dict(training_seed=seed,factor=factor,mixed_minus_shuffled_percentage_points=100*(sr('mixed_direction',seed,factor)['mean_success_rate']-sr('shuffled',seed,factor)['mean_success_rate'])) for seed in (1,2,3) for factor in (1.,.8)]
    duration=(datetime.fromisoformat(m['finished_utc'])-datetime.fromisoformat(m['started_utc'])).total_seconds()
    report=dict(source_zip=str(args.archive.resolve()),source_sha256=digest(args.archive.read_bytes()),status='completed',rollouts=1800,unique_cases=50,training_seeds=3,repeats=3,
                missing=0,duplicates=0,actual_order_matches_plan=True,max_state_restore_error=0.,all_input_check_counts_match=True,
                termination_counts=dict(Counter(r['termination'] for r in rows)),initial_rgb_variations=jitter,variable_success_groups=changing,
                groups=groups,seed_metrics=seed_rows,mixed_minus_control=differences,paired_clean_dark=paired,duration_seconds=duration,
                start_kst=(datetime.fromisoformat(m['started_utc'])+timedelta(hours=9)).strftime('%Y-%m-%d %H:%M:%S'),
                finish_kst=(datetime.fromisoformat(m['finished_utc'])+timedelta(hours=9)).strftime('%Y-%m-%d %H:%M:%S'),
                previous_stage_conditions=old['conditions'],dataset_manifest=dataset_manifest,
                audit_scope='Independent CSV/plan/count/summary/config/source-record comparisons. Weights/HDF5 absent locally; server hash-verification records matched.')
    (out/'verified_mixed_evaluation_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,data in [('seed_success_rates_verified.csv',seed_rows),('condition_comparison.csv',groups),('mixed_minus_control.csv',differences)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    if args.plot_dependencies:sys.path.insert(0,str(args.plot_dependencies.resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(shuffled='#2563eb',mixed_direction='#059669')
    fig,axs=plt.subplots(2,2,figsize=(11.5,8),constrained_layout=True)
    for x,mode in enumerate(MODES):
        for offset,factor,hatch in ((-.19,1.,None),(.19,.8,'///')):
            g=get(mode,factor);mean=g['mean_success_rate']
            axs[0,0].bar(x+offset,mean,width=.34,color=colors[mode],alpha=.8,hatch=hatch,edgecolor='white')
            for dx,value in zip((-.07,0,.07),g['seed_rates']):axs[0,0].scatter(x+offset+dx,value,color='black',s=24,zorder=4)
            axs[0,0].text(x+offset,mean-.09,f'{mean:.1%}',ha='center',color='white',fontweight='bold',fontsize=10)
    axs[0,0].set(title='Current run: task success mean and seed points',ylabel='Success rate',xticks=[0,1],xticklabels=['shuffled','mixed direction'],ylim=(0,1.05))
    axs[0,0].text(.02,.98,'Solid: clean 1.0 / Hatched: dark 0.8',transform=axs[0,0].transAxes,va='top',fontsize=9)
    for offset,factor,color in ((-.15,1.,'#475569'),(.15,.8,'#d97706')):
        vals=[next(d['mixed_minus_shuffled_percentage_points'] for d in differences if d['training_seed']==seed and d['factor']==factor) for seed in (1,2,3)]
        axs[0,1].bar([i+offset for i in (1,2,3)],vals,width=.28,color=color,label=f'factor {factor}')
        for i,value in zip((1,2,3),vals):axs[0,1].annotate(f'{value:+.1f}',(i+offset,value),xytext=(0,4 if value>=0 else -12),textcoords='offset points',ha='center',fontsize=9)
    axs[0,1].axhline(0,color='gray',lw=.8);axs[0,1].set(title='Mixed minus shuffled within training-seed number',ylabel='Success difference (percentage points)',xlabel='Training seed',xticks=[1,2,3]);axs[0,1].legend(fontsize=8);axs[0,1].margins(y=.2)
    for ax,factor,title in ((axs[1,0],1.,'Clean success vs original clean validation MSE'),(axs[1,1],.8,'Dark success vs original clean validation MSE')):
        for mode in MODES:
            for seed in (1,2,3):
                row=sr(mode,seed,factor);ax.scatter(row['validation_mse'],row['mean_success_rate'],color=colors[mode],label=mode if seed==1 else None,s=40)
                xy=(row['validation_mse'],row['mean_success_rate']);shift=(-10,7) if mode=='shuffled' and seed==3 else ((6,-13) if mode=='shuffled' and seed==1 else (5,4))
                ax.annotate(str(seed),xy,xytext=shift,textcoords='offset points',fontsize=9)
        ax.set(title=title,xlabel='Clean validation MSE at epoch 50',ylabel='Task success rate',ylim=(.4,.95));ax.legend(fontsize=8)
    for ax in axs.flat:ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Mixed-direction candidate vs frozen shuffled controls / Lift PH\n6 policies x 50 shared development states x 2 brightness factors x 3 repeats = 1800 rollouts',fontsize=12)
    fig.savefig(out/'mixed_direction_success_comparison.png',dpi=170);fig.savefig(out/'mixed_direction_success_comparison.svg');plt.close(fig)
    lines=['# 방향 혼합 vs 무작위 — 성공률 분석','','실험·분석 기준일: 2026-11-11 (한국 시간). 새 서버 작업 없이 다운로드된 결과를 분석했다.','',
           '## 1. 실행 확인','',f'본 평가 1,800회가 모두 완료됐고 누락·중복이 없었다. 실행 계획과 순서, 모델·설정 신원, 초기 상태 archive, 학습 기록을 교차 확인했다. 시간은 {report["start_kst"]}~{report["finish_kst"]}, 약 {duration/60:.1f}분이다.',
           f'물리 상태 복원 오차는 모두 0, 입력 변환 검사 횟수는 각 실행 step 수와 일치했다. 성공 {report["termination_counts"]["success"]}회·실패 {report["termination_counts"]["horizon"]}회이며 실패는 모두 400 step 제한 종료였다. 초기 RGB 차이 {len(jitter)}회는 사전 허용 범위 안이었다. 모델 가중치와 HDF5 자체는 ZIP에 없어 로컬에서 재해시한 것은 아니며 서버 검사 기록의 신원을 검증했다.','',
           '## 2. 이번 실행 안의 직접 비교','',
           '| 조건 | 기본 성공률 | 기본 seed SD(%p) | 어두움 성공률 | 어두움 seed SD(%p) |','|---|---:|---:|---:|---:|']
    for mode in MODES:
        a,b=get(mode,1.),get(mode,.8);lines.append(f'| {NAMES[mode]} | {a["mean_success_rate"]:.1%} | {100*a["sample_sd_across_seeds"]:.1f} | {b["mean_success_rate"]:.1%} | {100*b["sample_sd_across_seeds"]:.1f} |')
    lines+=['','혼합−무작위 평균 차이는 기본 −1.6%p, 어두움 −4.2%p다. 혼합이 평균적으로 무작위를 넘지는 않았다. 숫자가 비슷한 범위라는 기술적 설명은 가능하지만 통계적 동등성·비열등성·우월성이 검증된 것은 아니다. SD는 세 학습 seed의 표본 표준편차이며 신뢰구간이 아니다.','',
            '| 학습 seed | 무작위 기본/어두움 | 혼합 기본/어두움 | 혼합−무작위 기본/어두움(%p) |','|---|---|---|---|']
    for seed in (1,2,3):
        a,b=sr('shuffled',seed,1.),sr('shuffled',seed,.8);c,d=sr('mixed_direction',seed,1.),sr('mixed_direction',seed,.8)
        lines.append(f'| {seed} | {a["mean_success_rate"]:.1%} / {b["mean_success_rate"]:.1%} | {c["mean_success_rate"]:.1%} / {d["mean_success_rate"]:.1%} | {100*(c["mean_success_rate"]-a["mean_success_rate"]):+.1f} / {100*(d["mean_success_rate"]-b["mean_success_rate"]):+.1f} |')
    lines+=['','혼합은 seed 2의 기본 밝기에서 +14.0%p, seed 3의 어두움에서 +0.7%p였으나 다른 조합에서는 무작위보다 낮았다. 한 seed의 유리한 조건만 골라 혼합이 더 좋다고 설명하지 않는다. 혼합의 기본 밝기 seed SD는 더 작았지만 어두움 SD는 더 컸으므로 전반적인 안정성 향상으로 단정하지 않는다.','',
            '## 3. 앞선 단방향 실험과 연결','',
            '앞선 2,700회에서 밝아짐은 기본 32.7%·어두움 20.0%, 어두워짐은 0.2%·0.0%였다. 이번 혼합은 70.0%·72.9%로 모든 seed에서 두 밝기 모두 일정한 성공을 보였다. 이는 한 방향 조건의 극단적 저성과가 혼합 조건에서는 그대로 나타나지 않았다는 관찰이다. 다만 단방향 두 조건은 이번 1,800회에 동시 평가한 대조군이 아니므로, 현재 실행 안의 직접 비교인 무작위 vs 혼합과 구분한다.',
            '무작위는 같은 체크포인트를 재사용했다. 이전 72.4%/77.3%와 현재 71.6%/77.1%의 차이는 재학습 효과가 아니다. 실행 순서/내부 이력과 비결정성 등이 남을 수 있으며, 정확히 같은 성공표시를 강제하지 않고 이번 실행의 대조군 수치를 사용한다.','',
            '## 4. 연구적 의미와 한계','',
            '동일 밝기 계수 pool을 유지한 상태에서 시연별 방향의 다양성을 포함한 후보가 작업 수행을 확보했다. 혼합의 평균 인접 계수 변화량은 약 0.003725, 무작위는 약 0.050331로 약 13.5배 차이가 있다. 따라서 이 설정에서는 큰 프레임 간 무작위 변화가 있는 조건만 작업 성능을 확보한 것은 아니었다. 혼합의 높은 성능이 어떤 내부 메커니즘으로 생겼는지는 증명하지 않았다.',
            '앞선 12회 진단에서 어두워짐 seed 2가 기본 입력에서는 열기만 출력하고 어두움에서는 처음부터 닫기를 출력한 것은 밝기–작업 단계 결합을 의심할 단서였다. 혼합 결과는 방향 다양성을 검토할 실증 근거를 추가하지만, 그 원인이 확정됐다고 쓰지 않는다. 실제 시연 행동과 밝기/진행 단계의 상관은 별도 분석하지 않았다.',
            '연구 범위는 Lift 한 작업, 고정 증강 pool 하나, 학습 seed 3개, 같은 개발 초기 상태 50개, 평가 밝기 1.0/0.8이다. 미관측 조명·다른 작업·실제 로봇 일반화와 통계적 동등성을 주장하지 않는다. 450회/조건/밝기 실행은 독립 초기 상태 450개가 아니다.',
            '## 5. MSE 해석','',
            '혼합 검증 MSE 평균은 0.05641로 무작위 0.04338보다 컸다. 이번 평균 성공률도 무작위가 높았지만 개별 seed의 순위가 일치하는 것은 아니다. 혼합 seed 3은 검증 MSE 0.06919로 가장 컸는데 어두운 입력 성공률은 80.0%로 가장 높았고, seed 2는 MSE 0.04952로 가장 작았지만 어두운 성공률은 59.3%로 가장 낮았다. 원본 오프라인 행동 MSE만으로 어두운 입력의 작업 강건성을 판단하지 않는다.','',
            '![혼합과 무작위 직접 비교](mixed_direction_success_comparison.png)','',
            '왼쪽 위: 평균 성공률과 개별 seed(검은 점), 일반 막대=기본·빗금=어두움. 오른쪽 위: seed별 혼합−무작위 차이. 아래: 모델별 원본 검증 MSE와 이번 작업 성공률. 숫자는 학습 seed다.','',
            '## 6. 노션용 기록','',
            '방향 혼합 모델 3개와 기존 무작위 모델 3개를 공통 초기 상태 50개·밝기 1.0/0.8·각 3회 반복으로 함께 평가하여 총 1,800회를 완료하였다. 평균 성공률은 혼합이 기본 70.0%·어두움 72.9%, 무작위가 71.6%·77.1%였다. 혼합은 이번 직접 비교에서 무작위를 평균적으로 넘지는 않았지만, 앞선 한 방향 조건의 낮은 성능과 달리 세 학습 seed 모두에서 작업을 수행하였다. 혼합과 무작위의 차이는 seed 및 밝기에 따라 달랐고, 통계적 동등성이나 일반적인 최적성을 주장하지 않는다. 밝기 계수의 분포뿐 아니라 시연별 방향 구성도 성능과 관련될 수 있다는 결과로 정리한다.','',
            f'원본 ZIP: `{args.archive.resolve()}`',f'SHA-256: `{report["source_sha256"]}`']
    (out/'방향혼합_성공률분석_2026-11-11.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Consolidated meeting notes deliberately keep evaluation waves separate.
    meeting=['# 2026-11-12 면담 준비 — 실험 전체 정리','','작성 기준: 2026-11-11. 아래는 실제 완료 기록에 근거하며 이후 실험 계획과 구분했다.','',
             '## 1. 연구 질문을 한 문장으로','','같은 밝기 계수 목록을 사용하더라도, 시연 안에서의 배치 순서와 시연 사이의 방향 구성이 로봇 모방학습 정책의 행동 예측과 작업 성공률에 어떤 차이를 만드는가?','',
             '## 2. 무엇을 고정하고 무엇을 바꿨나','','공개 Lift PH 시연 200개를 학습 180개·검증 20개로 유지했다. 학습 시연마다 복제본 3개를 만들어 조건별 540개로 구성하고, 같은 복제본에 사용할 계수 목록을 공유했다. 계수는 절단 전 N(0.9,0.05²)에서 0.8~1.0을 재추출한 값이다. 실측 평균 0.899903·표준편차 0.044004이며 정규분포의 원래 지정값과 구분한다.',
             '바꾼 조건은 무작위 순열, 오름차순(밝아짐), 내림차순(어두워짐), 시연 복제본별 두 방향 혼합이다. 프레임/행동 자체의 순서는 유지했다. 혼합은 방향별 시연 수 270/270이고 프레임 수는 12,972/12,948이다. 같은 계수 목록이어도 원본 프레임과 계수의 대응 및 작업 단계별 노출은 달라진다.',
             '정책은 이미지 84×84와 손끝 위치·자세·그리퍼 관측을 받는 BC-RNN이다. ResNet18Conv, LSTM hidden 128·1 layer, sequence 10, batch 8, LR 1e-4, 모델당 50×100=5,000 업데이트를 사용했다. 50 epoch는 전체 자료를 50번 봤다는 뜻이 아니다. 모델 입력에 블록 정답 위치를 넣지 않았다.',
             '실제 사용한 실험 기반은 robomimic/robosuite·MuJoCo·회사 DGX Spark GPU다. 현재 결과를 RoboSplat/3DGS 증강 재현 성과나 실제 로봇 실험으로 표현하지 않는다.','',
             '## 3. 실제 진행 순서','','| 단계 | 한 일 | 확인한 내용 |','|---|---|---|',
             '| 정식 순서 비교 | 3조건×3학습 seed의 모델 9개 학습, 2,700회 평가 | 같은 계수 분포라도 배치에 따라 성능 차이 |',
             '| 제한된 실패 진단 | seed 2 모델 3개·선정 사례 2개·밝기 2개 =12회 | 접근/그리퍼 명령 양상 차이 관찰 |',
             '| 방향 혼합 추가 | 같은 pool에서 혼합 시연 540개 구성, 새 모델 3개 학습 | 원본 검증 MSE 평균 0.05641 |',
             '| 혼합 직접 비교 | 새 혼합 3개+기존 무작위 3개, 1,800회 평가 | 혼합 70.0/72.9%, 무작위 71.6/77.1% |',
             '이 정식 순서 비교와 혼합 단계에서 학습한 서로 다른 모델은 12개다. 무작위 3개를 재학습한 것이 아니다. 정식 평가 실행 수는 두 묶음 합계 4,500회지만 같은 초기 상태 50개를 재사용했고 무작위 모델도 재평가했으므로 4,500개의 독립 사례로 세지 않는다. 12회 진단과 연결검사 36·24회는 본 성능 집계에 합산하지 않았다. 초기 밝기 대응 예비 실험은 이 표와 별개다.','',
             '## 4. 결과표 A — 첫 정식 순서 비교(2,700회)','','| 조건 | 기본 | 어두움 |','|---|---:|---:|',
             '| 무작위 | 72.4% | 77.3% |','| 밝아짐 | 32.7% | 20.0% |','| 어두워짐 | 0.2% | 0.0% |',
             '밝아짐의 어두운 성공률은 seed별 60%·0%·0%로 평균 20%만으로 설명하면 불안정성이 가려진다. 모든 조건의 평균 MSE 순위와 성공률 순위는 일치했지만, 개별 seed의 MSE가 성공률을 정밀하게 예측하지는 못했다.','',
             '## 5. 12회 진단에서 관찰한 사실과 가설','','선정한 demo_0·demo_3에서 무작위 seed 2는 두 밝기 모두 성공했다. 어두워짐 seed 2는 기본 밝기에서 블록 부근까지 갔지만 400 step 내내 열기 명령만 냈다. 같은 시작 상태의 0.8 입력에서는 첫 명령부터 닫기를 출력하고 접근하지 못했다. 밝아짐은 접근 실패와 접근 후 들기 미완료가 함께 있었다.',
             '가설: 단조 변화에서 밝기와 작업 단계가 결합되어 밝기를 진행 단계의 단서로 학습했을 수 있다. 다만 두 사례·한 학습 seed의 정성 진단이고 접촉/파지 판정은 기록하지 않았으며, 정답 시연 단계와 밝기 관계도 직접 측정하지 않았다. 실패의 근본 원인으로 확정하지 않는다.','',
             '## 6. 결과표 B — 혼합과 무작위의 이번 직접 비교(1,800회)','','| 조건 | 기본 | 어두움 |','|---|---:|---:|',
             '| 기존 무작위 모델 재평가 | 71.6% | 77.1% |','| 새 방향 혼합 | 70.0% | 72.9% |',
             '혼합−무작위는 −1.6%p·−4.2%p다. 우월성이나 동등성을 검증한 결과는 아니다. 혼합 seed별 기본/어두움은 76.7/79.3%, 69.3/59.3%, 64.0/80.0%다. 모든 seed에서 두 밝기 모두 작업 성공을 확보했지만 조건별 seed 변동이 남았다.',
             '무작위 모델은 같은 가중치인데 이전 평균과 조금 달라졌다. 새 학습 효과가 아니며 이전 수치를 이번 대조군 대신 쓰지 않는다. 밝아짐·어두워짐은 이번 묶음에 재평가하지 않았으므로 그 조건들과의 비교는 앞선 실행을 참조하는 맥락 비교다.','',
             '## 7. 이번 연구에서 말할 핵심','','① 같은 계수 분포를 맞추는 것만으로 정책 성능이 같아지지는 않았다. 시연 안의 순서와 시연 간 방향 구성도 고려할 필요가 있었다.',
             '② 한 방향에서 저성과가 나타났던 설정에서도 두 방향을 함께 포함한 조건은 높은 수행 수준을 보였다. 혼합의 프레임 간 계수 변화량은 작으므로 큰 무작위 변화만이 성능 확보의 유일한 관찰 조건은 아니었다.',
             '③ 현재 직접 비교에서 무작위가 평균적으로 높았다. 혼합을 더 좋은 방법 또는 통계적으로 같은 방법이라고 결론 내리지 않는다.',
             '④ MSE는 보조 지표이고 실제 rollout 성공률을 함께 봐야 했다. 학습 seed와 같은 모델의 평가 반복도 구분해야 했다.','',
             '## 8. 아직 하지 않은 것','','Gaussian 평균·분산 변화, 다른 작업, 새로운 독립 최종 평가 상태, 실제 로봇, 3DGS/RoboSplat 실행, BC-MLP와의 이력 효과 비교, 자동 최적 스케줄 탐색은 아직 하지 않았다. 선행연구 대비 독창성도 별도 검토해야 한다. 현재 기여는 통제된 실증 비교와 진단 단서, 후속 혼합 조건의 검증으로 설명한다.','',
             '## 9. 면담 1분 설명','','“같은 밝기 계수 목록을 사용하되 적용 순서를 바꿔 BC-RNN을 학습했습니다. 세 학습 seed에서 총 9개 모델을 만들고 같은 초기 상태 50개에서 기본/어두운 입력을 각각 세 번 평가했습니다. 무작위는 약 72/77%였고, 한 방향 조건은 더 낮았습니다. 실패 사례를 12회 진단하니 어두워짐 모델의 그리퍼 명령이 밝기에 따라 달라지는 모습을 관찰했습니다. 그래서 같은 계수 pool을 유지한 채 두 방향을 함께 학습하는 조건을 추가했습니다. 새 혼합 모델은 이번 직접 비교에서 기본 70%, 어두움 약 73%였고, 같이 평가한 무작위는 약 72/77%였습니다. 혼합이 무작위를 넘지는 않았지만 한 방향 조건의 취약성이 혼합에서는 그대로 나타나지 않았습니다. 작업 단계별 밝기 노출도 함께 바뀌므로 원인을 확정하지 않고, 배치 구성의 영향을 보인 실증 결과로 정리하려고 합니다.”','',
             '## 10. 예상 질문과 답','','- seed가 무엇인가? 난수 생성 기준값으로 초기화/학습 샘플 순서 등에 영향을 준다. 학습 seed 3개는 새 데이터 3세트가 아니다.',
             '- 공통 초기 상태란? 같은 로봇/물체 저장 상태에서 정책을 시작하게 하는 것이다. 이후 행동과 궤적까지 같게 강제하지 않는다.',
             '- 평가 demo_0은 학습 시연 demo_0인가? 여기 ID는 저장된 평가 rollout archive의 사례 번호다. 학습 HDF5의 같은 이름과 혼동하지 않는다.',
             '- 밝기 0.8은 조도 80%인가? RGB 값에 0.8을 곱하는 처리이며 물리적 조도나 실제 조명을 제어한 것이 아니다.',
             '- 시간 순서가 바뀌었나? 이미지와 행동의 순서는 유지하고 곱할 계수의 순서/복제본별 방향만 바꿨다.',
             '- 왜 새 혼합 평가에 무작위도 다시 넣었나? 같은 실행 조건에서 직접 비교할 대조군을 확보하기 위해서다. 가중치는 그대로였다.',
             '- 혼합이 왜 좋아졌나? 방향 다양성의 효과 가능성을 보았지만 단일 원인은 아직 분리하지 못했다.',
             '- 0%를 다시 학습하지 않았나? 원래 결과를 보존하고 진단을 거쳐 다른 학습 조건을 추가했다. 성공할 때까지 반복해 교체하지 않았다.',
             '- 학습이 정상인가? 로그 완결성·유한한 손실·입력/라벨 보존·모델 신원을 검사했다. 정상 실행과 높은 작업 성능은 별개다.','',
             '## 11. 교수님과 정할 다음 우선순위','','오늘 추가 실험을 시작하지 않고 여기까지 정리한다. 면담에서 먼저 현재 기여를 시연별 밝기 방향 구성의 통제 비교로 좁혀도 되는지 확인한다. 남은 기간에는 새로운 평가 초기 상태 검증, 다른 작업 한 개, Gaussian 분산 한 요인 비교 중 무엇을 우선할지 결정한다. 여러 방향을 동시에 늘리지 않는다. 자동 스케줄 설계가 필수라면 현재 결과를 근거로 별도의 방법 질문을 먼저 정의해야 한다.','',
             '## 12. 증빙·도구 오류 구분','','시험 학습 validation filter 설정, 환경 생성 중 metadata 변경 비교, 진단 결과의 factor 중복, 수집 상대/절대 경로 오류를 수정한 이력이 있다. 실패/부분 실행은 완료된 성능 기록에 섞지 않았다. 원본 ZIP·해시·설정·체크포인트 경로·수정 코드와 정상 완료 기록을 보존했다.','',
             f'이번 평가 원본: `{args.archive.resolve()}`',
             '관련 기록은 이전 학습/2,700회 분석/12회 진단/혼합 학습 분석 폴더에 각각 따로 보존돼 있다.']
    (out/'면담준비_실험전체정리_2026-11-12.md').write_text('\n'.join(meeting)+'\n',encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8');print(json.dumps(dict(groups=groups,differences=differences,rollouts=1800,duration_minutes=duration/60,jitter=len(jitter),output=str(out.resolve())),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
