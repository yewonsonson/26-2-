"""Independently audit 2700 recorded rollouts and join frozen training MSE."""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics as stats
import sys
import zipfile
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

MODES=('shuffled','brightening','darkening')
NAMES=dict(shuffled='무작위 순서',brightening='밝아지는 순서',darkening='어두워지는 순서')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--training-archive',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--plot-dependencies',type=Path)
    args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    digest=lambda data:hashlib.sha256(data).hexdigest()
    with zipfile.ZipFile(args.archive) as z, zipfile.ZipFile(args.training_archive) as tz:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        prefix=next(n for n in z.namelist() if n.endswith('/summary.json')).rsplit('/',1)[0]+'/'
        tp=next(n for n in tz.namelist() if n.endswith('/collection_audit.json')).rsplit('/',1)[0]+'/'
        read=lambda n:z.read(prefix+n)
        summary=json.loads(read('summary.json'));manifest=json.loads(read('run_manifest.json'))
        ref=json.loads(read('frozen_reference.json'));configs=json.loads(read('training_configs.json'))
        assert digest(read('frozen_reference.json'))==manifest['reference_sha256']
        assert digest(read('training_manifest.json'))==manifest['training_manifest_sha256']==ref['training_manifest_sha256']
        assert read('training_manifest.json')==tz.read(tp+'manifest.json')
        assert manifest['runtime']==ref['runtime']
        assert manifest['cases']==ref['cases']
        assert summary['status']==manifest['status']=='completed' and summary['phase']==manifest['phase']=='main'
        assert summary['completed_rollouts']==manifest['completed_rollouts']==manifest['planned_rollouts']==2700
        assert summary['unique_initial_cases']==manifest['unique_initial_cases']==50
        assert summary['repeats']==manifest['repeats']==3
        labels=list(manifest['models']);cases=[c['case_id'] for c in manifest['cases']]
        assert len(labels)==9 and len(cases)==len(set(cases))==50
        rows=list(csv.DictReader(io.StringIO(read('episode_results.csv').decode('utf-8-sig'))))
        keys=[(int(r['repeat']),r['model'],r['case_id'],float(r['factor'])) for r in rows]
        expected={(r,m,c,f) for r in (1,2,3) for m in labels for c in cases for f in (1.,.8)}
        assert len(rows)==len(keys)==len(set(keys))==2700 and set(keys)==expected
        assert keys==[(p['repeat'],p['model'],p['case_id'],p['factor']) for p in manifest['plan']]
        assert [int(r['sequence']) for r in rows]==list(range(1,2701))
        assert all(float(r['state_restore_max_abs_error'])==0. for r in rows)
        assert all(int(r['input_transform_checks'])==int(r['steps']) for r in rows)
        assert all(int(r['success']) in (0,1) and 1<=int(r['steps'])<=400 for r in rows)
        assert all(r['termination']==('success' if int(r['success']) else 'horizon') for r in rows)
        assert all(int(r['steps'])==400 for r in rows if r['success']=='0')
        for r in rows:
            for k in ('return','mean_raw_pixel','mean_policy_input_pixel','episode_seconds_excluding_reset'):assert math.isfinite(float(r[k]))
            assert int(r['initial_rgb_max_channel_difference'])<=manifest['initial_rgb_tolerance']['max_channel_difference']
            assert float(r['initial_rgb_changed_fraction'])<=manifest['initial_rgb_tolerance']['max_changed_pixel_fraction']
            assert r['condition']==manifest['models'][r['model']]['condition']
            assert int(r['training_seed'])==manifest['models'][r['model']]['training_seed']
            if float(r['factor'])==1.:assert r['raw_initial_observation_sha256']==r['transformed_initial_observation_sha256']
        logname=next(n for n in z.namelist() if n.endswith('.log'))
        log=z.read(logname).decode('utf-8',errors='replace')
        assert 'ORDER_EVALUATION_MAIN_COMPLETED' in log and 'Traceback (most recent call last)' not in log
        training={}
        for seed in (1,2,3):
            record=json.loads(tz.read(tp+f'main_seed{seed}_completed.json'))
            for run in record['runs']:
                label=f'{run["mode"]}_seed{seed}';model=manifest['models'][label];frozen=ref['models'][label]
                assert model['sha256']==run['checkpoint_sha256']==frozen['sha256']
                assert model['path']==run['checkpoint']==frozen['path']
                assert model['config_sha256']==run['config_sha256']==frozen['config_sha256']
                cfg=json.loads(tz.read(tp+f'{run["mode"]}_seed{seed}.json'))
                assert configs[label]==cfg
                raw=tz.read(tp+f'logs/main_{run["mode"]}_seed{seed}.log').decode('utf-8')
                match=re.search(r'(?m)^Validation Epoch 50\s*\n',raw)
                loss=json.JSONDecoder().raw_decode(raw[match.end():].lstrip())[0]['Loss']
                training[label]=loss
        first_meta=manifest['models'][labels[0]]['environment_metadata']
        assert all(m['environment_metadata']==first_meta for m in manifest['models'].values())
        index=dict(zip(keys,rows));groups=[];seed_rows=[];paired={};variable=[]
        for mode in MODES:
            for seed in (1,2,3):
                label=f'{mode}_seed{seed}';by_factor={}
                for factor in (1.,.8):
                    counts=[sum(int(index[(repeat,label,c,factor)]['success']) for c in cases) for repeat in (1,2,3)]
                    rate=sum(counts)/150
                    reported=summary['models'][label]['by_factor'][str(factor)]
                    assert counts==reported['successes_by_repeat'] and math.isclose(rate,reported['mean_success_rate'],abs_tol=1e-12)
                    patterns={c:[int(index[(repeat,label,c,factor)]['success']) for repeat in (1,2,3)] for c in cases}
                    changing={c:p for c,p in patterns.items() if len(set(p))>1}
                    assert sorted(changing)==sorted(reported['cases_with_changing_success'])
                    assert {c:sum(p) for c,p in patterns.items()}==reported['successes_out_of_repeats_by_case']
                    variable.extend(dict(model=label,factor=factor,case_id=c,pattern=p) for c,p in changing.items())
                    row=dict(condition=mode,training_seed=seed,factor=factor,repeat1_success=counts[0],repeat2_success=counts[1],repeat3_success=counts[2],
                             total_successes=sum(counts),rollouts=150,unique_cases=50,mean_success_rate=rate,variable_cases=len(changing),
                             validation_mse=training[label])
                    seed_rows.append(row);by_factor[factor]=rate
                paired[label]=[]
                for repeat in (1,2,3):
                    pairs=Counter((int(index[(repeat,label,c,1.)]['success']),int(index[(repeat,label,c,.8)]['success'])) for c in cases)
                    actual=dict(repeat=repeat,clean_successes=pairs[(1,0)]+pairs[(1,1)],dark_successes=pairs[(0,1)]+pairs[(1,1)],
                                dark_minus_clean_percentage_points=100*(pairs[(0,1)]-pairs[(1,0)])/50,
                                lost_successes=pairs[(1,0)],gained_successes=pairs[(0,1)])
                    assert actual==summary['models'][label]['paired_clean_dark_by_repeat'][repeat-1]
                    paired[label].append(actual)
            for factor in (1.,.8):
                selected=[r for r in seed_rows if r['condition']==mode and r['factor']==factor]
                rates=[r['mean_success_rate'] for r in selected];mean=stats.mean(rates);sd=stats.stdev(rates)
                reported=summary['conditions'][mode]['by_factor'][str(factor)]
                assert all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(rates,reported['seed_mean_success_rates']))
                assert math.isclose(mean,reported['mean_success_rate'],abs_tol=1e-12)
                assert math.isclose(sd,reported['sample_sd_across_training_seeds'],abs_tol=1e-12)
                groups.append(dict(condition=mode,factor=factor,seed_rates=rates,mean_success_rate=mean,sample_sd_across_seeds=sd,
                                   total_successes=sum(r['total_successes'] for r in selected),total_rollouts=450,unique_cases=50))
        jitter=[{k:r[k] for k in ('model','repeat','case_id','factor','success','initial_rgb_changed_pixels','initial_rgb_changed_fraction','initial_rgb_max_channel_difference')}
                for r in rows if r['initial_rgb_exact']!='True']
        assert len(jitter)==summary['small_initial_rgb_variation_rows']
        seconds=(datetime.fromisoformat(manifest['finished_utc'])-datetime.fromisoformat(manifest['started_utc'])).total_seconds()
        report=dict(source_zip=str(args.archive.resolve()),source_zip_sha256=digest(args.archive.read_bytes()),
                    run_id=prefix[:-1],status='completed',rollouts=2700,unique_cases=50,training_seeds=3,repeats=3,
                    success_count=sum(int(r['success']) for r in rows),termination_counts=dict(Counter(r['termination'] for r in rows)),
                    missing=0,duplicates=0,actual_order_matches_plan=True,max_state_restore_error=0.,all_input_checks_match_steps=True,
                    initial_rgb_variations=jitter,variable_success_case_groups=variable,groups=groups,seed_metrics=seed_rows,paired=paired,
                    duration_seconds=seconds,start_kst=(datetime.fromisoformat(manifest['started_utc'])+timedelta(hours=9)).strftime('%Y-%m-%d %H:%M:%S'),
                    finish_kst=(datetime.fromisoformat(manifest['finished_utc'])+timedelta(hours=9)).strftime('%Y-%m-%d %H:%M:%S'),
                    audit_scope='CSV, summary, plan, frozen identities and packaged training configs cross-checked locally; actual weights/HDF5 absent from ZIP.',
                    limits=summary['limits'])
    (out/'verified_evaluation_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    def save_csv(name,rs):
        with (out/name).open('w',encoding='utf-8-sig',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rs[0]));writer.writeheader();writer.writerows(rs)
    save_csv('seed_success_rates_verified.csv',seed_rows);save_csv('condition_comparison.csv',groups)
    get=lambda mode,factor:next(r for r in groups if r['condition']==mode and r['factor']==factor)
    sr=lambda mode,seed,factor:next(r for r in seed_rows if r['condition']==mode and r['training_seed']==seed and r['factor']==factor)
    if args.plot_dependencies:sys.path.insert(0,str(args.plot_dependencies.resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(shuffled='#2563eb',brightening='#d97706',darkening='#7c3aed')
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for i,mode in enumerate(MODES):
        for offset,factor,hatch in ((-.19,1.,None),(.19,.8,'///')):
            g=get(mode,factor)
            axes[0,0].bar(i+offset,g['mean_success_rate'],width=.34,color=colors[mode],alpha=.75,hatch=hatch,edgecolor='white')
            for jitter_x,rate in zip((-.07,0,.07),g['seed_rates']):axes[0,0].scatter(i+offset+jitter_x,rate,s=24,color='black',zorder=4)
            text_y=g['mean_success_rate']-.07 if g['mean_success_rate']>.1 else g['mean_success_rate']+.025
            axes[0,0].text(i+offset,text_y,f'{g["mean_success_rate"]:.1%}',ha='center',fontsize=9,
                           color='white' if g['mean_success_rate']>.1 else 'black',fontweight='bold')
        changes=[100*(sr(mode,s,.8)['mean_success_rate']-sr(mode,s,1.)['mean_success_rate']) for s in (1,2,3)]
        for offset,seed,value in zip((-.1,0,.1),(1,2,3),changes):
            axes[0,1].scatter(i+offset,value,color=colors[mode],s=42)
            axes[0,1].annotate(str(seed),(i+offset,value),xytext=(5,4),textcoords='offset points',fontsize=8)
        axes[0,1].plot([i-.2,i+.2],[stats.mean(changes)]*2,color=colors[mode],lw=2)
        for ax,factor in ((axes[1,0],1.),(axes[1,1],.8)):
            for seed in (1,2,3):
                row=sr(mode,seed,factor);ax.scatter(row['validation_mse'],row['mean_success_rate'],color=colors[mode],label=mode if seed==1 else None,s=40)
                label_offset=(6,-13) if mode=='shuffled' and seed==1 else ((-9,7) if mode=='shuffled' and seed==3 else (5,5))
                ax.annotate(str(seed),(row['validation_mse'],row['mean_success_rate']),xytext=label_offset,textcoords='offset points',fontsize=9)
    axes[0,0].set(title='Task success: means and individual training seeds',ylabel='Success rate',xticks=range(3),xticklabels=MODES,ylim=(0,1.1))
    axes[0,0].text(.02,.98,'Solid: clean 1.0 / Hatched: dark 0.8',transform=axes[0,0].transAxes,va='top',fontsize=9)
    axes[0,1].axhline(0,color='gray',lw=.8)
    axes[0,1].set(title='Dark minus clean (labels: training seeds)',ylabel='Success change (percentage points)',xticks=range(3),xticklabels=MODES)
    for ax,title in ((axes[1,0],'Validation MSE vs CLEAN task success'),(axes[1,1],'Validation MSE vs DARK task success')):
        ax.set(title=title,xlabel='Clean validation action MSE at epoch 50',ylabel='Task success rate',ylim=(-.04,1.04))
        ax.legend(fontsize=8)
    for ax in axes.flat:ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Lift PH / brightness-order BC-RNN / frozen epoch 50\n50 shared development states x 3 repeats x 9 policies x 2 brightness factors = 2700 rollouts',fontsize=12)
    fig.savefig(out/'brightness_order_success_comparison.png',dpi=170);fig.savefig(out/'brightness_order_success_comparison.svg');plt.close(fig)
    lines=['# 밝기 계수 적용 순서 비교 — 작업 성공률 결과와 연구일지','','실험·분석 기준일: 2026-11-11 (한국 시간). 서버에서 새 평가나 학습을 실행하지 않고 다운로드한 ZIP을 분석했다.','',
           '## 1. 현재 진행 단계와 실험 목적','',
           '기존 정책의 밝기 대응 예비 평가 → 공통 분포의 밝기 계수 순서별 데이터 생성 → 3조건×3학습 seed의 BC-RNN 9개 학습 → 행동 MSE 분석 → 이번에 새 정책 9개의 작업 성공률 2,700회 평가까지 완료했다.',
           '목적은 동일한 계수 목록을 무작위·밝아짐·어두워짐으로 배치한 학습 차이가 실제 Lift 수행에도 이어지는지, 원본 검증 MSE의 순위와 성공률 순위가 어떻게 연결되는지 확인하는 것이다.','',
           '## 2. 평가 방법','',
           '모든 모델은 사전에 정한 최종 epoch 50을 사용했다. 공통 초기 상태 50개를 복원하고, 기본 입력 계수 1.0과 일정한 어두운 입력 0.8에서 각 3회 반복했다. 최대 400 step이며 환경의 task 성공 판정에 도달하면 종료했다. 학습 seed 3개와 평가 반복 3회는 구분한다. 총 9모델×50상태×2밝기×3반복=2,700회다. 별도 smoke 36회는 포함하지 않는다.',
           '학습 시에는 계수가 시간에 따라 변했으나, 이번 평가의 각 episode에서는 계수를 계속 1.0 또는 0.8로 유지했다. 시뮬레이터의 실제 조명을 바꾼 것이 아니라 정책 RGB 입력 픽셀에 계수를 곱했다.','',
           '## 3. 실행 검증','',
           '- 2,700회 기록과 계획이 일치하며 중복·누락은 없었다. 모델·초기 상태·반복·밝기 조합 및 실행 순서를 대조했다.',
           '- 새 정책 9개의 경로·해시·학습 설정은 기존 학습 ZIP 및 고정 참조와 일치했다. 모델 환경 메타데이터도 원본 복사본 기준으로 모두 같았다.',
           '- 모든 물리 상태 복원 오차는 0이었고 입력 변환 검사 횟수는 각 실행 step 수와 같았다.',
           f'- 성공 {report["success_count"]}회, 실패 {report["termination_counts"]["horizon"]}회였다. 실패는 모두 400 step 제한 종료이며 실행 오류를 작업 실패에 섞은 기록은 없었다. 서로 다른 정책을 합친 전체 성공 비율은 대표 정책 성능으로 사용하지 않는다.',
           f'- 초기 RGB의 미세한 차이는 {len(jitter)}회 기록되었고 최대 1채널 단계·1~2픽셀로 사전 허용 범위 안이었다. 이후 모든 관측이 같다는 의미는 아니며 성공 변동의 원인을 이 기록으로 단정하지 않는다.',
           f'- 실행 시간: {report["start_kst"]}~{report["finish_kst"]}, 약 {seconds/60:.1f}분.',
           'ZIP에 모델 가중치와 원본 HDF5는 없으므로 그 파일 자체를 로컬에서 다시 해시 검사한 것은 아니다. 서버 실행 전 검사 기록과 패키지의 신원 일치를 검증했다.','',
           '## 4. 조건별 평균 성공률','',
           '먼저 모델별 50상태×3반복의 평균을 계산하고, 세 학습 seed의 평균을 구했다. SD는 세 학습 seed 간 표본 표준편차다. 신뢰구간이나 유의성 검정 결과가 아니다.','',
           '| 조건 | 기본 밝기 평균 | 기본 seed SD(%p) | 어두운 입력 평균 | 어두움 seed SD(%p) | 어두움−기본(%p) |','|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        a,b=get(mode,1.),get(mode,.8)
        lines.append(f'| {NAMES[mode]} | {a["mean_success_rate"]:.1%} | {100*a["sample_sd_across_seeds"]:.1f} | {b["mean_success_rate"]:.1%} | {100*b["sample_sd_across_seeds"]:.1f} | {100*(b["mean_success_rate"]-a["mean_success_rate"]):+.1f} |')
    lines+=['','각 조건·밝기에는 450회의 rollout이 있지만, 독립 초기 상태는 50개다. 450개 독립 사례로 표현하지 않는다.','',
            '## 5. 학습 seed별 결과: 평균에 가려지는 차이','',
            '| 조건 | seed | 기본 반복별 성공 /50 | 기본 평균 | 어두움 반복별 성공 /50 | 어두움 평균 |','|---|---:|---|---:|---|---:|']
    for mode in MODES:
        for seed in (1,2,3):
            a,b=sr(mode,seed,1.),sr(mode,seed,.8)
            counts=lambda r:[r[f'repeat{i}_success'] for i in (1,2,3)]
            lines.append(f'| {NAMES[mode]} | {seed} | {counts(a)} | {a["mean_success_rate"]:.1%} | {counts(b)} | {b["mean_success_rate"]:.1%} |')
    lines+=['','무작위 조건은 세 seed 모두에서 두 평가 밝기 각각 다른 조건보다 높은 성공률을 보였다. 다만 기본 밝기 58.0~82.7%, 어두움 68.7~82.0%로 seed 영향은 남았다.',
            '밝아짐의 어두움 평균 20.0%는 seed별로 60.0%, 0.0%, 0.0%였다. 특정 seed 하나의 성과에 의존했으므로 안정적으로 20% 성능을 확보했다고 표현하지 않는다. 평균 밝기 감소 변화 −12.7%p도 seed별 +20.0, −8.7, −49.3%p를 요약한 값이다.',
            '어두워짐은 기본 밝기 전체 450회 중 1회 성공, 어두움 450회 중 0회 성공이었다. 0에 가까운 변동은 높은 안정성을 뜻하지 않는다. 현재 설정에서 거의 모든 작업을 완료하지 못했다는 결과다.',
            '무작위의 어두움 평균이 기본보다 +4.9%p 높았지만 seed 1에서는 −1.3%p였다. 어두워지면 항상 더 잘한다는 결론은 아니다.','',
            '## 6. MSE와 실제 작업 성공률의 관계','',
            '| 조건 | 원본 검증 MSE 평균 | 기본 성공률 | 어두움 성공률 |','|---|---:|---:|---:|']
    for mode in MODES:
        lines.append(f'| {NAMES[mode]} | {stats.mean(training[f"{mode}_seed{s}"] for s in (1,2,3)):.5f} | {get(mode,1.)["mean_success_rate"]:.1%} | {get(mode,.8)["mean_success_rate"]:.1%} |')
    lines+=['','세 조건의 평균을 비교하면 검증 MSE가 낮은 순서와 성공률이 높은 순서가 일치했다. 그러나 모든 개별 모델에서 MSE가 성공률을 정밀하게 예측한 것은 아니다.',
            '밝아짐 seed 2는 같은 조건 안에서 검증 MSE가 가장 작았다(0.06113). seed 1은 0.06976, seed 3은 0.07742였다. 반면 기본 성공률은 seed 2가 8.7%로 가장 낮았고 seed 1은 40.0%, seed 3은 49.3%였다. 어두운 입력에서는 seed 2와 3이 모두 0%였다. 따라서 검증 MSE만으로 우수 정책을 선택하거나 성공률로 환산해서는 안 된다.',
            '오프라인 MSE는 정답 시연의 관측에서 행동을 비교한다. rollout은 모델의 행동이 다음 상태와 관측을 바꾼다. 이런 차이가 있기 때문에 실제 작업 평가는 별도로 필요하다. 이번 데이터만으로 구체적인 오차 누적 원인을 입증한 것은 아니다.','',
            '![밝기 순서별 성공률과 MSE 비교](brightness_order_success_comparison.png)','',
            '그림: 왼쪽 위는 조건·밝기별 성공률 평균과 학습 seed 점, 오른쪽 위는 seed별 어두움−기본 변화, 아래는 9개 모델 각각의 원본 검증 MSE와 작업 성공률이다. 점 옆 숫자는 학습 seed이며 아래 그래프의 모든 MSE는 원본 밝기 검증에서 얻은 값이다.','',
            '## 7. 연구적으로 무엇을 확인했는가','',
            '이번 고정된 계수 분포·Lift 작업·BC-RNN 학습량에서는 시간적 배치 방식과 관련된 작업 성능 차이를 관찰했다. 계수 목록의 평균/분산을 맞추는 것만으로 동일한 학습 결과가 보장되지 않았고, 현재 비교에서는 무작위 배치가 세 seed와 두 평가 밝기에서 가장 높은 성공률을 보였다.',
            '밝아짐과 어두워짐은 평균 인접 계수 변화량이 같았는데도 성능이 달랐다. 따라서 변화량의 평균 크기 하나로 관찰된 차이 전부를 설명할 수 있다고 보기는 어렵다. 단, 시작/끝 밝기, 프레임별 입력, 작업 단계별 밝기 노출이 함께 달라졌으므로 방향만의 순수한 효과를 분리한 증거는 아니다.',
            '가능한 해석은 작업 단계와 밝기의 결합 및 학습된 입력 의존성이 수행에 영향을 주었을 수 있다는 것이다. 이는 후속 가설이며 원인이 확인된 결과가 아니다. 현재 저장된 실패 로그는 성공 여부와 제한 종료를 알려줄 뿐, 접근·집기·들기 중 어느 단계가 실패했는지는 구분하지 못한다.',
            '현재 결론의 범위는 이 한 작업·한 증강 데이터 생성 seed·세 학습 seed·50개 개발 초기 상태·계수 1.0/0.8이다. 모든 시간적 증강에서 무작위가 최적이라거나 실제 조명 변화 전반에 강건하다고 확대하지 않는다. 평균·분산을 바꾸는 실험, 다른 작업, 범위 밖 일반화는 아직 하지 않았다.','',
            '## 8. 다음 단계 제안','',
            '먼저 이 결과를 고정하고 보고서에 실험 방법·seed별 수치·한계를 정리한다. 성공률 집계는 완료되었으므로 같은 결과가 나올 때까지 반복하지 않는다. 다음 대조 실험은 작업 단계별 밝기 배치 또는 인접 변화량을 구분하는 하나의 질문으로 좁혀 설계한다. 현재 결과만으로 새로운 최적 스케줄 알고리즘을 개발했다고 표현하지 않는다.',
            '실패 양상 설명이 필요하면 사전에 정한 소수의 공통 사례만 별도 시각화할 수 있다. 추가 시각화는 이번 2,700회 성능 결과에 합산하거나 기존 결과를 교체하는 용도로 사용하지 않는다.','',
            '## 9. 노션용 결과 기록','',
            '밝기 계수 목록을 공통으로 두고 적용 순서를 달리한 BC-RNN 9개를 공통 초기 상태 50개에서 기본 밝기와 0.8배 입력으로 각각 3회 평가하여 총 2,700회를 완료하였다. 평균 작업 성공률은 무작위 배치가 기본 72.4%·어두움 77.3%, 밝아짐 배치가 32.7%·20.0%, 어두워짐 배치가 0.2%·0.0%였다. 세 학습 seed 모두 무작위 배치의 성공률이 가장 높았다. 밝아짐 조건은 어두운 입력에서 seed별 60%·0%·0%로 큰 차이를 보여 평균과 함께 seed별 결과를 기록하였다. 조건 평균의 검증 MSE 순위와 작업 성공률 순위는 일치했지만, 조건 내부의 개별 seed에서는 MSE가 낮다고 성공률이 높은 것은 아니었다. 결과는 현재 Lift·BC-RNN 설정의 배치 방식 비교로 해석하고, 방향과 변화량·작업 단계별 노출의 영향을 분리한 결론으로 확대하지 않는다.','',
            '## 10. 면담 설명','',
            '“같은 밝기 계수 목록을 영상에 배치하는 순서만 달리해 세 조건을 만들고, 조건마다 세 학습 seed로 학습했습니다. 이후 같은 초기 상태 50개에서 기본/어두운 입력을 각각 세 번 평가했습니다. 총 2,700회에서 무작위 배치가 기본 약 72%, 어두움 약 77%로 가장 높았습니다. 다만 밝아짐은 seed별 편차가 컸고, 계수 순서를 바꾸면 작업 단계별 밝기 노출도 달라지므로 순수한 방향 효과로 단정하지 않았습니다. 검증 MSE만으로 작업 성공을 판단할 수 없어 rollout 평가까지 진행했습니다.”','',
            '## 분석 증빙','',f'원본 ZIP: `{args.archive.resolve()}`',f'ZIP SHA-256: `{report["source_zip_sha256"]}`',
            'verified_evaluation_analysis.json에 검증 결과와 사례별 반복 변동을, seed_success_rates_verified.csv에 18개 모델/밝기 조합을, condition_comparison.csv에 조건 평균을 저장했다.']
    (out/'작업성공률_결과분석과연구일지_2026-11-11.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(dict(rows=len(rows),groups=groups,duration_minutes=seconds/60,initial_rgb_variations=len(jitter),variable_groups=len(variable),output=str(out.resolve())),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
