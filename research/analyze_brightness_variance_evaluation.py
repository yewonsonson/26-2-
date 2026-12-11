"""Verify downloaded 2700-rollout RQ2 records and join frozen training MSE."""
import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import statistics as st
import sys
import zipfile
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path,PurePosixPath

import evaluate_brightness_variance as ev

CONDITIONS=[('sigma002',.02),('sigma005',.05),('sigma010',.10)]


def digest(raw):return hashlib.sha256(raw).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path.home()/'Downloads/brightness_variance_evaluation_main_latest.zip')
    args=p.parse_args();base=Path(__file__).resolve().parent
    training_folder=base/'analysis/brightness_variance_20261118_003541_15831'
    train=read(training_folder/'verified_training_analysis.json')
    with zipfile.ZipFile(args.archive) as z:
        assert z.testzip() is None
        names=[n for n in z.namelist() if n.endswith('/run_manifest.json')];assert len(names)==1
        experiment=names[0].split('/')[0];out=base/'analysis'/experiment;source=out/'source_records'
        source.mkdir(parents=True,exist_ok=True)
        for member in z.infolist():
            posix=PurePosixPath(member.filename)
            assert not posix.is_absolute() and '..' not in posix.parts and '\\' not in member.filename
            target=source.joinpath(*posix.parts)
            assert target.resolve().is_relative_to(source.resolve())
            if member.is_dir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True);raw=z.read(member)
            if target.exists():assert target.read_bytes()==raw, 'Existing extracted source differs'
            else:target.write_bytes(raw)
    folder=source/experiment
    manifest=read(folder/'run_manifest.json');ref=read(folder/'frozen_reference.json')
    gate=read(folder/'evaluation_completion_gate.json')
    configs=read(folder/'training_configs.json')
    assert manifest['status']=='completed' and manifest['phase']=='main'
    assert manifest['planned_rollouts']==manifest['completed_rollouts']==2700
    assert manifest['unique_initial_cases']==50 and manifest['repeats']==3 and manifest['factors']==[1.,.8]
    assert manifest['horizon']==400 and not manifest['video_recording'] and not manifest['extra_env_render_calls']
    assert manifest['cases']==ref['cases'] and len({x['case_id'] for x in ref['cases']})==50
    assert manifest['runtime']==ref['runtime']
    assert manifest['training_manifest_sha256']==ref['training_manifest_sha256']==train['manifest_sha256']
    assert digest((folder/'training_manifest.json').read_bytes())==train['manifest_sha256']
    assert digest((folder/'frozen_reference.json').read_bytes())==manifest['reference_sha256']==gate['reference_sha256']
    assert gate['status']=='completed' and gate['phase']=='main' and gate['rollouts']==2700
    assert gate['run_manifest_sha256']==digest((folder/'run_manifest.json').read_bytes())
    assert gate['csv_sha256']==digest((folder/'episode_results.csv').read_bytes())
    assert gate['script_sha256']==manifest['script_sha256']==ref['evaluator_sha256']
    assert digest((source/'scripts/evaluate_brightness_variance.py').read_bytes())==manifest['script_sha256']
    assert digest(Path(ev.__file__).read_bytes())==manifest['script_sha256']
    assert manifest['helpers_sha256']==gate['helpers_sha256']==ref['helpers_sha256']==ev.helper_hashes()
    for name,sha in manifest['helpers_sha256'].items():assert digest((source/'scripts'/name).read_bytes())==sha
    metadata=None
    for label,model in ref['models'].items():
        identity=train['model_identities'][label]
        assert model['sha256']==identity['checkpoint_sha256']==manifest['models'][label]['sha256']==gate['checkpoints'][label]
        assert model['config_sha256']==identity['config_sha256'] and model['epoch']==50
        assert int(configs[label]['train']['seed'])==model['training_seed']
        actual_meta=manifest['models'][label]['environment_metadata']
        if metadata is None:metadata=actual_meta
        else:ev.assert_matching_metadata(actual_meta,metadata)
    # Compare the full configuration dictionaries to the original training archives.
    with zipfile.ZipFile(training_folder/'source_main_records.zip') as new,zipfile.ZipFile(training_folder/'source_parent_training_records.zip') as old:
        for label,model in ref['models'].items():
            mode='shuffled' if model['condition']=='sigma005' else model['condition']
            archive=old if mode=='shuffled' else new
            filename=f'{mode}_seed{model["training_seed"]}.json'
            matching=[n for n in archive.namelist() if n.endswith('/'+filename)];assert len(matching)==1
            raw=archive.read(matching[0]);assert digest(raw)==model['config_sha256']
            assert json.loads(raw)==configs[label]
    _,summary=ev.validate_result(folder,'main',ref['models'])
    with (folder/'episode_results.csv').open(newline='',encoding='utf-8') as f:raw_rows=list(csv.DictReader(f))
    rows=[]
    for raw in raw_rows:
        row=dict(raw)
        for key in ('sequence','repeat','training_seed','success','steps','input_transform_checks','initial_rgb_changed_pixels'):
            row[key]=int(row[key])
        for key in ('factor','return','state_restore_max_abs_error','initial_rgb_changed_fraction','initial_rgb_max_channel_difference','mean_raw_pixel','mean_policy_input_pixel','episode_seconds_excluding_reset'):
            row[key]=float(row[key]);assert math.isfinite(row[key])
        row['initial_rgb_exact']=row['initial_rgb_exact']=='True'
        assert (row['termination']=='success')==bool(row['success'])
        if row['termination']=='horizon':assert row['steps']==400 and not row['success']
        for key in ('repeat','model','case_id','factor'):
            assert row[key]==manifest['plan'][row['sequence']-1][key]
        if row['factor']==1.:
            assert row['raw_initial_observation_sha256']==row['transformed_initial_observation_sha256']
        else:assert row['raw_initial_observation_sha256']!=row['transformed_initial_observation_sha256']
        rows.append(row)
    plan=ev.make_plan(list(ref['models']),ref['cases'],3)
    assert manifest['plan']==plan
    seed_rows=[];groups=[];paired=[];joined=[]
    for condition,sigma in CONDITIONS:
        for seed in (1,2,3):
            label=f'{condition}_seed{seed}'
            training=next(x for x in train['seed_metrics'] if x['condition']==condition and x['seed']==seed)
            joint=dict(condition=condition,configured_sigma=sigma,seed=seed,validation_mse=training['final_validation_mse'])
            for factor in (1.,.8):
                selected=[r for r in rows if r['model']==label and r['factor']==factor]
                counts=[sum(r['success'] for r in selected if r['repeat']==i) for i in (1,2,3)]
                success=sum(counts);rate=success/150
                s=summary['models'][label]['by_factor'][str(factor)]
                assert counts==s['successes_by_repeat'] and abs(rate-s['mean_success_rate'])<1e-12
                seed_rows.append(dict(condition=condition,configured_sigma=sigma,seed=seed,factor=factor,
                    successes=success,rollouts=150,success_rate=rate,repeat1_successes=counts[0],repeat2_successes=counts[1],
                    repeat3_successes=counts[2],repeat_span_pp=100*(max(counts)-min(counts))/50,
                    changing_case_groups=len(s['cases_with_changing_success']),validation_mse=training['final_validation_mse']))
                joint['clean_success_rate' if factor==1. else 'dark_success_rate']=rate
            joined.append(joint)
        for factor in (1.,.8):
            selected=[r for r in seed_rows if r['condition']==condition and r['factor']==factor]
            values=[r['success_rate'] for r in selected];s=summary['conditions'][condition]['by_factor'][str(factor)]
            assert abs(st.mean(values)-s['mean_success_rate'])<1e-12
            assert abs(st.stdev(values)-s['sample_sd_across_training_seeds'])<1e-12
            groups.append(dict(condition=condition,configured_sigma=sigma,factor=factor,successes=sum(x['successes'] for x in selected),
                rollouts=450,mean_success_rate=st.mean(values),sample_sd_across_training_seeds=st.stdev(values)))
    by_key={(r['model'],r['repeat'],r['case_id'],r['factor']):r['success'] for r in rows}
    for condition in ('sigma002','sigma010'):
        for seed in (1,2,3):
            for factor in (1.,.8):
                current=next(r for r in seed_rows if r['condition']==condition and r['seed']==seed and r['factor']==factor)
                baseline=next(r for r in seed_rows if r['condition']=='sigma005' and r['seed']==seed and r['factor']==factor)
                gains=losses=0
                for repeat in (1,2,3):
                    for case in ref['cases']:
                        a=by_key[(f'{condition}_seed{seed}',repeat,case['case_id'],factor)]
                        b=by_key[(f'sigma005_seed{seed}',repeat,case['case_id'],factor)]
                        gains+=int(a==1 and b==0);losses+=int(a==0 and b==1)
                assert gains-losses==current['successes']-baseline['successes']
                paired.append(dict(condition=condition,seed=seed,factor=factor,delta_vs_sigma005_pp=100*(current['success_rate']-baseline['success_rate']),
                                   gained_successes=gains,lost_successes=losses))
    case_groups=defaultdict(list)
    for row in rows:case_groups[(row['model'],row['factor'],row['case_id'])].append(row['success'])
    assert len(case_groups)==900 and all(len(v)==3 for v in case_groups.values())
    changing=sum(0<sum(v)<3 for v in case_groups.values())
    case_comparison=[]
    for factor in (1.,.8):
        for case in ref['cases']:
            counts={c:sum(r['success'] for r in rows if r['condition']==c and r['factor']==factor and r['case_id']==case['case_id']) for c,s in CONDITIONS}
            case_comparison.append(dict(case_id=case['case_id'],factor=factor,**counts,
                sigma010_minus_sigma005=counts['sigma010']-counts['sigma005']))
    elapsed=(datetime.fromisoformat(manifest['finished_utc'])-datetime.fromisoformat(manifest['started_utc'])).total_seconds()
    technical=dict(rollouts=2700,unique_initial_cases=50,repeats=3,training_seeds_per_condition=3,
        evaluation_elapsed_seconds=elapsed,successes=sum(r['success'] for r in rows),failures=sum(1-r['success'] for r in rows),
        termination_counts=dict(Counter(r['termination'] for r in rows)),max_state_restore_error=max(r['state_restore_max_abs_error'] for r in rows),
        initial_rgb_nonexact_rows=sum(not r['initial_rgb_exact'] for r in rows),
        max_initial_changed_pixels=max(r['initial_rgb_changed_pixels'] for r in rows),
        max_initial_changed_pixel_fraction=max(r['initial_rgb_changed_fraction'] for r in rows),
        max_initial_rgb_channel_difference=max(r['initial_rgb_max_channel_difference'] for r in rows),
        changing_repeat_groups=changing,total_model_factor_case_groups=900,
        largest_repeat_span_pp=max(r['repeat_span_pp'] for r in seed_rows),
        mean_dark_input_to_raw_pixel_ratio=st.mean(r['mean_policy_input_pixel']/r['mean_raw_pixel'] for r in rows if r['factor']==.8))
    result=dict(status='2700_rollouts_and_nine_models_verified',evaluation_experiment=experiment,
        source_archive_sha256=digest(args.archive.read_bytes()),training_manifest_sha256=train['manifest_sha256'],
        technical=technical,condition_results=groups,seed_results=seed_rows,paired_seed_differences=paired,mse_success_join=joined,
        limits=summary['limits']+['No unaugmented control in this RQ2 comparison','Only three training seeds; no superiority/significance or mechanism claim',
                                'Observed initial RGB variation and repeated outcome variation are retained; cause not inferred'])
    shutil.copy2(args.archive,out/'source_evaluation_records.zip')
    (out/'verified_evaluation_analysis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    write_csv(out/'condition_success_rates.csv',groups);write_csv(out/'seed_success_rates_verified.csv',seed_rows)
    write_csv(out/'paired_seed_differences.csv',paired);write_csv(out/'mse_success_join.csv',joined)
    write_csv(out/'case_comparison.csv',case_comparison)
    plot(out,groups,seed_rows,joined)
    note(out,result,train)
    print(json.dumps(dict(status=result['status'],technical=technical,condition_results=groups,
                          mse_success_join=joined,analysis_folder=str(out)),indent=2,ensure_ascii=False))


def plot(out,groups,seeds,joined):
    sys.path.insert(0,str(Path(__file__).with_name('.analysis_dependencies')))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np
    font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11})
    fig,ax=plt.subplots(figsize=(10,6),dpi=170);x=np.arange(3)
    for factor,offset,color,name in [(1.,-.18,'#3478BC','기본 입력 1.0배'),(.8,.18,'#E28A28','어두운 입력 0.8배')]:
        records=[next(r for r in groups if r['condition']==c and r['factor']==factor) for c,s in CONDITIONS]
        means=[100*r['mean_success_rate'] for r in records];sd=[100*r['sample_sd_across_training_seeds'] for r in records]
        ax.bar(x+offset,means,width=.32,color=color,alpha=.82,label=name)
        ax.errorbar(x+offset,means,yerr=sd,fmt='none',ecolor='#333333',capsize=5,lw=1.3)
        for index,(condition,sigma) in enumerate(CONDITIONS):
            for seed,shift,marker in [(1,-.06,'o'),(2,0.,'s'),(3,.06,'^')]:
                value=next(r['success_rate'] for r in seeds if r['condition']==condition and r['factor']==factor and r['seed']==seed)
                ax.scatter(index+offset+shift,value*100,s=35,marker=marker,color='#222222',edgecolors='white',linewidth=.6,zorder=4)
            ax.text(index+offset,means[index]-5,f'{means[index]:.1f}%',ha='center',va='center',color='white',fontweight='bold',fontsize=12,zorder=5)
    ax.set(xticks=x,xticklabels=['0.02','0.05 (기존)','0.10'],ylim=(0,100),xlabel='밝기 계수의 설정 표준편차 (절단 전)',
           ylabel='작업 성공률 (%)',title='밝기 계수 분포 폭에 따른 Lift 작업 성공률')
    ax.legend(loc='lower left',fontsize=10);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.text(.5,.015,'점: 학습 seed 3개 (○1·□2·△3) · 오차막대: seed 간 표본 표준편차\n모델·입력 조건당 동일 초기 상태 50개 × 반복 3회 · 독립 사례 150개를 의미하지 않음',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.075,1,1));fig.savefig(out/'분산조건별_작업성공률.png');fig.savefig(out/'분산조건별_작업성공률.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5.6),dpi=170,sharey=True)
    for axis,factor,title in zip(axes,(1.,.8),('기본 입력 1.0배','어두운 입력 0.8배')):
        for (condition,sigma),color in zip(CONDITIONS,('#3478BC','#DC871D','#24855B')):
            values=[r for r in joined if r['condition']==condition]
            for r in values:
                y=r['clean_success_rate' if factor==1. else 'dark_success_rate']*100
                axis.scatter(r['validation_mse'],y,s=70,color=color,marker={1:'o',2:'s',3:'^'}[r['seed']],
                             label=f'σ={sigma:.2f}' if r['seed']==1 else None)
                axis.annotate(f's{r["seed"]}',(r['validation_mse'],y),xytext=(6,5),textcoords='offset points',fontsize=9)
        axis.set(title=title,xlabel='epoch 50 원본 검증 행동 MSE ↓',ylim=(45,100),xlim=(.033,.086));axis.grid(alpha=.2)
    axes[0].set_ylabel('작업 성공률 (%) ↑');axes[0].legend(loc='lower left',fontsize=9)
    fig.suptitle('검증 MSE와 작업 성공률: 같은 9개 최종 모델',fontsize=15)
    fig.text(.5,.015,'점 하나는 학습된 모델 하나 · s1~s3는 학습 seed · 성공률은 초기 상태 50개 × 반복 3회 평균',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(out/'검증MSE와_작업성공률.png');plt.close(fig)


def note(out,r,train):
    groups=r['condition_results'];seeds=r['seed_results'];technical=r['technical']
    def get(condition,factor):return next(x for x in groups if x['condition']==condition and x['factor']==factor)
    def rate(condition,seed,factor):return next(x['success_rate'] for x in seeds if x['condition']==condition and x['seed']==seed and x['factor']==factor)
    lines=[];detail=[];delta=[]
    for condition,sigma in CONDITIONS:
        a,b=get(condition,1.),get(condition,.8)
        lines.append(f'| {sigma:.2f} | {a["mean_success_rate"]*100:.1f}% ± {a["sample_sd_across_training_seeds"]*100:.1f}%p | {b["mean_success_rate"]*100:.1f}% ± {b["sample_sd_across_training_seeds"]*100:.1f}%p | {(b["mean_success_rate"]-a["mean_success_rate"])*100:+.1f}%p |')
        for seed in (1,2,3):
            mse=next(x['validation_mse'] for x in r['mse_success_join'] if x['condition']==condition and x['seed']==seed)
            detail.append(f'| {sigma:.2f} | {seed} | {mse:.6f} | {rate(condition,seed,1.)*100:.1f}% | {rate(condition,seed,.8)*100:.1f}% |')
    for seed in (1,2,3):
        delta.append(f'| {seed} | {(rate("sigma010",seed,1.)-rate("sigma005",seed,1.))*100:+.1f}%p | {(rate("sigma010",seed,.8)-rate("sigma005",seed,.8))*100:+.1f}%p |')
    text=f'''# RQ2 밝기 계수 분포 폭: 작업 성공률 평가 결과

실험: `{r['evaluation_experiment']}`. 다운로드 ZIP의 원시 CSV 2,700행을 직접 검증하고, 학습 결과의 모델 식별값과 연결했다. 본 평가는 한국시간 2026년 11월 18일 11:08:38~12:28:23, 약 {technical['evaluation_elapsed_seconds']/60:.1f}분 동안 실행되었다. 36회 시험 평가 결과는 본 결과에 합산하지 않았다.

## 1. 평가 구성과 완료 확인

설정 표준편차 0.02·0.05·0.10의 seed 1~3, 총 9개 epoch 50 정책을 같은 초기 상태 50개에서 기본 입력 1.0배·어두운 입력 0.8배로 각각 3회 반복했다. 총 9×50×2×3=2,700회가 누락·중복 없이 완료되었다. 밝기 계수는 각 평가 에피소드 내내 일정하며, 실제 매 시점 정책 입력 RGB에 적용된다. 새로운 학습은 하지 않았다.

성공은 환경의 is_success()['task'] 판정으로 기록했다. 성공 {technical['successes']}회, 최대 400 step까지 성공하지 못한 실패 {technical['failures']}회이며 기술적 오류를 실패로 합산한 기록은 없다. 물리 상태 복원 최대 오차는 {technical['max_state_restore_error']:.1f}이었다. 초기 원시 RGB가 기준과 완전히 같지 않은 행은 {technical['initial_rgb_nonexact_rows']}개였다. 차이는 최대 {technical['max_initial_changed_pixels']}픽셀, 최대 채널 차이는 {technical['max_initial_rgb_channel_difference']:.0f}이었으며 사전에 고정한 허용 범위 안이다. 모든 step의 입력 변환 검사 횟수와 실제 step 수가 일치한다.

ZIP CRC, 완료 기록, manifest·CSV·실행 코드·공유 helper의 해시, 사전 고정 계획과 원시 행의 순서를 확인했다. 모델 9개의 식별값과 설정은 이전 학습 분석 기록과 일치한다. 실제 가중치·초기 상태 HDF5는 서버에 있으므로 그 파일 자체를 로컬에서 다시 계산한 것은 아니며, 이번 ZIP에 담긴 식별값과 서버 검사 기록을 교차 확인했다.

## 2. 조건별 성공률

먼저 모델별로 같은 50개 사례의 3회 반복 성공률을 평균하고, 그 값을 학습 seed 3개에 대해 평균했다. ±는 학습 seed 간 표본 표준편차(%p)이며 신뢰구간이 아니다.

| 설정 표준편차 | 기본 입력 1.0배 | 어두운 입력 0.8배 | 어두움−기본 |
|---|---:|---:|---:|
{chr(10).join(lines)}

이번 실행에서 0.10의 평균 성공률이 두 입력 조건 모두 가장 높았다. 0.05 대비 차이는 기본 입력 +{(get('sigma010',1.)['mean_success_rate']-get('sigma005',1.)['mean_success_rate'])*100:.1f}%p, 어두운 입력 +{(get('sigma010',.8)['mean_success_rate']-get('sigma005',.8)['mean_success_rate'])*100:.1f}%p다. 특히 어두운 입력은 0.05의 351/450과 0.10의 355/450으로 합계 성공이 4회 차이다. 이 450회는 학습 모델 3개×같은 초기 상태 50개×반복 3회의 실행 수이며, 독립 초기 사례 450개를 뜻하지 않는다.

0.02는 기본 입력에서 0.05보다 약 1.3%p 높고 어두운 입력에서는 6.0%p 낮았다. 따라서 작은 분산·중간 분산·큰 분산의 순서에 따라 성공률이 단순하게 단조 증가하거나 감소한 것은 아니다. 이번 표의 0.05 값은 과거 성공률을 가져온 것이 아니라 같은 평가 실행에서 다시 측정한 값이다.

## 3. seed별 결과와 평균의 한계

| 설정 표준편차 | 학습 seed | 최종 검증 MSE | 기본 입력 성공률 | 어두운 입력 성공률 |
|---|---:|---:|---:|---:|
{chr(10).join(detail)}

0.10/seed 3은 두 입력에서 반복 세 번 모두 45/50 성공하여 평균 90%였다. 반면 0.10/seed 1은 두 입력 모두 0.05/seed 1보다 낮았다. 같은 seed 번호로 비교한 0.10−0.05의 차이는 다음과 같다. 같은 번호가 완벽한 결정론적 대응 실험을 보장하는 것은 아니다.

| 학습 seed | 기본 입력 차이 | 어두운 입력 차이 |
|---|---:|---:|
{chr(10).join(delta)}

어두운 입력 평균이 0.9%p 높다는 값 뒤에는 seed 1의 −18.0%p, seed 2의 +12.7%p, seed 3의 +8.0%p처럼 서로 다른 양상이 있다. 조건별 학습 seed가 세 개뿐이고 변동이 크므로 0.10이 통계적으로 우월하다거나 일반적인 최적 조건이라고 주장하지 않는다. 높은 성공률의 seed 3만 골라 대표 성과로 제시하지 않는다.

## 4. 검증 MSE와 성공률의 순위가 달랐다

원본 검증 행동 MSE 평균은 0.02={train['summary']['sigma002']['mean_validation_mse']:.5f}, 0.05={train['summary']['sigma005']['mean_validation_mse']:.5f}, 0.10={train['summary']['sigma010']['mean_validation_mse']:.5f}로 0.05가 가장 낮았다. 반면 평균 작업 성공률은 이번 실행에서 0.10이 가장 높았다.

이 MSE는 epoch 50에서 원본 검증 데이터의 10배치로 집계한 값이다. 앞선 분석에서 epoch별 변동도 확인했다. 따라서 전체 검증 데이터의 정확한 기대 오차와 성공률 사이 관계를 입증한 것으로 확대하지 않는다. 학습 후반 10 epoch의 보조 평균에서도 0.05가 가장 낮았지만, 그것 역시 단일 최종 모델의 전체 검증 성능을 측정한 것은 아니다.

예를 들어 seed 2에서는 0.05의 검증 MSE가 0.04439로 0.10의 0.07887보다 낮지만, 기본 입력 성공률은 56.7% 대 72.7%, 어두운 입력은 69.3% 대 82.0%로 0.10이 높았다. 원본 전문가 관측에서 행동값을 얼마나 가깝게 예측하는지와, 자기 행동으로 상태를 바꾸며 큐브를 들어 올리는지는 다른 평가다. 이 실험에서는 검증 MSE만으로 작업 성공률 순위를 결정하기 어려웠다. 이것이 MSE가 쓸모없다거나 두 지표가 언제나 무관하다는 뜻은 아니다.

## 5. 어두운 입력과 반복 변동의 해석

0.05는 어두운 입력에서 기본 입력보다 평균 성공률이 5.8%p 높았고, 0.10은 0.7%p 높았으며 0.02는 1.6%p 낮았다. 디지털 밝기 변환을 넣었다고 모든 정책의 성공률이 반드시 낮아지는 것은 아니다. 관측이 달라지면 정책이 선택하는 행동과 이후 궤적도 달라질 수 있다. 어떤 작업 단계의 어떤 행동이 이 차이를 만들었는지는 이번 성공/실패 집계만으로 특정하지 않는다. 이 결과를 실제 조명 변화 전반에서 더 강건하다는 증거로 확대하지 않는다.

모델×입력 밝기×초기 사례의 조합 900개 중 {technical['changing_repeat_groups']}개({100*technical['changing_repeat_groups']/900:.1f}%)는 반복에 따라 성공 여부가 바뀌었다. 가장 큰 반복 성공률 범위는 {technical['largest_repeat_span_pp']:.1f}%p였다. 반복별 원시 결과를 보존하고, 결과가 같아질 때까지 추가 반복하지 않았다. 초기 RGB의 작은 차이와 성공 변동이 함께 관측되었다는 사실만으로 그 원인 관계를 주장하지 않는다.

## 6. 연구 질문에 대한 현재 답

평균과 범위, 무작위 배치를 고정하고 밝기 계수 분포의 폭을 바꿨을 때 검증 행동 MSE와 작업 성공률의 양상이 달라졌다. 이번 조건에서는 중간 분포 폭 0.05가 가장 낮은 평균 검증 MSE를 보였지만, 넓은 분포 폭 0.10이 가장 높은 평균 작업 성공률을 보였다. 어두운 입력에서는 0.05와 0.10의 평균 차이가 작고 seed에 따라 순위가 바뀌므로 넓은 분포가 일관되게 우월하다고 결론 내릴 수 없다.

이제 RQ2의 예정된 본 학습과 기본/어두운 입력 성공률 평가를 모두 마쳤다. 이 범위에서는 다시 학습하거나 평가를 반복해야 할 기술적 오류가 발견되지 않았다. 후속 작업은 RQ1과 RQ2의 결과를 묶어 질문·통제 조건·관찰·한계를 정리하는 것이 우선이다. 추가 실험은 보고 목적과 남은 기간에 따라 별도로 결정한다.

## 7. 결론의 범위

- Lift 한 과제, 시뮬레이터, epoch 50 정책, 학습 seed 3개에서의 탐색적 결과다.
- 평가 초기 상태는 이전 개발에서 사용한 50개이며 새 독립 평가 집합이 아니다.
- 반복을 독립 사례나 추가 학습 seed로 계산하지 않는다.
- 실제로 계수를 생성한 분포는 범위 제한 전 표준편차 0.02·0.05·0.10이고, 실제 계수 표준편차는 약 0.0200·0.0440·0.0540이다.
- 분포 폭과 인접 프레임 변화 크기가 함께 달라지므로 노이즈 정규화·RNN 기억·인과 혼동의 메커니즘은 입증하지 않았다.
- 0.8배 디지털 입력은 학습 계수 범위의 경계다. 범위 밖 변화·다른 시점·물체·실제 로봇 전반의 일반화는 확인하지 않았다.
- RQ2는 모두 밝기 증강 조건의 비교이며 무증강 대비 개선을 검증한 비교가 아니다.

## 8. 노션·면담 기록용 문단

밝기 계수의 분포 폭에 따른 정책 성능을 비교하기 위해 표준편차 0.02·0.05·0.10 조건의 학습 seed별 최종 모델 9개를 공통 초기 상태 50개에서 기본 및 0.8배 밝기 입력으로 3회씩 평가했다. 총 2,700회 평가가 정상 완료되었으며, 평균 성공률은 기본 입력에서 73.6%·72.2%·78.2%, 어두운 입력에서 72.0%·78.0%·78.9%였다. 원본 검증 MSE가 가장 낮았던 조건은 0.05였으나 평균 작업 성공률은 0.10이 가장 높아, 행동 예측 오차와 실제 작업 성능의 순위가 일치하지 않는 결과를 확인했다. 다만 어두운 입력에서 0.05와 0.10의 차이는 0.9%p이고 학습 seed별 차이가 커, 0.10의 일관된 우월성이나 최적성을 주장하지 않는다.
'''
    (out/'분산실험_성공률평가_결과분석.md').write_text(text,encoding='utf-8')


if __name__=='__main__':main()
