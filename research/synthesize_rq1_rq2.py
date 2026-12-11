"""Cross-check completed primary archives and synthesize bounded research claims."""
import csv
import hashlib
import io
import json
import math
import statistics as st
import sys
import zipfile
from pathlib import Path

from evaluate_brightness_order import summarize_order


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(raw):return hashlib.sha256(raw).hexdigest()
def member(z,suffix):
    names=[n for n in z.namelist() if n.endswith('/'+suffix)];assert len(names)==1,(suffix,names)
    return z.read(names[0])


def load_evaluation(path,expected_sha,conditions):
    assert digest(path.read_bytes())==expected_sha
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        manifest= json.loads(member(z,'run_manifest.json'));summary=json.loads(member(z,'summary.json'))
        assert manifest['status']==summary['status']=='completed'
        rows=list(csv.DictReader(io.StringIO(member(z,'episode_results.csv').decode())))
        for row in rows:
            for k in ('sequence','repeat','training_seed','success','steps','input_transform_checks'):row[k]=int(row[k])
            row['factor']=float(row['factor']);row['initial_rgb_exact']=row['initial_rgb_exact']=='True'
            assert row['input_transform_checks']==row['steps']
            assert float(row['state_restore_max_abs_error'])<=1e-10
            assert float(row['initial_rgb_max_channel_difference'])<=1
            assert float(row['initial_rgb_changed_fraction'])<=.001
            plan=manifest['plan'][row['sequence']-1]
            assert all(row[k]==plan[k] for k in ('repeat','model','case_id','factor'))
        assert len(rows)==manifest['completed_rollouts']==manifest['planned_rollouts']
        assert [r['sequence'] for r in rows]==list(range(1,len(rows)+1))
        result=summarize_order(rows,manifest['models'],[c['case_id'] for c in manifest['cases']],3,'main',conditions)
        assert result['conditions']==summary['conditions']
        for name in manifest['models']:
            assert result['models'][name]['by_factor']==summary['models'][name]['by_factor']
        return manifest,summary


def main():
    base=Path(__file__).resolve().parent;analysis=base/'analysis';downloads=Path.home()/'Downloads'
    order=read(analysis/'brightness_order_20261110_153533_961/verified_training_analysis.json')
    order_eval=read(analysis/'brightness_order_eval_main_20261111_102019_15623/verified_evaluation_analysis.json')
    mixed=read(analysis/'brightness_mixed_20261111_175138_22321/verified_mixed_training_analysis.json')
    mixed_eval=read(analysis/'mixed_direction_eval_main_20261111_183411_9246/verified_mixed_evaluation_analysis.json')
    variance=read(analysis/'brightness_variance_20261118_003541_15831/verified_training_analysis.json')
    variance_eval=read(analysis/'brightness_variance_eval_main_20261118_110836_8205/verified_evaluation_analysis.json')
    diag=read(analysis/'order_diagnostic12_20261111_173001_13085/verified_diagnostic_analysis.json')
    specs=[('RQ1',downloads/'brightness_order_evaluation_main_latest.zip',order_eval['source_zip_sha256'],('shuffled','brightening','darkening')),
           ('RQ1_followup',downloads/'mixed_direction_evaluation_main_latest.zip',mixed_eval['source_sha256'],('shuffled','mixed_direction')),
           ('RQ2',downloads/'brightness_variance_evaluation_main_latest.zip',variance_eval['source_archive_sha256'],('sigma002','sigma005','sigma010'))]
    stages={};sources={};unique_models={}
    for name,path,sha,conditions in specs:
        manifest,summary=load_evaluation(path,sha,conditions)
        stages[name]=dict(manifest=manifest,summary=summary,conditions=conditions)
        sources[name]=dict(path=str(path),sha256=sha)
        for label,model in manifest['models'].items():
            unique_models.setdefault(model['sha256'],[]).append(dict(stage=name,label=label))
    assert len(unique_models)==18
    assert sum(x['manifest']['completed_rollouts'] for x in stages.values())==7200
    assert len({x['manifest']['initial_archive_sha256'] for x in stages.values()})==1
    assert all(x['manifest']['cases']==stages['RQ1']['manifest']['cases'] for x in stages.values())
    for seed in (1,2,3):
        assert stages['RQ1']['manifest']['models'][f'shuffled_seed{seed}']['sha256']==stages['RQ1_followup']['manifest']['models'][f'shuffled_seed{seed}']['sha256']==stages['RQ2']['manifest']['models'][f'sigma005_seed{seed}']['sha256']
    # Reopen frozen training archives and derive MSE from the individually verified records.
    train_archives=[('RQ1_training','brightness_order_all_seeds_records.zip',order['source_zip_sha256']),
                    ('mixed_training','mixed_direction_training_records_latest.zip',mixed['source_sha256']),
                    ('RQ2_training','brightness_variance_main_latest.zip',variance['source_main_archive_sha256'])]
    for name,filename,sha in train_archives:
        path=downloads/filename;assert digest(path.read_bytes())==sha
        with zipfile.ZipFile(path) as z:assert z.testzip() is None
        sources[name]=dict(path=str(path),sha256=sha)
    order_rows=order['completed_runs'];mse={}
    for mode in ('shuffled','brightening','darkening'):
        rows=sorted([r for r in order_rows if r['mode']==mode],key=lambda r:r['seed'])
        assert len(rows)==3 and all(r['updates']==5000 and r['train_final']<r['train_first'] for r in rows)
        mse[mode]=dict(mean=st.mean(r['validation_final'] for r in rows),sample_sd=st.stdev(r['validation_final'] for r in rows),
                       by_seed=[r['validation_final'] for r in rows],last10_mean=st.mean(r['validation_last10'] for r in rows))
    mse['mixed_direction']=dict(mean=st.mean(r['validation_final'] for r in mixed['runs']),
        sample_sd=st.stdev(r['validation_final'] for r in mixed['runs']),by_seed=[r['validation_final'] for r in mixed['runs']])
    for condition in ('sigma002','sigma005','sigma010'):
        s=variance['summary'][condition]
        mse[condition]=dict(mean=s['mean_validation_mse'],sample_sd=s['sample_sd_validation_mse'])
    assert mse['sigma005']['mean']==mse['shuffled']['mean']
    rq1=stages['RQ1']['summary']['conditions']
    for seed in range(3):
        assert mse['shuffled']['by_seed'][seed]<mse['brightening']['by_seed'][seed]<mse['darkening']['by_seed'][seed]
        for factor in ('1.0','0.8'):
            a=rq1['shuffled']['by_factor'][factor]['seed_mean_success_rates'][seed]
            assert a>rq1['brightening']['by_factor'][factor]['seed_mean_success_rates'][seed]
            assert a>rq1['darkening']['by_factor'][factor]['seed_mean_success_rates'][seed]
    coefficient_steps={}
    with zipfile.ZipFile(downloads/'brightness_order_all_seeds_records.zip') as z:
        diagnostics=list(csv.DictReader(io.StringIO(member(z,'schedule_diagnostics.csv').decode())))
        for mode in ('shuffled','brightening','darkening'):
            selected=[r for r in diagnostics if r['mode']==mode]
            coefficient_steps[mode]=sum(float(r['mean_abs_step'])*(int(r['length'])-1) for r in selected)/sum(int(r['length'])-1 for r in selected)
    coefficient_steps['mixed_direction']=mixed['adjacent_coefficient_change']
    tables=[]
    labels=dict(shuffled='무작위',brightening='점차 밝아짐',darkening='점차 어두워짐',mixed_direction='방향 혼합',
                sigma002='표준편차 0.02',sigma005='표준편차 0.05',sigma010='표준편차 0.10')
    for stage,entry in stages.items():
        for condition in entry['conditions']:
            metrics=entry['summary']['conditions'][condition]['by_factor']
            tables.append(dict(stage=stage,condition=condition,label=labels[condition],validation_mse_mean=mse[condition]['mean'],
                validation_mse_seed_sd=mse[condition]['sample_sd'],clean_success_rate=metrics['1.0']['mean_success_rate'],
                clean_seed_sd=metrics['1.0']['sample_sd_across_training_seeds'],dark_success_rate=metrics['0.8']['mean_success_rate'],
                dark_seed_sd=metrics['0.8']['sample_sd_across_training_seeds']))
    control_repeats=[]
    for stage,label in [('RQ1','shuffled'),('RQ1_followup','shuffled'),('RQ2','sigma005')]:
        selected=next(r for r in tables if r['stage']==stage and r['condition']==label)
        control_repeats.append(dict(stage=stage,clean=selected['clean_success_rate'],dark=selected['dark_success_rate']))
    result=dict(status='RQ1_RQ2_primary_sources_crosschecked',sources=sources,unique_trained_models=18,
        independent_training_seeds_per_condition=3,primary_rollouts=7200,unique_initial_cases=50,
        stage_tables=tables,coefficient_mean_abs_step=coefficient_steps,
        random_to_mixed_step_ratio=coefficient_steps['shuffled']/coefficient_steps['mixed_direction'],
        repeated_same_control=control_repeats,diagnostic_episodes=12,
        limits=['Separate evaluation batches must retain their own controls','18 models includes reused shuffled controls only once',
                '7200 rollouts are not independent cases','Only coefficient marginals matched, not final image distributions',
                'Temporal pattern/step size/task-phase exposure not separately identified','No RNN-specific mechanism or learned augmentation-search algorithm demonstrated'])
    out=analysis/'RQ1_RQ2_synthesis_2026-11-18';out.mkdir(exist_ok=True)
    (out/'verified_synthesis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'stage_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(tables[0]));writer.writeheader();writer.writerows(tables)
    plot(out,tables,stages)
    report(out,result)
    print(json.dumps(dict(status=result['status'],unique_models=18,primary_rollouts=7200,tables=tables,
                          step_ratio=result['random_to_mixed_step_ratio'],output=str(out)),indent=2,ensure_ascii=False))


def plot(out,tables,stages):
    sys.path.insert(0,str(Path(__file__).with_name('.analysis_dependencies')))
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10})
    fig,axes=plt.subplots(1,3,figsize=(15,5.4),dpi=170,sharey=True)
    for ax,stage,title in zip(axes,('RQ1','RQ1_followup','RQ2'),('RQ1: 계수 배치 순서','RQ1 보조: 시연별 방향 혼합','RQ2: 계수 분포 폭')):
        selected=[r for r in tables if r['stage']==stage];x=np.arange(len(selected))
        for field,sdfield,offset,color,label in [('clean_success_rate','clean_seed_sd',-.17,'#3478BC','기본 입력 1.0배'),
                                                ('dark_success_rate','dark_seed_sd',.17,'#E28A28','어두운 입력 0.8배')]:
            values=[r[field]*100 for r in selected]
            ax.bar(x+offset,values,width=.3,color=color,alpha=.85,label=label)
            for index,value in enumerate(values):
                factor='1.0' if field=='clean_success_rate' else '0.8'
                seed_values=stages[stage]['summary']['conditions'][selected[index]['condition']]['by_factor'][factor]['seed_mean_success_rates']
                for seed,(jitter,marker) in enumerate([(-.05,'o'),(0.,'s'),(.05,'^')]):
                    ax.scatter(index+offset+jitter,seed_values[seed]*100,s=19,color='#252525',marker=marker,
                               edgecolors='white',linewidth=.4,zorder=4,clip_on=False)
                ax.text(index+offset,value-7 if value>12 else value+3,f'{value:.1f}',ha='center',fontsize=9,
                        color='white' if value>12 else '#222222',fontweight='bold')
        ax.set(xticks=x,xticklabels=[r['label'].replace('표준편차 ','') for r in selected],ylim=(0,108),title=title)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('작업 성공률 (%)');axes[0].legend(loc='upper right',fontsize=8)
    fig.suptitle('RQ1·RQ2 결과 요약: 각 패널의 같은 실행 내 비교를 사용',fontsize=15)
    fig.text(.5,.012,'패널별 평가 실행은 다름 · 무작위/0.05 대조군은 동일한 3개 모델을 재평가\n막대는 평균 · 검은 점은 학습 seed별 결과 (○1·□2·△3) · 초기 상태 50개를 3회 반복',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.94));fig.savefig(out/'RQ1_RQ2_실험결과_종합.png');fig.savefig(out/'RQ1_RQ2_실험결과_종합.svg');plt.close(fig)


def report(out,r):
    def table(stage):
        return '\n'.join(f'| {x["label"]} | {x["validation_mse_mean"]:.5f} | {100*x["clean_success_rate"]:.1f}% | {100*x["dark_success_rate"]:.1f}% |'
                         for x in r['stage_tables'] if x['stage']==stage)
    text=f'''# RQ1·RQ2 통합 결과와 주장 정리

작성 기준: 2026년 11월 18일. 완료된 원본 ZIP 6개와 기존 검증 기록을 교차 확인했다. 이 문서 작성 과정에서는 새 서버 실행·학습·평가를 하지 않았다.

## 1. 연구의 중심을 한 문장으로 정리

로봇 모방학습에서 밝기 증강을 구성할 때, 시연 프레임에 밝기 계수를 배치하는 규칙과 그 계수의 분포 폭이 행동 예측 및 작업 수행에 어떻게 나타나는지 통제된 조건에서 비교했다.

현재 설명용 제목은 **밝기 증강의 시간적 배치와 계수 분포가 로봇 모방학습 정책의 성능에 미치는 영향**이 적절하다. 기존의 시간적 구성 품질은 배치 규칙을 뜻하는 것으로 풀어 설명한다. 품질을 독립적인 수치로 측정한 연구나 최적 증강 스케줄을 학습하는 알고리즘 연구로 소개하지 않는다.

핵심 결과는 (1) 같은 밝기 계수 목록을 사용해도 배치 규칙에 따라 정책 성능이 크게 달랐고, (2) 분포 폭 비교에서는 최저 검증 MSE 조건과 최고 평균 작업 성공률 조건이 달랐다는 것이다. 무작위 배치 또는 특정 표준편차가 모든 상황의 최적해라는 결론은 아니다.

## 2. 실제로 수행한 공통 실험 구성

공개 Lift PH 시연 200개에서 학습 원본 180개·검증 원본 20개를 시연 단위로 분리했다. 학습 시연당 3개 증강본으로 학습 시연 540개, 계수 적용 프레임 25,920개를 구성하고 검증 이미지는 원본으로 유지했다. robomimic BC-RNN과 robosuite/MuJoCo Lift를 사용했으며 RoboSplat 렌더링이나 실제 로봇 실험은 수행하지 않았다.

모델은 조건마다 학습 seed 1~3을 사용하고, 각각 50 epochs×100 updates=5,000회 업데이트했다. batch size 8, sequence length 10, 학습률 0.0001 등은 통제했다. 전체 시연을 한 번에 RNN에 넣은 것이 아니라 연속된 길이 10의 구간으로 학습했다. 최종 비교 모델은 epoch 50으로 사전에 고정했다.

시연의 원래 프레임 순서와 행동 정답은 바꾸지 않았다. 바꾼 것은 각 프레임 RGB에 곱하는 밝기 계수다. 계수는 미리 생성해 데이터에 고정했으며 학습 업데이트마다 새로 추첨하지 않았다. 학습 seed와 증강 데이터 생성 seed는 다른 개념이다.

오프라인 평가는 epoch당 원본 검증 데이터 10배치의 행동 MSE다. 최종 한 시점의 기록이며 검증 전체의 정확한 오차나 작업 성공률은 아니다. 온라인 평가는 모델이 자기 행동으로 상태를 바꾸며 최대 400 step까지 작업을 수행하고 환경의 성공 판정을 사용하는 것이다. 평가 입력은 기본 1.0배와 디지털 밝기 0.8배이며, 에피소드 내에서는 계수가 일정하다.

주요 비교는 RQ1 본 평가 2,700회, 방향 혼합 보조 평가 1,800회, RQ2 본 평가 2,700회다. 합계 7,200회지만 모두 같은 초기 상태 50개를 재사용했다. 고유 학습 모델은 6개 조건×3개 seed=18개이며, 무작위/0.05 모델 3개를 여러 비교에 재사용했다. 이를 새 학습 seed나 독립 평가 사례로 중복 계산하지 않는다. 시험 실행·초기 예비 실험·12회 정성 진단은 이 합계에 포함하지 않는다.

## 3. RQ1: 같은 밝기 계수 목록의 적용 순서를 바꾸면 어떻게 되는가?

### 질문과 통제

밝기 계수를 시연·복제본별로 같은 목록으로 맞추고, 프레임에 배정하는 순서를 무작위·점차 밝아짐·점차 어두워짐으로 구성하면 BC-RNN의 원본 검증 행동 오차와 기본/어두운 입력 작업 성공률이 어떻게 달라지는가?

계수는 평균 0.9, 절단 전 표준편차 0.05의 정규분포를 0.8~1.0으로 제한해 만들었다. 각 시연·복제본에서 정확히 같은 계수 multiset을 사용하고 정렬/순열 방식만 달리했다. 밝아짐은 계수를 오름차순, 어두워짐은 내림차순으로 배정한 것이다. 가장 밝아도 계수 1.0이므로 원본보다 밝게 만드는 실험은 아니다.

**일치시킨 것은 계수 목록이다.** 원본 프레임 내용과 곱해진 최종 이미지의 분포, 밝기–작업 진행 단계의 관계, 인접 프레임 밝기 변화량까지 같게 통제한 것은 아니다. 따라서 배치 규칙이 만든 전체 데이터 구성의 차이를 비교한 실험이다.

### 같은 본 평가 실행 안의 결과

표의 MSE와 성공률은 학습 seed 3개 평균이다.

| 배치 규칙 | 최종 검증 MSE ↓ | 기본 입력 성공률 | 0.8배 입력 성공률 |
|---|---:|---:|---:|
{table('RQ1')}

무작위는 세 seed 각각에서 두 단방향 조건보다 검증 MSE가 낮고, 두 입력의 성공률이 높았다. 이 반복된 양상은 RQ1의 가장 뚜렷한 관찰이다. 점차 어두워짐 모델들도 훈련 오차는 감소했지만 검증 오차와 성공률이 나빴으므로, 단순히 학습 프로그램이 실행되지 않은 결과는 아니다.

주의할 점은 밝아짐이 모든 seed와 입력에서 전혀 작업을 못한 것은 아니라는 것이다. 밝아짐의 어두운 입력 성공률은 seed 1에서 60%, seed 2·3에서 0%였고, 기본 입력에서는 각각 40.0%·8.7%·49.3%였다. 어두워짐은 기본 입력에서 seed 1의 1/150 성공 외에는 모두 실패했다. 실패 seed를 삭제하거나 재학습으로 교체하지 않았다.

### RQ1에서 쓸 수 있는 주장

> 이번 Lift·BC-RNN 설정에서는 동일한 시연별 밝기 계수 목록을 사용해도 배치 규칙에 따라 학습된 정책의 검증 오차와 작업 성공률이 크게 달랐다. 비교한 세 규칙 중 무작위 배치가 세 학습 seed 모두에서 두 단방향 배치보다 유리했다.

이것을 모든 환경에서 무작위가 최적이라는 주장, 시간적으로 부드러운 증강이 본질적으로 나쁘다는 주장, RNN의 기억 때문에 생긴 효과라는 주장으로 확대하지 않는다.

## 4. RQ1 보조 실험: 실패 진단과 시연별 방향 혼합

### 선택한 실패 사례 12회

seed 2 모델 3개×선택한 초기 상태 2개×입력 2개를 진단했다. 어두워짐 모델은 기본 입력의 두 사례에서 400 step 내내 열기 방향 명령을 냈고, 어두운 입력에서는 첫 행동부터 닫기 방향 명령을 냈다. 밝기가 다른 정책 행동과 실패 양상에 연결될 수 있다는 단서다. 선택 사례의 정성 진단이므로 전체 실패 원인의 분포나 원인 확률로 해석하지 않는다.

### 방향 혼합의 구성

동일한 계수 pool을 유지하면서, 모든 시연을 한 방향으로만 바꾸는 대신 각 원본 시연의 세 복제본에 밝아짐과 어두워짐을 모두 포함했다. 복제본 수는 전체 270개/270개로 균형을 맞췄고 프레임 수는 12,972/12,948로 조금 달랐다. 한 시연 안에서 밝아졌다 어두워지는 왕복 패턴이나 프레임마다 방향을 바꾸는 실험은 아니다.

### 이 보조 평가 실행 안의 직접 비교

| 조건 | 최종 검증 MSE ↓ | 기본 입력 성공률 | 0.8배 입력 성공률 |
|---|---:|---:|---:|
{table('RQ1_followup')}

혼합은 평균 성공률에서 무작위를 넘지 못했다. 무작위 대비 기본 −1.6%p, 어두운 입력 −4.2%p다. 동등성·비열등성을 검증한 것은 아니다. 앞선 단방향 조건의 극단적인 저성과와 달리 혼합은 세 seed 모두 작업을 수행했지만, 단방향 모델들은 이번 보조 실행에서 동시 평가한 대조군이 아니므로 그 비교는 앞선 결과와의 연결 관찰로 한정한다.

평균 인접 계수 변화량은 무작위 약 {r['coefficient_mean_abs_step']['shuffled']:.6f}, 혼합 약 {r['coefficient_mean_abs_step']['mixed_direction']:.6f}로 약 {r['random_to_mixed_step_ratio']:.1f}배 차이다. 따라서 이 설정에서 큰 프레임 간 무작위 변화가 있는 조건만 작업 수행이 가능했던 것은 아니다.

### 가설을 어떻게 다듬는가?

가설 A는 한 방향 배치가 밝기와 작업 진행 단계/행동 정답 사이에 특정 관계를 만들고, 정책이 그 관계에 민감해졌을 가능성이다. 방향 혼합은 하나의 고정된 방향 관계를 약화시킬 수 있으므로 진단과 혼합 결과는 이 가설을 살펴볼 근거가 된다. 그러나 정책이 실제로 밝기를 작업 단계의 대리 단서로 사용했는지는 입증하지 않았다.

가설 B는 프레임 간 다양한 밝기 변화가 학습에 도움이 되었을 가능성이다. 무작위의 높은 성능은 이 가설과 양립하지만, 변화량이 작은 혼합도 작업을 수행했으므로 그것만으로 모든 결과를 설명할 수는 없다. 이미지에 독립 가우시안 픽셀 노이즈를 더한 실험도 아니며, 무작위 증강이 새 의미 정보를 추가했다는 증거도 아니다. 두 가설은 서로 배타적일 필요가 없다.

혼합은 방향 다양성, 시간적 변화 크기, 작업 단계별 밝기 노출을 함께 바꾸므로 원인 하나를 분리한 ablation이 아니다. 혼합 결과는 설명 가설을 좁히는 보조 근거로 쓴다.

## 5. RQ2: 평균과 범위를 고정하고 계수 분포의 폭을 바꾸면 어떻게 되는가?

### 질문과 통제

무작위 배치를 유지하고 이론상 평균 0.9와 범위 0.8~1.0을 고정한 상태에서, 절단 전 표준편차를 0.02·0.05·0.10으로 바꾸면 최종 행동 예측 오차와 기본/어두운 입력 작업 성공률이 어떻게 달라지는가?

실제 저장 계수의 표준편차는 약 0.0200·0.0440·0.0540이다. 평균은 모두 약 0.8999다. 기존 0.05 계수의 누적확률 위치를 두 새 분포로 대응시켜 프레임별 상대적 순서를 유지했다. 원본 이미지에서 새 증강본을 만들었고 이미 증강된 이미지에 다시 곱하지 않았다. 이번 RQ2에서는 평균을 바꾸는 실험을 하지 않았으므로 평균과 분산 전체를 비교했다고 쓰지 않는다.

### 같은 본 평가 실행 안의 결과

| 설정 표준편차 | 최종 검증 MSE ↓ | 기본 입력 성공률 | 0.8배 입력 성공률 |
|---|---:|---:|---:|
{table('RQ2')}

0.05가 최저 평균 검증 MSE, 0.10이 최고 평균 작업 성공률을 보였다. 0.10−0.05 차이는 기본 +6.0%p, 어두운 입력 +0.9%p다. 그러나 어두운 입력에서 같은 seed 번호별 차이는 −18.0·+12.7·+8.0%p로 방향이 일치하지 않는다. 평균 차이를 일관된 우위나 최적성의 증거로 제시하지 않는다.

분산이 클수록 성공률이 단조롭게 좋아지거나 나빠지는 결과는 아니다. 작은 분포 폭 0.02는 기본 입력에서 0.05보다 조금 높지만 어두운 입력에서는 낮았다. 실제 조명 변화 전반이나 범위 밖 입력의 일반화를 확인한 것도 아니다.

### MSE와 성공률을 함께 측정한 의미

0.05/seed 2는 검증 MSE 0.04439, 0.10/seed 2는 0.07887이었지만 어두운 입력 성공률은 각각 69.3%·82.0%였다. 이번에 기록한 검증 MSE 순위만으로 작업 성공률 순위를 고르기 어려웠다.

MSE는 전문가 관측에서 행동값 차이를 측정하고, 성공률은 정책이 자기 행동으로 만든 궤적의 최종 작업 완료를 측정한다. 다만 현재 MSE는 epoch 50의 검증 10배치 값이며 epoch별 변동도 컸다. 후반 10 epoch 평균에서도 0.05가 가장 낮았지만 0.10과의 차이는 약 6.2%로, 최종 한 시점의 약 32.9%보다 작았다. MSE의 일반적인 무용성이나 지표 사이의 보편적인 무관함을 주장하지 않는다.

### RQ2에서 쓸 수 있는 주장

> 무작위 밝기 증강의 분포 폭을 비교한 이번 설정에서, 최저 평균 검증 행동 오차 조건과 최고 평균 작업 성공률 조건이 달랐다. 분포 폭에 따른 효과는 평가 입력과 학습 seed에 따라 달랐으며, 넓은 분포의 일관된 우월성은 확인되지 않았다.

## 6. 평가 실행을 섞지 않는 방법

무작위/0.05의 같은 모델 3개를 재평가한 평균 성공률은 RQ1에서 72.4%/77.3%, 혼합 보조 평가에서 71.6%/77.1%, RQ2에서 72.2%/78.0%였다. 새로 학습한 결과가 아니다. 각 표는 그 표의 동일 실행 안 대조군을 사용한다. 단방향과 혼합을 현재 동시에 평가했다고 쓰거나 여러 실행의 무작위 평균을 임의로 섞지 않는다.

같은 모델도 재평가 때 약간의 차이가 남았고 RQ2의 어두운 입력 차이 0.9%p도 작은 규모다. 이는 우위 주장을 신중하게 해야 하는 이유이며, 그 차이가 반드시 실행 잡음 때문이라는 증명은 아니다.

## 7. 현재 주장할 수 있는 것과 주장하면 안 되는 것

| 항목 | 현재 판단 |
|---|---|
| 같은 계수 목록의 배치 규칙에 따라 성능이 달랐다 | RQ1의 직접 비교가 뒷받침함 |
| 무작위가 두 단방향보다 유리했다 | 이번 세 seed·두 평가 입력 범위에서 뒷받침됨 |
| 모든 단방향 증강은 항상 나쁘다 | 불가. 밝아짐 seed 1의 어두운 입력 등 성공 사례가 있음 |
| 혼합이 무작위와 동등하거나 더 좋다 | 불가. 직접 비교 평균은 낮고 동등성 검증 없음 |
| 큰 시간적 노이즈가 좋은 성능의 유일 원인이다 | 불가. 작은 변화량의 혼합도 작업 수행, 기전 미분리 |
| 밝기–작업 단계의 지름길 학습이 원인이다 | 후보 가설. 정책의 실제 활용을 입증하지 않음 |
| 0.10이 최적 표준편차다 | 불가. 평균 차이와 seed별 결과가 일관되지 않음 |
| 이번 최종 검증 MSE와 작업 성공률의 순위가 달랐다 | RQ2 결과가 뒷받침함. MSE의 평가 범위를 명시해야 함 |
| RNN 기억 구조 때문에 발생한 효과다 | 불가. 비순환 BC 대조 실험을 하지 않음 |
| 증강이 무증강보다 개선되었다 | 본 비교 체계의 결론으로 불가. 무증강 다중 seed 대조군 없음 |
| 최적 스케줄을 자동 탐색하는 알고리즘을 개발했다 | 불가. 사전에 정한 규칙을 코드로 자동 생성·비교함 |
| 실제 로봇·미관측 조명 전반에서 강건성이 입증되었다 | 불가. Lift·개발 초기 상태 50개·디지털 0.8배 입력 범위임 |

## 8. 추가로 채울 일: 주장에 맞춰 선택

지금까지의 결과를 기술하는 데 새로운 학습을 반드시 해야 하는 기술적 결함은 발견하지 못했다. RQ1과 RQ2의 예정된 비교는 완료했다. 다음 작업을 전부 필수로 늘리지 말고, 강화하려는 주장에 따라 선택한다.

1. **지표 해석을 보강하려면 공통 고정 검증 평가를 우선 고려한다.** 기존 epoch 50 모델을 같은 검증 시퀀스 목록과 같은 집계 규칙으로 한 번씩 평가한다. 학습은 새로 하지 않는다. 최소 RQ2 9개, 전체 결과를 맞추려면 고유 18개 모델을 평가한다. RNN의 길이 10, 상태 초기화, 패딩과 loss 집계 규칙을 먼저 고정한다. 가능한 경우 검증 전체를 평가하되, 기존 10배치 값과 새 프로토콜 값을 구분해 보고한다. 결과가 좋은 모델로 교체하기 위한 절차가 아니다.

2. **RQ1의 이유를 공부하려면 기존 데이터의 밝기–진행률/행동 관계를 분석한다.** 저장된 계수와 전문가 그리퍼 명령 등으로 배치별 관계를 시각화한다. 계수와 진행률의 관계는 정렬 규칙 자체로 생긴다는 점을 명시하고, 정책이 그 관계를 실제 활용했다는 증거로 취급하지 않는다. 데이터 구조를 확인하는 분석이며 새 GPU 학습은 필요하지 않다.

3. **새 초기 상태에서의 일반화를 주장하려면 별도의 고정 평가 집합을 만든다.** 아직 사용하지 않은 상태 집합과 평가 횟수를 결과를 보기 전에 고정하고 모든 비교 모델에 공통 적용한다. 현재 개발 상태 결과를 지우지 않고 별도 결과로 제시한다. 단순히 같은 50개를 더 반복하는 것은 이 목적을 대신하지 못한다.

4. **RNN 특유의 효과를 주장하려면 비순환 BC 대조가 필요하다.** 추가 구현·학습·평가가 드는 확장이다. 현재 시간 안에 이를 하지 않으면 기전 주장을 제한하면 된다. 0.10의 일관된 우위를 목표로 한다면 추가 학습 seed도 고려해야 하지만, 현 단계의 기술적 결과를 정리하기 위한 필수 조건으로 두지 않는다.

가장 작은 보강 경로는 현재 결과를 유지하면서 공통 고정 검증 평가와 데이터 구조 분석을 수행하는 것이다. 그다음 새 초기 상태 평가가 필요한 주장을 할지 결정한다. 좋지 않은 seed만 골라 재학습하거나 가장 좋은 중간 checkpoint로 바꾸는 방식은 사용하지 않는다.

## 9. 연구 기여를 설명하는 문단

현재 기여는 새로운 증강 탐색 알고리즘의 제안보다, 밝기 계수의 주변분포·데이터 양·학습 설정을 통제한 배치 비교와, 오프라인 행동 오차 및 온라인 작업 성능을 함께 측정한 실증 분석에 있다. 동일 계수 목록의 배치만 바꿔도 성능이 같지 않았고, 분포 폭 비교에서는 검증 오차와 작업 성공률의 순위가 달랐다. 이 관찰은 증강 데이터를 구성할 때 계수 분포뿐 아니라 프레임·행동과의 결합 및 평가 지표를 함께 검토해야 한다는 실험적 근거다. 이것이 선행연구 전체에서 최초라는 독창성 주장은 별도의 문헌 검토 없이 하지 않는다.

## 10. 면담·보고용 핵심 설명

밝기 증강에서 동일한 계수 목록을 프레임에 어떻게 배치하는지와, 무작위 배치에서 계수 분포를 얼마나 넓게 잡는지를 나누어 실험했다. RQ1에서는 무작위 배치가 두 단방향 배치보다 세 학습 seed 모두에서 유리했다. 방향 혼합도 작업을 수행했기 때문에 무작위 밝기 변화의 노이즈만이 원인이라고 단정하지 않고, 밝기와 작업 진행 단계의 결합 가능성을 설명 가설로 두고 있다. RQ2에서는 표준편차 0.05가 검증 MSE 평균이 가장 낮았지만 0.10이 작업 성공률 평균은 가장 높았다. 다만 어두운 입력 차이는 0.9%p이고 seed별 차이가 커 최적 분포라고 주장하지 않는다. 현재는 이 관찰을 중심으로 주장을 정리하고, 필요하면 공통 고정 검증 평가와 기존 데이터 분석으로 해석을 보강하려 한다.
'''
    (out/'RQ1_RQ2_결과와주장_통합정리.md').write_text(text,encoding='utf-8')


if __name__=='__main__':main()
