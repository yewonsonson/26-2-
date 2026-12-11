"""Audit the three mixed-direction training records and compare offline MSE only."""
import argparse
import copy
import csv
import hashlib
import json
import statistics as stats
import sys
import zipfile
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path

from analyze_brightness_order_training import parse_log


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--parent-archive',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--plot-dependencies',type=Path)
    args=p.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    digest=lambda b:hashlib.sha256(b).hexdigest();runs=[];curves={};baseline={};epoch_rows=[]
    with zipfile.ZipFile(args.archive) as z,zipfile.ZipFile(args.parent_archive) as old:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        prefix=next(n for n in z.namelist() if n.endswith('/manifest.json')).rsplit('/',1)[0]+'/'
        op=next(n for n in old.namelist() if n.endswith('/collection_audit.json')).rsplit('/',1)[0]+'/'
        mb=z.read(prefix+'manifest.json');m=json.loads(mb);parent=json.loads(old.read(op+'manifest.json'))
        collection=json.loads(z.read(prefix+'collection_audit.json'))
        assert collection['status']=='verified' and collection['model_count']==3 and not collection['policy_success_evaluated']
        assert m['status']=='audit_passed' and m['condition']=='mixed_direction'
        assert m['parent_manifest_sha256']==digest(old.read(op+'manifest.json'))
        assert m['distribution']==parent['distribution']
        assert (m['source_train_demos'],m['source_valid_demos'],m['derived_train_demos'],m['derived_valid_demos'])==(180,20,540,20)
        assert m['valid_mapping']==parent['valid_mapping']
        expected_mapping={(r['source'],r['replica'],r['derived'],r['length']) for r in parent['train_mapping']}
        assert {(r['source'],r['replica'],r['derived'],r['length']) for r in m['train_mapping']}==expected_mapping
        assert len(m['train_mapping'])==540
        by_source=defaultdict(list)
        for row in m['train_mapping']:by_source[row['source']].append(row['direction'])
        assert len(by_source)==180 and all(len(v)==3 and set(v)=={'brightening','darkening'} for v in by_source.values())
        assert dict(Counter(r['direction'] for r in m['train_mapping']))==m['direction_demo_counts']==dict(brightening=270,darkening=270)
        frames=Counter()
        for row in m['train_mapping']:frames[row['direction']]+=row['length']
        assert dict(frames)==m['direction_frame_counts'] and sum(frames.values())==25920
        for mode in ('brightening','darkening'):assert m['parent_dataset_sha256'][mode]==parent['outputs'][mode]['sha256']
        for field in ('mean','std','min','max'):
            assert abs(m['empirical_coefficients'][field]-parent['empirical_coefficients']['brightening'][field])<1e-6
        audit_runs={r['training_seed']:r for r in collection['runs']};assert len(audit_runs)==3
        for seed in (1,2,3):
            record=json.loads(z.read(prefix+f'main_seed{seed}_completed.json'))
            assert record['status']=='completed' and record['phase']=='main' and record['training_seed']==seed
            assert record['manifest_sha256']==digest(mb)
            cb=z.read(prefix+f'mixed_seed{seed}.json');lb=z.read(prefix+f'logs/main_mixed_seed{seed}.log')
            assert digest(cb)==record['config_sha256']==audit_runs[seed]['config_sha256']==m['configs'][f'mixed_seed{seed}.json']
            assert digest(lb)==audit_runs[seed]['log_sha256']
            assert record['checkpoint_sha256']==audit_runs[seed]['checkpoint_sha256']
            cfg,records=parse_log(lb.decode('utf-8'));assert cfg==json.loads(cb)
            assert cfg['train']['seed']==seed and cfg['train']['data']==[dict(path=m['dataset']['path'])]
            original=json.loads(old.read(op+f'shuffled_seed{seed}.json'))
            def normalized(c):
                c=copy.deepcopy(c);c['experiment'].pop('name');c['train'].pop('data');c['train'].pop('output_dir');return c
            assert normalized(cfg)==normalized(original),'Mixed/control learning settings differ'
            curves[('mixed_direction',seed)]=records
            for epoch in range(1,51):epoch_rows.append(dict(seed=seed,epoch=epoch,train_mse=records['Train'][epoch]['Loss'],validation_mse=records['Validation'][epoch]['Loss']))
            runs.append(dict(seed=seed,train_first=records['Train'][1]['Loss'],train_final=records['Train'][50]['Loss'],
                             validation_first=records['Validation'][1]['Loss'],validation_final=records['Validation'][50]['Loss'],
                             validation_last10=stats.mean(records['Validation'][i]['Loss'] for i in range(41,51)),
                             seconds=(datetime.fromisoformat(record['finished_utc'])-datetime.fromisoformat(record['started_utc'])).total_seconds(),
                             checkpoint=record['checkpoint'],checkpoint_sha256=record['checkpoint_sha256']))
        for mode in ('shuffled','brightening','darkening'):
            values=[]
            for seed in (1,2,3):
                _,records=parse_log(old.read(op+f'logs/main_{mode}_seed{seed}.log').decode('utf-8'))
                curves[(mode,seed)]=records;values.append(records['Validation'][50]['Loss'])
            baseline[mode]=dict(mean=stats.mean(values),sample_sd=stats.stdev(values),seed_values=values)
    mixed_values=[r['validation_final'] for r in runs]
    baseline['mixed_direction']=dict(mean=stats.mean(mixed_values),sample_sd=stats.stdev(mixed_values),seed_values=mixed_values)
    summary=dict(source_zip=str(args.archive.resolve()),source_sha256=digest(args.archive.read_bytes()),status='completed',
                 models=3,train_epoch_records=150,validation_epoch_records=150,total_updates=15000,
                 dataset_demo_counts=m['direction_demo_counts'],dataset_frame_counts=m['direction_frame_counts'],
                 coefficient_distribution=m['empirical_coefficients'],adjacent_coefficient_change=m['mean_abs_coefficient_step'],
                 main_learning_settings_match_existing_shuffled=True,runs=runs,comparison=baseline,
                 validation_last10_mean=stats.mean(r['validation_last10'] for r in runs),
                 policy_success_evaluated=False,
                 audit_scope='Local manifest, mapping, config/log hashes and logged configs verified. Actual HDF5/weights absent; collector records server-side checkpoint verification.')
    (out/'verified_mixed_training_analysis.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,rows in [('epoch_metrics.csv',epoch_rows),('final_metrics.csv',runs)]:
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if args.plot_dependencies:sys.path.insert(0,str(args.plot_dependencies.resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(shuffled='#2563eb',mixed_direction='#059669',brightening='#d97706',darkening='#7c3aed')
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
    for mode in ('shuffled','mixed_direction'):
        for seed in (1,2,3):axs[0].plot(range(1,51),[curves[(mode,seed)]['Validation'][i]['Loss'] for i in range(1,51)],color=colors[mode],lw=.8,alpha=.25)
        axs[0].plot(range(1,51),[stats.mean(curves[(mode,s)]['Validation'][i]['Loss'] for s in (1,2,3)) for i in range(1,51)],color=colors[mode],lw=2,label=mode)
    axs[0].set(title='Clean validation MSE: mixed vs shuffled',xlabel='Epoch (100 updates)',ylabel='Action MSE');axs[0].legend(fontsize=8)
    for x,mode in enumerate(('shuffled','mixed_direction','brightening','darkening')):
        g=baseline[mode];axs[1].errorbar(x,g['mean'],yerr=g['sample_sd'],fmt='s',capsize=4,color=colors[mode])
        for delta,value in zip((-.1,0,.1),g['seed_values']):axs[1].scatter(x+delta,value,color=colors[mode],alpha=.7,s=25)
    axs[1].set(title='Epoch 50: means +/- sample SD across 3 seeds',ylabel='Clean validation MSE',xticks=range(4),xticklabels=['shuffled','mixed','brightening','darkening'],ylim=(0,None))
    for ax in axs:ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Mixed-direction BC-RNN training / same coefficient pools and learning settings\nOffline prediction error only: mixed-policy task success is NOT evaluated yet',fontsize=11)
    fig.savefig(out/'mixed_training_comparison.png',dpi=170);fig.savefig(out/'mixed_training_comparison.svg');plt.close(fig)
    lines=['# 방향 혼합 조건 학습 결과와 성공률 평가 계획','','실험·분석 기준일: 2026-11-11 (한국 시간). 다운로드된 기록만 분석했으며 새 서버 작업은 실행하지 않았다.','',
           '## 1. 데이터 구성과 통제','','기존 밝아짐/어두워짐 복제 시연에서 방향을 선택하여 새 계수를 뽑지 않고 혼합 조건을 만들었다. 원본 학습 180개에서 파생 학습 540개, 원본 검증 20개를 유지했다. 원본 시연마다 두 방향이 모두 포함된다. 방향 배정 seed는 3101이며 기존 계수 생성 seed 2101과 구분한다.',
           '시연 개수는 밝아짐 270개·어두워짐 270개다. 프레임 수는 12,972개·12,948개(약 50.05%·49.95%)로 길이 차이 때문에 완전히 반반은 아니다. 전체 25,920개 학습 프레임의 계수 평균 0.899903·표준편차 0.044004이며 이전 조건과 일치했다. 평균 인접 절대 계수 변화량은 약 0.003725로 단조 조건 수준이다.',
           'ZIP에서는 매핑, source/replica/길이, 방향 수, 통계, 설정 신원을 확인했다. 실제 HDF5 픽셀 배열과 모델 가중치는 ZIP에 없으므로 로컬에서 다시 직접 검사한 것은 아니다. 데이터 생성기의 audit와 서버 수집기의 해시 검사 기록을 근거로 구분해 기록한다.','',
           '## 2. 학습 완료 확인','','학습 seed 1·2·3의 모델 3개 모두 최종 epoch 50까지 완료했다. 모델당 5,000 업데이트, 합계 15,000 업데이트다. 150개 학습 epoch와 150개 검증 epoch의 로그를 확인했고 모든 수치는 유한했다. 실제 로그의 설정과 저장 설정이 같고, 기존 무작위와 모델/optimizer/학습량/검증 설정이 동일했다.','',
           '## 3. 최종 epoch 50 결과','','| 학습 seed | 학습 MSE | 원본 검증 MSE | 마지막 10 epoch 검증 MSE 평균 |','|---|---:|---:|---:|']
    for r in runs:lines.append(f'| {r["seed"]} | {r["train_final"]:.6f} | {r["validation_final"]:.6f} | {r["validation_last10"]:.6f} |')
    lines+=['',f'최종 검증 MSE 평균은 {stats.mean(mixed_values):.6f}, seed 간 표본 표준편차는 {stats.stdev(mixed_values):.6f}다. 최종 학습 MSE 평균은 {stats.mean(r["train_final"] for r in runs):.6f}다.','',
            '## 4. 기존 조건과의 행동 예측 비교','','| 조건 | 최종 원본 검증 MSE 평균 | seed 간 표본 SD |','|---|---:|---:|']
    for mode in ('shuffled','mixed_direction','brightening','darkening'):
        g=baseline[mode];lines.append(f'| {mode} | {g["mean"]:.6f} | {g["sample_sd"]:.6f} |')
    lines+=['','세 seed 각각에서 혼합의 최종 검증 MSE는 기존 무작위보다 크고 밝아짐·어두워짐보다 작았다. 같은 계수 분포에서 두 방향을 함께 포함한 구성이 한 방향만 포함한 조건보다 낮은 원본 행동 예측 오차를 보였다는 관찰이다. 통계적 유의성이나 방향 혼합의 일반적 우월성을 검증한 것은 아니다.',
            'seed 3의 최종 검증 MSE 0.06919는 seed 1·2보다 높았다. 또한 검증 손실이 모든 seed에서 학습 시작보다 감소한 것은 아니다. 최저 손실 epoch를 사후 선택하지 않고 사전에 정한 epoch 50을 유지한다. 마지막 10 epoch 평균을 보아도 혼합 0.05072는 무작위 0.04004와 밝아짐 0.07256 사이였지만 이는 보조 진단이다.',
            '학습 MSE 감소는 데이터의 행동을 맞추는 방향으로 학습됐음을 보여준다. 원본 검증 MSE는 매 epoch 10개 배치의 오프라인 예측 오차이며 작업 성공률이 아니다. 앞선 실험에서도 개별 seed의 MSE와 성공률 순위가 항상 일치하지 않았으므로 성공률 향상을 아직 주장하지 않는다.','',
            '![혼합 학습 결과](mixed_training_comparison.png)','',
            '## 5. 다음 실제 작업 평가','','새 혼합 모델 3개와 기존 무작위 모델 3개를 같은 실행 묶음에서 비교한다. 기존 무작위 모델을 재학습하지 않는다. 모든 모델은 최종 epoch 50을 사용한다. 연결 검사는 6모델×2상태×2밝기×1회=24회이며 본 평가와 합산하지 않는다. 본 평가는 공통 초기 상태 50개×6모델×2밝기×3반복=1,800회다. horizon 400, 계수는 한 실행 내내 1.0 또는 0.8을 유지한다.',
            '이번 실행 내 무작위 기준과 혼합 후보를 비교하며, 과거 무작위 평균 72.4%/77.3%를 이번의 대조군 수치로 대신하지 않는다. 세 학습 seed의 평균과 변동, 같은 모델/상태의 평가 반복 변동을 구분한다. 기존 한 방향 조건의 결과는 참고로 보존한다.','',
            '## 6. 노션용 기록','','기존 밝아짐·어두워짐 증강 시연을 방향별 270개씩 선택하여 총 540개의 방향 혼합 학습 데이터를 구성하였다. 원본 시연마다 두 방향을 모두 포함했고 기존 밝기 계수 목록과 원본 검증 시연을 유지하였다. BC-RNN을 학습 seed 1·2·3에서 각각 5,000회 업데이트하여 모델 3개를 저장하였다. 최종 원본 검증 MSE 평균은 0.05641로 무작위 0.04338보다 크고 한 방향 조건인 밝아짐 0.06943·어두워짐 0.22302보다 작았다. 이는 오프라인 행동 예측 결과이며 작업 성공률 개선은 아직 확인하지 않았다. 다음에는 새 혼합 모델과 기존 무작위 모델을 공통 초기 상태에서 함께 평가한다.','',
            f'원본 ZIP: `{args.archive.resolve()}`',f'원본 SHA-256: `{summary["source_sha256"]}`']
    (out/'방향혼합_학습결과와평가계획_2026-11-11.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8');print(json.dumps(dict(comparison=baseline,runs=runs,output=str(out.resolve())),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
