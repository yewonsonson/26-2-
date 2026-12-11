"""Audit the downloaded nine-run archive and report training, not rollout success."""
import argparse
import copy
import csv
import hashlib
import io
import json
import math
import re
import statistics as stats
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

MODES = ('shuffled', 'brightening', 'darkening')
NAMES = dict(shuffled='무작위 순서', brightening='밝아지는 순서', darkening='어두워지는 순서')


def parse_log(raw):
    decoder = json.JSONDecoder()
    config = decoder.raw_decode(raw.split('============= New Training Run with Config =============', 1)[1].lstrip())[0]
    result = {'Train': {}, 'Validation': {}}
    for match in re.finditer(r'(?m)^(Train|Validation) Epoch (\d+)\s*\n', raw):
        group, epoch = match[1], int(match[2])
        assert epoch not in result[group], 'Duplicate epoch log'
        result[group][epoch] = decoder.raw_decode(raw[match.end():].lstrip())[0]
    assert 'finished run successfully!' in raw
    assert 'Traceback (most recent call last)' not in raw
    assert not re.search(r'(?m)^Epoch \d+ Rollouts took', raw)
    for group in result.values():
        assert set(group) == set(range(1, 51))
        for row in group.values():
            assert all(math.isfinite(v) for v in row.values())
            assert row['Loss'] == row['L2_Loss'] and row['Loss'] >= 0
    return config, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--plot-dependencies', type=Path)
    parser.add_argument('--report-date', default='2026-11-10')
    args = parser.parse_args()
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    runs, curves, epoch_rows, times = [], {}, [], []
    digest = lambda data: hashlib.sha256(data).hexdigest()
    with zipfile.ZipFile(args.archive) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == len(set(archive.namelist()))
        candidates = [x for x in archive.namelist() if x.count('/') == 1 and x.endswith('/manifest.json')]
        assert len(candidates) == 1
        prefix = candidates[0].rsplit('/', 1)[0] + '/'
        read = lambda name: archive.read(prefix + name)
        manifest_bytes = read('manifest.json'); manifest = json.loads(manifest_bytes)
        audit = json.loads(read('collection_audit.json'))
        assert manifest['status'] == 'audit_passed'
        assert audit['status'] == 'verified' and audit['model_count'] == 9
        assert audit['policy_success_evaluated'] is False
        audit_runs = {(x['mode'], x['seed']): x for x in audit['runs']}
        assert len(audit_runs) == 9
        common_config = None
        for seed in (1, 2, 3):
            record = json.loads(read(f'main_seed{seed}_completed.json'))
            assert record['status'] == 'completed' and record['training_seed'] == seed
            assert record['manifest_sha256'] == digest(manifest_bytes)
            assert len(record['runs']) == 3 and {r['mode'] for r in record['runs']} == set(MODES)
            seconds = (datetime.fromisoformat(record['finished_utc']) - datetime.fromisoformat(record['started_utc'])).total_seconds()
            times.append(dict(seed=seed, seconds=seconds, start_kst=(datetime.fromisoformat(record['started_utc']) + timedelta(hours=9)).strftime('%Y-%m-%d %H:%M:%S'),
                              finish_kst=(datetime.fromisoformat(record['finished_utc']) + timedelta(hours=9)).strftime('%Y-%m-%d %H:%M:%S')))
            for run in record['runs']:
                mode = run['mode']; key = (mode, seed)
                config_bytes = read(f'{mode}_seed{seed}.json')
                log_bytes = read(f'logs/main_{mode}_seed{seed}.log')
                assert digest(config_bytes) == run['config_sha256'] == manifest['configs'][f'{mode}_seed{seed}.json'] == audit_runs[key]['config_sha256']
                assert digest(log_bytes) == audit_runs[key]['log_sha256']
                assert run['checkpoint_sha256'] == audit_runs[key]['checkpoint_sha256']
                config, records = parse_log(log_bytes.decode('utf-8', errors='replace'))
                assert config == json.loads(config_bytes), 'Logged and prepared configurations differ'
                assert config['train']['seed'] == seed and config['train']['num_epochs'] == 50
                assert config['experiment']['epoch_every_n_steps'] == 100
                assert config['experiment']['validate'] and config['train']['hdf5_validation_filter_key'] == 'valid'
                assert not config['experiment']['rollout']['enabled']
                assert config['experiment']['ckpt_path'] is None
                assert config['train']['data'][0]['path'] == manifest['outputs'][mode]['path']
                normalized = copy.deepcopy(config)
                normalized['experiment'].pop('name')
                for name in ('data', 'seed', 'output_dir'): normalized['train'].pop(name)
                if common_config is None: common_config = normalized
                assert normalized == common_config, 'Non-treatment training settings differ'
                curves[key] = records
                for epoch in range(1, 51):
                    epoch_rows.append(dict(mode=mode, seed=seed, epoch=epoch,
                                           train_mse=records['Train'][epoch]['Loss'], validation_mse=records['Validation'][epoch]['Loss']))
                run_summary = dict(mode=mode, seed=seed, updates=5000, train_first=records['Train'][1]['Loss'],
                                   train_final=records['Train'][50]['Loss'], validation_first=records['Validation'][1]['Loss'],
                                   validation_final=records['Validation'][50]['Loss'],
                                   validation_last10=stats.mean(records['Validation'][i]['Loss'] for i in range(41, 51)),
                                   validation_min_epoch=min(records['Validation'], key=lambda i: records['Validation'][i]['Loss']),
                                   checkpoint=run['checkpoint'], checkpoint_sha256=run['checkpoint_sha256'])
                runs.append(run_summary)
        diagnostics = list(csv.DictReader(io.StringIO(read('schedule_diagnostics.csv').decode('utf-8'))))
        assert len(diagnostics) == 540 * 3
        by_demo = {}
        for row in diagnostics:
            by_demo.setdefault((row['source'], row['replica'], row['derived']), {})[row['mode']] = row
        assert len(by_demo) == 540
        for rows in by_demo.values():
            assert set(rows) == set(MODES)
            for field in ('length','min','max'): assert len({row[field] for row in rows.values()}) == 1
            for field in ('mean','std'):
                assert max(float(row[field]) for row in rows.values()) - min(float(row[field]) for row in rows.values()) < 1e-6
            assert int(rows['brightening']['decreasing_steps']) == 0 and int(rows['darkening']['increasing_steps']) == 0
        groups = {}
        for mode in MODES:
            selected = [r for r in runs if r['mode'] == mode]
            schedules = [r for r in diagnostics if r['mode'] == mode]
            groups[mode] = dict(train_final_mean=stats.mean(r['train_final'] for r in selected),
                                validation_final_mean=stats.mean(r['validation_final'] for r in selected),
                                validation_final_sample_sd=stats.stdev(r['validation_final'] for r in selected),
                                validation_last10_mean=stats.mean(r['validation_last10'] for r in selected),
                                mean_abs_coefficient_step=sum(float(r['mean_abs_step']) * (int(r['length']) - 1) for r in schedules) / sum(int(r['length']) - 1 for r in schedules))
    summary = dict(report_date=args.report_date, source_zip=str(args.archive.resolve()), source_zip_sha256=digest(args.archive.read_bytes()),
                   log_count=9, train_epoch_records=450, validation_epoch_records=450, total_updates=45000,
                   audit_scope='Local ZIP integrity, configs and log hashes independently checked. Model weights/HDF5 absent; server collector reports checkpoint hash checks.',
                   completed_runs=runs, groups=groups, training_intervals=times, total_training_interval_seconds=sum(x['seconds'] for x in times),
                   distribution=manifest['distribution'], empirical_coefficients=manifest['empirical_coefficients'],
                   conditions_match_except_treatment_name_data_path_and_seed=True,
                   validation_batches_per_epoch=common_config['experiment']['validation_epoch_every_n_steps'],
                   batch_size=common_config['train']['batch_size'], policy_success_evaluated=False)
    (out/'verified_training_analysis.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    with (out/'epoch_metrics.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(epoch_rows[0]));writer.writeheader();writer.writerows(epoch_rows)
    with (out/'final_metrics.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(runs[0]));writer.writeheader();writer.writerows(runs)
    # Standard scientific figure: individual seeds, means and sample SD (not CI).
    if args.plot_dependencies: sys.path.insert(0, str(args.plot_dependencies.resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(shuffled='#2563eb',brightening='#d97706',darkening='#7c3aed')
    fig, axes = plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for mode in MODES:
        for ax, group in ((axes[0,0], 'Train'),(axes[0,1], 'Validation')):
            for seed in (1,2,3): ax.plot(range(1,51),[curves[(mode,seed)][group][i]['Loss'] for i in range(1,51)],color=colors[mode],alpha=.20,lw=.8)
            ax.plot(range(1,51),[stats.mean(curves[(mode,s)][group][i]['Loss'] for s in (1,2,3)) for i in range(1,51)],color=colors[mode],label=mode,lw=1.8)
    axes[0,0].set(title='Training MSE (thin: seeds; thick: mean)',xlabel='Epoch (100 updates)',ylabel='Action MSE')
    axes[0,1].set(title='Clean validation MSE (10 batches / epoch)',xlabel='Epoch (100 updates)',ylabel='Action MSE')
    for ax in axes[0]: ax.legend(fontsize=8)
    for x,mode in enumerate(MODES):
        g=groups[mode]
        axes[1,0].errorbar(x,g['validation_final_mean'],yerr=g['validation_final_sample_sd'],fmt='s',color=colors[mode],capsize=5,ms=7)
        for offset,seed in zip((-.12,0,.12),(1,2,3)):
            v=next(r['validation_final'] for r in runs if r['mode']==mode and r['seed']==seed)
            axes[1,0].scatter(x+offset,v,color=colors[mode],s=25,alpha=.7)
        axes[1,1].bar(x,g['mean_abs_coefficient_step'],color=colors[mode],alpha=.8)
        axes[1,1].text(x,g['mean_abs_coefficient_step'],f'{g["mean_abs_coefficient_step"]:.5f}',ha='center',va='bottom',fontsize=9)
    axes[1,0].set(title='Epoch 50: three seeds, mean +/- sample SD',ylabel='Clean validation MSE',xticks=range(3),xticklabels=MODES,ylim=(0,None))
    axes[1,1].set(title='Schedule difference: adjacent coefficient changes',ylabel='Mean absolute coefficient change',xticks=range(3),xticklabels=MODES)
    axes[1,1].margins(y=.18)
    for ax in axes.flat: ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Lift PH / brightness order / BC-RNN / training seeds 1, 2, 3\nTraining diagnostics only - task success has not been evaluated',fontsize=12)
    fig.savefig(out/'brightness_order_training_analysis.png',dpi=170)
    fig.savefig(out/'brightness_order_training_analysis.svg')
    plt.close(fig)
    lines = ['# 밝기 계수 적용 순서 비교 — 학습 실험 연구일지', '',f'실험일·분석 기준일: {args.report_date} (한국 시간).', '',
             '## 1. 지금 어디까지 진행했는가', '',
             '기존 무증강·고정 밝기·무작위 전환 정책의 기본/어두운 입력 평가를 마무리한 뒤, 밝기 계수의 분포를 공통으로 두고 적용 순서를 바꾸는 새 학습 실험을 수행했다. 새 모델은 무작위·밝아짐·어두워짐 3조건과 학습 seed 1·2·3의 조합으로 총 9개이며 모두 최종 epoch 50까지 완료했다. 새 9개 정책의 시뮬레이터 작업 성공률은 아직 평가하지 않았다.', '',
             '## 2. 왜 이 실험을 했는가', '',
             '이전 결과에서 증강 정책은 어두운 입력에서 무증강보다 높은 성공률을 보였지만, 고정/전환 조건은 시연별 밝기 계수 노출 구성까지 같게 맞춘 순서 비교가 아니었다. 이번에는 계수 목록 자체를 공유하고 순서를 바꿔, 평균적으로 얼마나 어두운 데이터를 보았는지의 차이를 줄인 상태에서 배치 방식의 영향을 살펴보고자 했다.',
             '연구 질문: 같은 밝기 계수 목록을 각 시연에 적용하되 무작위·점차 밝아짐·점차 어두워짐으로 배치하면, BC-RNN의 행동 예측과 이후 작업 성공률에 어떤 차이가 나타나는가?', '',
             '## 3. 실험 방법', '',
             '- 공개 Lift PH 시연 200개를 기존 train 180개·valid 20개로 유지했다. 원본 학습 관측–행동 쌍은 8,640개, 검증은 1,026개다.',
             '- 학습 시연마다 복제본 3개를 생성하여 조건별 학습 시연 540개·학습 프레임 25,920개를 구성했다. 검증 시연 20개는 원본 밝기로 유지했다. 조건별 전체 저장 전이는 26,946개다.',
             '- 정규분포의 절단 전 평균 0.9·표준편차 0.05에서 0.8~1.0 사이 계수만 재추출 방식으로 취했다. augmentation seed 2101을 고정하고 모든 학습 seed에서 같은 데이터 파일을 사용했다.',
             '- 실측 계수 평균은 약 0.899903, 표준편차는 약 0.044004였다. 절단 후 분산이 달라지므로 실제 표준편차를 0.05라고 보고하지 않는다.',
             '- 동일 원본 시연·동일 복제본 단위로 같은 계수 목록을 공유했다. 무작위는 순열, 밝아짐은 오름차순, 어두워짐은 내림차순이다. 프레임/행동/상태 자체의 순서는 유지했다.',
             '- 모델 구조 및 optimizer는 공통 BC-RNN 설정을 사용했다. 이미지 84×84, ResNet18Conv, LSTM hidden 128·1 layer, sequence length 10, batch 8, learning rate 1e-4이다.',
             '- 조건·seed마다 처음부터 학습했다. 50 epoch×100 업데이트=5,000 업데이트/모델, 9개 합계 45,000 업데이트다. 이 설정의 epoch는 전체 데이터 한 바퀴를 의미하지 않는다.',
             '- 학습 중 rollout은 끄고, 최종 epoch 50을 사전에 정한 비교 모델로 유지했다. 최고 결과를 보인 epoch로 바꾸지 않았다.', '',
             '## 4. 무엇을 확인하고 분석했는가', '',
             '다운로드한 ZIP의 무결성, 9개 완료 기록, 설정/로그 해시 및 실제 로그의 설정을 대조했다. 데이터 경로·실험 이름·학습 seed를 제외한 설정이 같음을 확인했다. 학습 450개 epoch·검증 450개 epoch 기록을 읽었으며 모든 손실·로그 지표는 유한했고 각 로그에 정상 완료 문구가 있었다. 최종 모델 해시는 서버 수집 도구가 확인한 기록과 일치했다. ZIP에는 모델 가중치와 HDF5가 없으므로 이 둘의 현재 내용은 로컬에서 다시 검사하지 않았다.',
             '초기 시험 학습에서 검증 실행을 끈 상태로 valid 키가 남아 실패한 설정 오류가 있었고, 이를 시험 설정에서만 수정했다. 그 실패는 첫 학습 업데이트 전에 발생했으며 실패 기록을 보존했다. 본 학습 로그 9개에는 해당 오류가 없다.', '',
             'MSE는 모델이 예측한 행동 벡터와 시연의 정답 행동 벡터 사이 제곱 오차의 평균이다. 작을수록 해당 검증 입력에서 정답 행동에 가깝다는 뜻이며 작업 성공률이나 분류 정확도가 아니다. Loss와 L2_Loss가 실제로 같고 다른 손실 가중치는 0이었다.',
             '검증은 모델의 행동으로 환경을 바꾸지 않고, 원본 밝기 valid 시연의 관측을 입력하는 오프라인 행동 예측이다. epoch당 10배치(batch 8)의 시퀀스로 계산하여, 20개 시연의 모든 프레임을 한 번씩 전수 평가한 MSE는 아니다. 시퀀스는 겹치거나 말단 padding을 포함할 수 있다. 각 epoch의 손실에는 학습 상태와 검증 표본 구성의 영향이 함께 들어갈 수 있다.', '',
             '## 5. 결과 — 최종 epoch 50', '',
             '| 학습 조건 | seed 1 검증 MSE | seed 2 | seed 3 | 평균 | seed 간 표본 표준편차 | 평균 학습 MSE |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for mode in MODES:
        values=[next(r['validation_final'] for r in runs if r['mode']==mode and r['seed']==s) for s in (1,2,3)];g=groups[mode]
        lines.append(f'| {NAMES[mode]} | '+ ' | '.join(f'{x:.6f}' for x in values)+f' | {g["validation_final_mean"]:.6f} | {g["validation_final_sample_sd"]:.6f} | {g["train_final_mean"]:.6f} |')
    lines += ['', '세 seed 각각에서 최종 검증 MSE가 무작위 < 밝아짐 < 어두워짐이었다. 평균 학습 MSE는 세 조건 모두 낮아졌지만, 원본 밝기 검증에서는 차이가 남았다. 평균±표준편차는 세 학습 seed의 기술통계이며 신뢰구간이나 유의성 검정 결과가 아니다.', '',
              '마지막 epoch만 우연히 달랐는지 살펴보기 위해 epoch 41~50의 검증 MSE 평균도 보조적으로 확인했다. 이는 사후 진단이며 주 비교인 epoch 50 모델을 교체하는 기준이 아니다.', '',
              '| 조건 | 마지막 10 epoch 검증 MSE의 seed 평균 |', '|---|---:|']
    for mode in MODES: lines.append(f'| {NAMES[mode]} | {groups[mode]["validation_last10_mean"]:.6f} |')
    lines += ['', '마지막 10 epoch를 평균해도 같은 순위가 관찰되었다. 학습 곡선은 모든 epoch에서 단조롭게 감소한 것은 아니며 밝아짐과 어두워짐 조건의 검증 손실에는 변동이 있었다.', '',
              '![학습 곡선·검증 결과·계수 변화량](brightness_order_training_analysis.png)', '',
              '그림 설명: 왼쪽 위는 학습 MSE, 오른쪽 위는 원본 밝기 검증 MSE다. 가는 선은 각 seed, 굵은 선은 세 seed 평균이다. 왼쪽 아래는 epoch 50의 개별 seed와 평균±표본 표준편차이며, 오른쪽 아래는 실제 스케줄의 평균 인접 계수 변화량이다. 작업 성공률 그래프가 아니다.', '',
              '## 6. 어떻게 해석해야 하는가', '',
              '관찰 결과: 현재 데이터·모델·학습량에서는 무작위 배치 모델이 원본 밝기 검증의 행동 정답을 가장 가깝게 예측했다. 계수의 전체 분포를 맞춰도 시간에 따른 배치 방식에 따라 학습 결과가 달라질 수 있다는 후속 평가 근거를 얻었다.',
              '어두워짐 조건은 학습 손실이 줄었는데 검증 손실이 높게 남았다. 따라서 학습 데이터의 행동을 잘 맞추는 것과 원본 검증 입력에서 잘 예측하는 것은 다를 수 있다. 이를 바로 과적합이 확정됐다고 부르지는 않는다. 검증 손실이 초반부터 높았고, 입력 분포 차이와 학습 과정의 영향을 현재 로그만으로 분리하지 못했다.',
              '가능한 가설로는 밝기와 작업 진행 단계가 함께 변하면서 모델이 그 관계에 의존했을 수 있다는 점이 있다. 밝아짐 조건도 여전히 계수≤1이므로 원본보다 밝게 만드는 실험은 아니다. 이러한 가설은 이번 로그로 증명한 원인이 아니며, 지금 원인 추적을 반복하기보다 계획한 rollout 평가로 연결한다.',
              '중요한 설계 한계: 무작위와 정렬 조건은 변화 방향 외에도 인접 변화량이 다르다. 실제 가중 평균 |계수 차이|는 다음과 같다.', '',
              '| 조건 | 평균 인접 절대 계수 변화량 |', '|---|---:|']
    for mode in MODES: lines.append(f'| {NAMES[mode]} | {groups[mode]["mean_abs_coefficient_step"]:.6f} |')
    lines += ['', '계수 목록이 같다는 것은 결과 이미지의 픽셀 분포까지 같다는 뜻이 아니다. 같은 원본 프레임에 곱해지는 계수가 달라지고 작업 단계별 노출도 바뀐다. 또한 BC-RNN은 길이 10의 창으로 학습하므로 시연 전체의 밝아짐/어두워짐을 한 번에 기억하며 학습한 것으로 설명하지 않는다. 밝아짐과 어두워짐은 평균 인접 변화량이 같아 방향 비교의 유용한 대비지만, 시작 밝기와 작업 단계별 노출까지 분리한 순수 방향 효과는 아니다.',
              '아직 말할 수 없는 결론: 무작위 방식이 로봇 작업에 가장 좋다 / 어두워짐 증강이 항상 나쁘다 / 조도 변화 전반에 강건하다 / 가우시안 평균·분산의 최적값을 찾았다 / 새 자동 스케줄 최적화 알고리즘을 개발했다. 이 내용은 현재 검증 범위를 넘는다.', '',
              '## 7. 다음 실험과 판단 기준', '',
              '최종 epoch 50의 9개 모델을 기본 밝기 1.0과 일정한 어두움 0.8에서 평가한다. 기존 공통 초기 상태 50개와 3회 반복, horizon 400 규칙을 유지한다. seed 하나당 900회, 전체 2,700회이며 새 모델의 경로와 해시를 등록하는 평가 연결 작업이 필요하다. 기존 이전 모델용 runner를 그대로 실행하지 않는다.',
              '주 지표는 작업 성공률이다. 기본 밝기와 어두운 밝기를 각각 보고, seed별 결과와 반복 실행 변동을 구분한다. 검증 MSE 순위와 성공률 순위가 일치하는지는 열린 질문으로 둔다. 방향 효과를 분리하려면 변화량을 맞춘 추가 대조군이 필요하지만, 우선 현재 사전 계획의 평가를 끝낸다. 가우시안 평균·분산 변화 실험은 아직 하지 않았고 이 평가 후 별도 요인으로 설계한다.',
              '평가 상태 50개는 기존 개발 archive다. 반복 3회를 독립 초기 상태 150개로 세지 않는다. 학습 seed 3개와 평가 반복 3회도 서로 다른 변동을 측정한다. 밝기 0.8은 학습 범위 안이며 실제 조명 변화나 범위 밖 일반화를 입증하지 않는다.', '',
              '## 8. 노션에 바로 붙일 활동 기록', '',
              '공개 Lift PH 시연의 학습·검증 분할을 유지하고, 동일한 밝기 계수 목록을 무작위·밝아짐·어두워짐으로 배치한 학습 데이터를 구성하였다. 조건별 학습 시연 540개와 원본 검증 시연 20개를 사용했으며, BC-RNN을 학습 seed 1·2·3으로 각각 5,000회 업데이트하여 총 9개 모델을 저장하였다. 모든 학습은 정상 완료되었다. 최종 epoch 50의 원본 밝기 검증 MSE는 무작위 0.04338, 밝아짐 0.06943, 어두워짐 0.22302로, 세 seed 모두 같은 순위를 보였다. 이는 행동 예측 오차의 비교이며 작업 성공률 결과는 아니다. 다음에는 새 모델들을 공통 초기 상태에서 기본 밝기·어두운 입력으로 평가하여 이 차이가 실제 작업 성능에도 이어지는지 확인한다.', '',
              '## 9. 면담에서 설명할 문장과 확인 질문', '',
              '“이번에는 얼마나 어둡게 만들었는지의 차이를 줄이려고 같은 밝기 계수 목록을 사용하고, 그 계수를 영상에 배치하는 순서를 바꿨습니다. 세 학습 seed에서 모델 9개를 만들었고, 원본 검증 데이터의 행동 예측 오차는 무작위 배치에서 가장 작았습니다. 다만 무작위와 정렬 조건은 변화량도 달라서 방향만의 효과라고 결론 내리지는 않았고, 다음으로 최종 모델들의 실제 Lift 성공률을 비교할 예정입니다.”', '',
              '- 무엇을 섞었나? 영상/행동 순서가 아니라 밝기 계수의 순서다.',
              '- 무엇을 같게 했나? 시연·분할·복제 수·계수 목록·모델·학습량이다.',
              '- seed를 왜 바꿨나? 같은 데이터를 학습해도 초기화/샘플링에 따른 변동이 있기 때문이다. 새 데이터 3세트를 만든 것은 아니다.',
              '- MSE가 낮으면 성공률도 높은가? 보장하지 않는다. 지금은 정답 시연의 관측에서 행동을 예측했고, rollout에서는 모델 행동이 다음 관측을 바꾼다.',
              '- 이번 결과의 가치는? 밝기 분포를 맞춘 배치 비교를 재현 가능하게 수행했고, 후속 성공률 평가가 필요한 일관된 행동 예측 차이를 관찰했다.', '',
              '## 10. 실행 시간과 증빙', '',
              '| 학습 seed | 시작(한국 시간) | 종료(한국 시간) | 소요 |', '|---|---|---|---|']
    for row in times: lines.append(f'| {row["seed"]} | {row["start_kst"]} | {row["finish_kst"]} | {row["seconds"]/60:.2f}분 |')
    lines += ['', f'세 학습 구간의 합계는 {sum(x["seconds"] for x in times)/60:.2f}분이다. seed 1과 seed 2 사이의 작업 공백은 합계에 포함하지 않았다.', '',
              f'원본 ZIP: `{args.archive.resolve()}`', f'ZIP SHA-256: `{summary["source_zip_sha256"]}`',
              '같은 폴더의 verified_training_analysis.json은 재계산 결과, epoch_metrics.csv는 450개 모델-epoch의 학습/검증 수치, final_metrics.csv는 모델별 최종 수치다.']
    (out/'밝기계수_순서비교_학습결과와연구일지_2026-11-10.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(dict(groups=groups,output=str(out.resolve()),epochs=len(epoch_rows),total_seconds=summary['total_training_interval_seconds']),ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
