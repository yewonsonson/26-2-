"""Rebuild summary CSV/Markdown from included audited results, without training."""
import argparse
import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'results/evidence'
NAMES = {'noaug': '무증강', 'shuffled': '무작위 σ=0.05', 'brightening': '점차 밝아짐',
         'darkening': '점차 어두워짐', 'mixed': '방향 혼합',
         'sigma002': '무작위 σ=0.02', 'sigma010': '무작위 σ=0.10'}


def read(relative):
    return json.loads((EVIDENCE / relative).read_text(encoding='utf-8'))


def csv_text(rows):
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def expected_outputs():
    light = read('final_lighting_eval_20261120_211716_113812/verified_final_lighting_analysis.json')
    mh = read('mh_external_main_20261125/verified_mh_analysis.json')
    light_rows, mh_rows, seeds = [], [], []
    for g in light['groups']:
        for setting in ('native', 'external_lighting'):
            light_rows.append(dict(condition=g['condition'], input=setting, mean_success_rate=g[setting]['mean'],
                                   seed_sample_sd=g[setting]['seed_sd'], common_ph_mse=g['common_mse'],
                                   training_seeds=3, unique_initial_states=50, trials_per_seed=50))
    for condition, g in mh['conditions'].items():
        for factor in ('native', 'dark_input'):
            v = g[factor]
            mh_rows.append(dict(condition=condition, input=factor, mean_success_rate=v['success_rate']['mean'],
                                success_seed_sample_sd=v['success_rate']['seed_sample_sd'], mean_mse=v['mse']['mean'],
                                mse_seed_sample_sd=v['mse']['seed_sample_sd'], training_seeds=3,
                                unique_initial_states=100, frames_per_model=7228))
            seeds.extend(dict(condition=condition, input=factor, **row) for row in v['per_seed'])
    lines = ['# 자동 생성 결과표', '', '성공률은 학습 seed 3개 평균 ± 표본 표준편차(%). 오차 막대는 신뢰구간이 아니다.', '',
             '## 새 초기 상태 광원 평가', '',
             '| 조건 | 기본 조명 | 광원 변경 | 공통 PH MSE |', '|---|---:|---:|---:|']
    for g in light['groups']:
        a, b = g['native'], g['external_lighting']
        lines.append(f"| {NAMES[g['condition']]} | {100*a['mean']:.1f} ± {100*a['seed_sd']:.1f} | "
                     f"{100*b['mean']:.1f} ± {100*b['seed_sd']:.1f} | {g['common_mse']:.5f} |")
    lines += ['', '21모델×50상태×2조명=2,100회. 동일 상태를 모델 간 공유한다.', '', '## 공개 MH 평가', '',
              '| 조건 | 원본 성공률 | RGB×0.8 성공률 | 원본 MSE | RGB×0.8 MSE |', '|---|---:|---:|---:|---:|']
    for c, g in mh['conditions'].items():
        a, b = g['native'], g['dark_input']
        lines.append(f"| {NAMES[c]} | {100*a['success_rate']['mean']:.1f} ± {100*a['success_rate']['seed_sample_sd']:.1f} | "
                     f"{100*b['success_rate']['mean']:.1f} ± {100*b['success_rate']['seed_sample_sd']:.1f} | "
                     f"{a['mse']['mean']:.5f} | {b['mse']['mean']:.5f} |")
    lines += ['', '21모델×100상태×2입력=4,200회. MSE는 전문가 관측 7,228프레임×7성분으로 계산했다.',
              '', '원래 검증 JSON에서 생성한 표다. 상세 해석과 평가 정의는 [결과와 해석](../../docs/results.md)을 참고한다.', '']
    return {
        'final_lighting_summary.csv': csv_text(light_rows),
        'final_lighting_per_seed.csv': csv_text(light['models']),
        'mh_summary.csv': csv_text(mh_rows),
        'mh_per_seed.csv': csv_text(seeds),
        'RESULTS.md': '\n'.join(lines),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Fail on stale tables without writing.')
    args = parser.parse_args()
    for filename, value in expected_outputs().items():
        path = ROOT / 'results/tables' / filename
        if args.check:
            assert path.exists(), f'Missing generated table: {filename}'
            assert path.read_bytes() == value.encode('utf-8'), f'Stale table: {filename}'
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value.encode('utf-8'))
    print('RESULT_TABLES_CURRENT' if args.check else 'RESULT_TABLES_REBUILT: no training or policy evaluation performed')


if __name__ == '__main__':
    main()
