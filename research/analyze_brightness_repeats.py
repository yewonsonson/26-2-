"""Read completed repeated evaluation CSV/JSON and write a factual local note."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    src=args.source
    summary=json.loads((src/'summary.json').read_text(encoding='utf-8'))
    manifest=json.loads((src/'run_manifest.json').read_text(encoding='utf-8'))
    with (src/'episode_results.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    labels=list(summary['models'])
    cases=[c['case_id'] for c in manifest['cases']]
    repeats=int(summary['repeats']);factors=summary['factors']
    keys=[(int(r['repeat']),r['model'],r['case_id'],float(r['factor'])) for r in rows]
    expected={(i,m,c,f) for i in range(1,repeats+1) for m in labels for c in cases for f in factors}
    assert len(keys)==len(set(keys)) and set(keys)==expected
    assert keys==[(x['repeat'],x['model'],x['case_id'],x['factor']) for x in manifest['plan']]
    assert manifest['status']==summary['status']=='completed'
    assert len(rows)==summary['completed_rollouts']==manifest['planned_rollouts']==manifest['completed_rollouts']
    assert all(float(r['state_restore_max_abs_error'])==0 for r in rows)
    assert all(int(r['input_transform_checks'])==int(r['steps']) for r in rows)
    assert all(int(r['initial_rgb_max_channel_difference'])<=manifest['initial_rgb_tolerance']['max_channel_difference'] for r in rows)
    assert all(float(r['initial_rgb_changed_fraction'])<=manifest['initial_rgb_tolerance']['max_changed_pixel_fraction'] for r in rows)
    indexed={k:r for k,r in zip(keys,rows)}
    result=[];changing=[]
    for model in labels:
        for factor in factors:
            subset=[r for r in rows if r['model']==model and float(r['factor'])==factor]
            counts=[sum(int(indexed[(i,model,c,factor)]['success']) for c in cases) for i in range(1,repeats+1)]
            reported=summary['models'][model]['by_factor'][str(factor)]
            assert counts==reported['successes_by_repeat']
            mean=sum(counts)/(len(cases)*repeats)
            assert abs(mean-reported['mean_success_rate'])<1e-12
            patterns={c:[int(indexed[(i,model,c,factor)]['success']) for i in range(1,repeats+1)] for c in cases}
            flips={c:pat for c,pat in patterns.items() if len(set(pat))>1}
            assert sorted(flips)==sorted(reported['cases_with_changing_success'])
            ratio=sum(float(r['mean_policy_input_pixel']) for r in subset)/sum(float(r['mean_raw_pixel']) for r in subset)
            result.append({'model':model,'factor':factor,'successes_by_repeat':counts,
                           'mean_success_rate':mean,'total_successes':sum(counts),'total_rollouts':len(subset),
                           'unique_cases':len(cases),'variable_cases':flips,'mean_pixel_ratio':ratio})
            changing += [{'model':model,'factor':factor,'case_id':c,'pattern':pat} for c,pat in flips.items()]
    paired={}
    for model in labels:
        paired[model]=[]
        for i in range(1,repeats+1):
            pairs=Counter((int(indexed[(i,model,c,1.0)]['success']),int(indexed[(i,model,c,.8)]['success'])) for c in cases)
            entry=dict(repeat=i,clean_successes=pairs[(1,0)]+pairs[(1,1)],dark_successes=pairs[(0,1)]+pairs[(1,1)],
                       dark_minus_clean_percentage_points=100*(pairs[(0,1)]-pairs[(1,0)])/len(cases),
                       lost_successes=pairs[(1,0)],gained_successes=pairs[(0,1)])
            assert entry==summary['models'][model]['paired_clean_dark_by_repeat'][i-1]
            paired[model].append(entry)
    subsets={}
    if len(cases)>10:
        for name,selected in [('first10',cases[:10]),('additional',cases[10:])]:
            subsets[name]=[]
            for model in labels:
                for factor in factors:
                    counts=[sum(int(indexed[(i,model,c,factor)]['success']) for c in selected) for i in range(1,repeats+1)]
                    subsets[name].append(dict(model=model,factor=factor,cases=len(selected),counts=counts,mean=sum(counts)/(len(selected)*repeats)))
    failures=[r for r in rows if int(r['success'])==0]
    assert all(r['termination']==('success' if int(r['success']) else 'horizon') for r in rows)
    duration=(datetime.fromisoformat(manifest['finished_utc'])-datetime.fromisoformat(manifest['started_utc'])).total_seconds()
    audit={'source':str(src.resolve()),'rows':len(rows),'duplicate_rows':0,'missing_rows':0,
           'max_state_restore_error':0.,
           'initial_rgb_variation_rows':sum(r['initial_rgb_exact']!='True' for r in rows),
           'historical_initial_hash_mismatches':sum(r['historical_raw_initial_hash_match']!='True' for r in rows),
           'failure_terminations':dict(Counter(r['termination'] for r in failures)),
           'all_failures_at_horizon':all(int(r['steps'])==manifest['horizon'] for r in failures),
           'started_utc':manifest['started_utc'],'finished_utc':manifest['finished_utc'],
           'source_csv_sha256':hashlib.sha256((src/'episode_results.csv').read_bytes()).hexdigest(),
           'duration_seconds':duration,'groups':result,'changing_cases':changing,'paired':paired,'subsets':subsets,
           'initial_rgb_variations':[{k:r[k] for k in ['repeat','model','case_id','factor','success','initial_rgb_changed_pixels','initial_rgb_changed_fraction','initial_rgb_max_channel_difference']} for r in rows if r['initial_rgb_exact']!='True']}
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    (out/'verified_analysis.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    # Korean narrative, with all numbers independently recomputed above.
    lines=['# 밝기별 고정 횟수 반복 평가 분석','',
           f'분석 기준일: {datetime.now():%Y-%m-%d}. 로컬 결과 파일을 읽었으며 서버 평가나 학습을 추가 실행하지 않았다.','',
           f'원본 결과: `{src}`','',
           '## 실행 및 검증','',
           f'- 모델 {len(labels)}개 × 초기 상태 {len(cases)}개 × 밝기 {len(factors)}개 × 반복 {repeats}회 = {len(rows)}회 완료.',
           '- CSV 중복·누락이 없고 성공 수·사례별 변동이 summary.json과 일치한다.',
           '- 모든 기록의 물리 상태 복원 오차는 0, 입력 변환 검사 횟수는 실제 step 수와 일치한다.',
           f'- 초기 RGB 변동 기록 {audit["initial_rgb_variation_rows"]}행. 이는 초기 관측에 대한 결과이며 실행 전체 관측이 같았다는 뜻이 아니다.',
           f'- 실패 {len(failures)}회는 모두 horizon 종료 여부: {audit["all_failures_at_horizon"]}.','',
           '## 성공률','',
           '| 정책 | 기본 밝기 반복별 성공 | 어두운 밝기 반복별 성공 | 평균 기본 성공률 | 평균 어두운 성공률 | 변화 |',
           '|---|---|---|---:|---:|---:|']
    for model in labels:
        a=next(r for r in result if r['model']==model and r['factor']==1.)
        b=next(r for r in result if r['model']==model and r['factor']==.8)
        lines.append(f'| {model} | {a["successes_by_repeat"]} / {len(cases)} | {b["successes_by_repeat"]} / {len(cases)} | {a["mean_success_rate"]:.1%} | {b["mean_success_rate"]:.1%} | {100*(b["mean_success_rate"]-a["mean_success_rate"]):+.1f}%p |')
    lines += ['', '## 반복 변동','']
    for item in changing:
        lines.append(f'- {item["model"]}, 밝기 {item["factor"]}, {item["case_id"]}: {item["pattern"]} (1=성공, 0=실패).')
    lines += ['',
      '집계 성공률이 같더라도 성공한 개별 사례는 다를 수 있다. 반복 결과는 모두 보존하며 원인을 이 집계만으로 단정하지 않는다.', '',
      '## 해석','',
      '정책 간 어두운 조건 성공률과 기본 밝기 성능을 함께 본다. 한 학습 seed의 개발 평가이므로 방법의 일반적 우열이나 통계적 유의성을 주장하지 않는다.',
      '기본 밝기와 어두운 밝기는 이번 실행 내에서 비교한다. 과거 다른 평가 방식의 기본 성공률을 이번 평가의 대조군으로 사용하지 않는다. 이미 학습한 모델을 사용한 평가이며 새 학습을 한 것이 아니다.',
      '0.8은 기존 증강 범위에 포함된다. 이번 결과는 밝기 범위 밖 일반화, 밝아짐·어두워짐 순서 비교, 가우시안 평균·분산의 효과를 검증한 결과가 아니다.',
      f'같은 {len(cases)}개 초기 상태를 {repeats}회 반복한 결과이며 독립 초기 상태 {len(cases)*repeats}개 또는 학습 seed {repeats}개로 세지 않는다.', '',
      '## 다음 단계','',
      ('동일한 규칙으로 50개 초기 상태에 대해 밝기 1.0·0.8, 각 3회로 확대한다.' if len(cases)<50 else '기존 정책의 밝기 평가를 여기서 정리하고 밝기 계수 적용 순서가 다른 새 학습 데이터 구성을 준비한다. 원인 추적을 다시 시작하거나 결과가 같아질 때까지 반복하지 않는다.'),
      '다음 실험은 한 공통 분포에서 뽑은 동일한 밝기 계수 목록을 무작위·밝아짐·어두워짐 순서로 배치한다. 이미지와 행동 자체의 순서는 유지한다. 평균·분산 변경은 별도 요인으로 분리한다. 방향·평균·분산 실험은 아직 실행하지 않았다.',
      '같은 계수 목록이라도 작업 단계별 밝기 노출과 인접 변화 크기가 달라진다. 실제 픽셀 분포까지 같아지는 것도 아니다. 순수한 방향만의 인과 효과로 단정하지 않는다. 학습 전 데이터 분할, 길이, 행동·상태 보존, 증강량, 계수 목록의 일치를 검사한다.', '',
      '## 노션용 문단','',
      f'기존 BC-RNN 정책 세 개를 공통 초기 상태 {len(cases)}개에서 기본 밝기와 0.8배 밝기로 각 {repeats}회 평가하였다. 총 {len(rows)}회가 정상 완료되었고, 물리 상태 복원과 입력 변환 검사를 통과하였다. '+ ' / '.join(f'{r["model"]}, 밝기 {r["factor"]}: {r["mean_success_rate"]:.1%}' for r in result)+'. 일부 사례에서 반복 간 성공 여부가 달랐지만 이를 제외하지 않고 결과에 포함하였다. 한 학습 seed와 개발 초기 상태의 결과로 해석하며, 다음에는 밝기 계수 분포를 공통으로 두고 적용 순서를 비교하는 학습 실험을 준비한다.'
    ]
    if subsets:
        lines+=['','## 이번 실행 내 앞 10개와 추가 사례 비교','','추가 사례도 기존 개발 archive에 속하므로 독립 최종 시험 자료는 아니다.','','| 정책 | 구간 | 사례 수 | 계수 | 반복별 성공 수 | 평균 성공률 |','|---|---|---:|---:|---|---:|']
        for name,items in subsets.items():
            for item in items:
                lines.append(f'| {item["model"]} | {name} | {item["cases"]} | {item["factor"]} | {item["counts"]} | {item["mean"]:.1%} |')
    lines+=['','## 초기 RGB 차이와 실행 시간','',f'실행 소요 {duration/60:.1f}분. 초기 RGB 차이 {len(audit["initial_rgb_variations"])}행은 모두 사전 허용 범위(채널 차이 1 이하·변동 픽셀 0.1% 이하) 안이다. 전체 궤적의 동일성이나 변동 원인을 입증한 것은 아니다.']
    for item in audit['initial_rgb_variations']:
        lines.append(f'- 반복 {item["repeat"]}, {item["model"]}, {item["case_id"]}, 계수 {item["factor"]}: 변동 {item["initial_rgb_changed_pixels"]}픽셀, 비율 {float(item["initial_rgb_changed_fraction"]):.4%}, 최대 채널 차이 {item["initial_rgb_max_channel_difference"]}.')
    (out/'밝기반복평가_결과분석.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps({'rows_verified':len(rows),'groups':result,'output':str(out.resolve())},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
