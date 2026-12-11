# 코드 안내

`research/`는 연구에 사용한 소스의 공개용 보존본이다. 연구 로직은 유지하고 개인·서버 식별 경로를 익명화했다. 모듈 간 import를 유지하려고 기존 이웃 파일 관계를 유지했다. `scripts/`는 이번 GitHub 정리에서 추가한 가벼운 결과 확인 도구다. 코드 원본과 공개본 hash는 [source_manifest.json](../source_manifest.json)에 있다.

| 단계 | 시작 코드 | 역할 |
|---|---|---|
| 사전 검사 | [check_runtime.py](../research/check_runtime.py), [check_lift_render.py](../research/check_lift_render.py) | 환경·렌더링 검사 |
| 예비 실험 | [prepare_baseline_pilot.py](../research/prepare_baseline_pilot.py), [build_brightness_datasets.py](../research/build_brightness_datasets.py) | 기준 정책·초기 증강 조건 준비 |
| RQ1 데이터 | [build_brightness_order_datasets.py](../research/build_brightness_order_datasets.py) | 동일 계수 목록으로 세 배치 생성, 픽셀·라벨·split 검증 |
| RQ1 학습 | [run_brightness_order_training.py](../research/run_brightness_order_training.py) | smoke·3 seed 본학습, 파일 hash·완료 기록 검사 |
| RQ1 평가 | [evaluate_brightness_order.py](../research/evaluate_brightness_order.py) | 공통 개발 초기 상태에서 원본/어두운 입력 평가 |
| 방향 혼합 | [데이터 생성](../research/build_mixed_direction_dataset.py), [학습](../research/run_mixed_direction_training.py), [평가](../research/evaluate_mixed_direction.py) | 보조 조건 생성·학습·평가 |
| 실패 진단 | [diagnose_order_failures.py](../research/diagnose_order_failures.py) | 선택 사례의 행동과 실패 양상 기록 |
| RQ2 데이터·smoke | [brightness_variance_pilot.py](../research/brightness_variance_pilot.py) | 분위수 대응으로 두 분포 생성·검증 |
| RQ2 학습·평가 | [run_brightness_variance_training.py](../research/run_brightness_variance_training.py), [evaluate_brightness_variance.py](../research/evaluate_brightness_variance.py) | 새 6모델 학습, 기존 0.05 모델 재사용 |
| 무증강 기준선 | [matched_noaug.py](../research/research_completion_20261120/matched_noaug.py) | 복제본·학습량을 맞춘 기준선 3모델 |
| 공통 검증 | [evaluate_common_validation.py](../research/common_validation_20261120/evaluate_common_validation.py) | 전체 PH valid·padding 제외 MSE |
| 광원 평가 | [evaluate_final_lighting.py](../research/final_lighting_evaluation_20261120/evaluate_final_lighting.py) | 새 초기 상태와 XML light 변경 평가 |
| MH 준비 | [prepare_and_probe_mh.py](../research/mh_external_20261125/prepare_and_probe_mh.py) | 데이터·상태·관측·모델 호환성 검사 |
| MH 본평가 | [evaluate_mh_main.py](../research/mh_external_20261125/evaluate_mh_main.py) | MH MSE·폐루프 성공률·캐시 검사 |
| 분석 | [analyze_*.py 목록](../research/), [synthesize_rq1_rq2.py](../research/synthesize_rq1_rq2.py) | 원래 실행 기록 재검증·집계 |
| CPU 검사 | [check_*.py 목록](../research/) 및 하위 폴더 CPU 검사 | 합성 데이터·오류 검출·집계 동작 확인 |

표의 링크에서 실제 소스 파일을 열 수 있다. 실제 학습은 외부 robomimic의 `robomimic/scripts/train.py`를 호출한다. 이 연구가 BC-RNN 자체를 새로 구현한 것은 아니다.

## 이번에 추가한 도구

- `scripts/build_results.py`: 검증 JSON → seed별·조건별 CSV와 Markdown 결과표. Python 표준 라이브러리 사용.
- `scripts/verify_repository.py`: 공개용 파일 hash, Markdown 내부 파일 링크, Python 문법, 평가 6,300회 누락·중복·집계와 검증 JSON 일치 검사.
- `scripts/plot_results.py`: 요약 CSV에서 성공률 그래프 생성. 오차 막대는 학습 seed의 표본 표준편차.

## 수정 전 코드와 역사적 문서

`archive/legacy/legacy_variance_main_before_config_fix.py`는 수정 전 기록이며 실행 시작점으로 사용하지 않는다. 각 날짜 패키지의 README는 그 시점의 실행 안내다. 거기에 적힌 “아직 본평가 전” 같은 문장은 당시 상태를 뜻한다. 최종 완료 여부는 현재 README·결과 문서를 기준으로 읽는다.

당시 패키지의 `verify_package.py`/`package_manifest.json`은 원본 배포 ZIP의 무결성 검사다. 여기서 제외한 원본 HDF5·upstream snapshot까지 요구할 수 있으므로 이 저장소 전체 검사는 `scripts/verify_repository.py`를 사용한다.
