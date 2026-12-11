# 실행 및 재현 안내

## 1. 결과표와 평가 기록 확인: CPU, 원본 데이터 불필요

저장소 루트에서 Python 3.12로 실행한다.

```bash
python scripts/verify_repository.py
python scripts/build_results.py
python -m pip install -r requirements-analysis.txt
python scripts/plot_results.py
```

처음 두 명령은 표준 라이브러리만 사용한다. 검증은 기록된 6,300회 성공 여부로 성공률을 다시 계산하고 검증 JSON·결과표와 대조한다. 새로 모델을 학습하거나 성공률을 측정하지 않는다. 포함되지 않은 예측 NPZ로부터 MSE를 다시 계산하는 것은 이 검사의 범위가 아니다.

## 2. 증강 생성·집계 로직 검사: CPU, 합성 HDF5

```bash
python research/check_brightness_order_builder.py
python research/common_validation_20261120/check_common_validation_cpu.py
```

numpy와 h5py가 필요하다. 실제 전문가 시연이나 GPU가 없어도 계수 목록 일치, 단조 방향, RGB 곱셈, 행동·상태·valid 보존, 덮어쓰기 방지, RNN 구간의 padding 제외와 집계 등을 검사한다. 합성 검사 통과는 실제 정책 성능을 증명하지 않는다.

Windows PowerShell에서 한글 경로의 subprocess 출력을 읽을 때는 먼저 `$env:PYTHONUTF8='1'`로 UTF-8 모드를 켠다. Linux용 원본 코드를 수정하지 않고 같은 CPU 검사를 실행할 수 있다.

## 3. 실제 연구 환경 기록

| 항목 | 2026-10-30 기록 |
|---|---|
| OS / architecture | Linux / aarch64 |
| GPU | NVIDIA GB10 |
| Python | 3.12.3 |
| PyTorch / CUDA build | 2.9.1+cu130 / 13.0 |
| torchvision | 0.24.1 |
| numpy / h5py | 1.26.4 / 3.16.0 |
| MuJoCo / robosuite / robomimic | 3.3.7 / 1.5.1 / 0.5.0 |

근거: [환경 기록](../environment/env_vision_2026-10-30.json). 이는 당시 점검 기록이며 모든 후속 실행의 패키지를 새로 잠근 lockfile이 아니다. 각 모델·평가의 상세 기록도 함께 확인한다. GB10용 CUDA wheel을 일반 Windows PC에 그대로 설치하는 안내로 사용하지 않는다.

## 4. 새 경로에서 RQ1 데이터 준비

공식 데이터는 [robomimic 데이터 파이프라인](https://robomimic.github.io/docs/datasets/overview.html)에 따라 다운로드·후처리한다. 이 연구의 입력은 `mask/train`, `mask/valid`, `data/demo_*/obs/agentview_image`를 가진 RGB HDF5다. raw 저차원 HDF5를 파일명만 바꿔 넣으면 안 된다.

원본 train 180/valid 20 split과 RGB 변환을 확보한 뒤:

```bash
python research/build_brightness_order_datasets.py \
  --source data/lift_ph_rgb_v15.hdf5 \
  --baseline-config configs/rq1_template.json \
  --output-dir data/rq1_new_run
```

출력 디렉터리는 새 경로여야 한다. 생성기는 시연·복제본별 같은 계수 multiset, 행동·상태·원본 검증 보존을 검사하고 데이터·설정 hash를 저장한다. 템플릿의 알고리즘 설정은 원래 기준 정책에서 가져오고 데이터·출력 경로만 정리했다.

## 5. RQ1 실제 학습

Linux 프로젝트 루트에 `.venv`와 `repos/robomimic/robomimic/scripts/train.py`가 있어야 한다. 공식 구현 설치와 headless 렌더링은 해당 버전에 맞춰 준비한다. 모듈을 임의로 최신 버전으로 바꿔 같은 환경이라고 간주하지 않는다.

```bash
python research/run_brightness_order_training.py --experiment-dir data/rq1_new_run --phase smoke --check-only
python research/run_brightness_order_training.py --experiment-dir data/rq1_new_run --phase smoke
python research/run_brightness_order_training.py --experiment-dir data/rq1_new_run --phase main --seed 1
python research/run_brightness_order_training.py --experiment-dir data/rq1_new_run --phase main --seed 2
python research/run_brightness_order_training.py --experiment-dir data/rq1_new_run --phase main --seed 3
```

각 단계 완료와 hash 검사가 통과한 뒤 다음 단계로 간다. 같은 출력 경로를 덮어쓰지 않는다. main은 각 seed에서 세 조건을 학습한다. 이번 저장소 정리 중 이 GPU 학습을 새로 실행하지 않았다.

## 6. RQ2·최종 평가의 정확한 재현에 필요한 외부 자산

원래 실행 코드는 당시 프로젝트 경로·manifest·모델 hash를 강하게 확인한다. `--project`만 바꾸거나 JSON 경로 문자열만 치환해 기존 hash 검사를 통과할 수는 없다. 이 저장소를 자동 실행 가능한 전체 서버 백업으로 보지 않는다.

| 단계 | 추가로 필요한 자산 |
|---|---|
| RQ2 | 원래 RQ1 manifest·계수 포함 HDF5·평가 reference·σ=0.05 epoch50 3모델 |
| 무증강 | RQ1 manifest·원본 RGB HDF5·해당 학습 설정 |
| 공통 PH MSE | 21개 epoch50 checkpoint·PH valid·모델 registry의 원래 hash |
| 최종 광원 | 21개 checkpoint·고정 상태 HDF5·evaluation plan |
| MH | 공식 고정 revision raw MH 파일·PH 비교 자산·21개 checkpoint·렌더 캐시 |
| 원래 분석 전체 | 원본 결과 ZIP과 예측 NPZ·원래 계획·해당 상태 자산 |

정확한 원래 결과 확인에는 원본 서버 자산을 원래 경로로 복원하거나, 새 경로와 새 hash를 갖는 별도 실행 계획을 생성해야 한다. 기존 기록을 새 실행에 맞게 덮어쓰지 않는다. 코드별 phase는 `python <script> --help`와 날짜별 패키지 README에서 확인한다. 역사적 Bash wrapper는 당시 서버 루트를 기본값으로 갖는다.

공개 MH 출처는 `research/mh_external_20261125/dataset_spec.json`에 revision·SHA256·평가 시연 목록을 보존했다. 원본 데이터는 저장소에 재배포하지 않았다.
