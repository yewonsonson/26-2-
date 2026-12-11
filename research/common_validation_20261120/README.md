# 공통 원본 검증 MSE 평가

목적: 무증강 3개와 기존 18개 모델을 같은 검증 자료 및 같은 오차 집계 방식으로 비교한다. 회사 서버의 실행은 사용자가 직접 한다. 학습·시뮬레이터·최종 성공률 평가는 이 코드에 없다.

## 고정 프로토콜

- 21개 고유 checkpoint의 경로와 checksum을 로컬에서 검증한 학습 기록으로 고정했다. 모든 모델은 epoch 50이고 seed 1~3을 포함한다.
- 기존 원본 valid 시연 20개, 실제 관측–행동 쌍 1,026개를 모두 평가한다. 입력은 원본 밝기이며 RGB 계수를 새로 곱하지 않는다.
- 시연마다 시작부터 10프레임씩 겹치지 않게 나눈다. 구간 간격도 10이다. 시연 경계를 넘지 않는다.
- 각 구간에서 RNN 상태를 0으로 초기화한다. 이는 현재 정책의 rnn.horizon=10 설정에 대응한다.
- 마지막 짧은 구간은 최종 관측과 행동을 반복해 10칸으로 채우지만, 채운 위치는 MSE에서 제외한다. 실제 프레임은 각각 정확히 한 번 센다.
- RGB 처리와 10프레임 RNN 일괄 출력이 공식 RolloutPolicy의 순차 호출과 맞는지 모델별로 검사한다. 허용 최대 행동 차이는 1e-4다. 서로 다른 GPU 연산 크기에 따른 수치 차이를 허용하는 기술적 검사이며 성능 평가 기준은 아니다.
- 2026-11-20 정밀도 보완: cuDNN TF32를 끄면 첫 모델의 두 구간에서 최대 차이가 0.00049576에서 0.00000143으로 감소했다. 입력 전처리 차이는 모두 0이었다. 공통 평가의 smoke와 main 모두 matmul highest, matmul/cudnn TF32=False, cudnn benchmark=False로 고정한다. 허용 오차 1e-4는 유지한다.
- 기존 smoke 실패 계획은 repair_precision_plan.py로 원본 폴더를 보존하고 새 출력 폴더로 옮긴다. 기존 모델·검증 구간·집계 규칙을 바꾸지 않으며, main이 이미 시작됐으면 자동 보완을 거부한다. 한 모델의 진단 통과를 21개 전체의 통과로 간주하지 않는다.
- eval 모드와 torch.inference_mode를 사용한다. optimizer 업데이트, 모델 변경, 최적 checkpoint 선택을 하지 않는다.
- 전체 MSE = 실제 1,026프레임 × 7개 행동 성분의 제곱오차 합 / 7,182. batch별 MSE를 단순 평균하지 않는다.
- 시연별 MSE·성분별 오차와 원본 예측/정답 배열도 보존한다.
- 기존 학습 로그의 무작위 검증 10배치 MSE와는 다른 공통 평가다. 두 값을 혼용하지 않는다.
- valid 20개는 이미 개발에 활용한 자료다. 이 평가를 독립 최종 테스트나 외부 조명 일반화 평가라고 부르지 않는다.

## 회사 서버에서 실행

```bash
cd /path/to/research-project
source activate_project.sh
python -m zipfile -e outputs/common_validation_upload_20261120.zip .
bash common_validation_20261120/run_common_validation.sh prepare
bash common_validation_20261120/run_common_validation.sh check
bash common_validation_20261120/run_common_validation.sh smoke
```

prepare/check는 파일·자료·계획만 검사한다. smoke는 21개 실제 모델에서 각 2개 구간으로 CUDA 출력 및 RNN/전처리 일치를 검사한다. 성공 표시는 COMMON_VALIDATION_SMOKE_PASSED다. 이 표시에 도달하지 않으면 main을 진행하지 않는다.

```bash
bash common_validation_20261120/run_common_validation.sh main
bash common_validation_20261120/run_common_validation.sh status
```

완료 표시는 COMMON_VALIDATION_ALL_COMPLETED: 21/21 models 이며 ZIP은 outputs/common_validation_latest.zip 이다. tmux 안에서 실행한다. 완료된 모델은 무결성 확인 후 건너뛰지만 실패·중단 기록은 자동 덮어쓰기하지 않는다.

이 결과를 분석한 뒤 새 초기 상태와 외부 조명을 사용하는 최종 성공률 평가를 별도로 고정·구현한다. 이번 실행으로 작업 성공률을 얻는 것은 아니다.

## 이미 기존 smoke에서 차이 오류가 발생한 경우

정밀도 수정 ZIP을 프로젝트 폴더에 추출한 뒤 실행한다. 학습과 prepare를 다시 하지 않는다.

```bash
python common_validation_20261120/verify_package.py
python common_validation_20261120/repair_precision_plan.py --project /path/to/research-project
bash common_validation_20261120/run_common_validation.sh check
bash common_validation_20261120/run_common_validation.sh smoke
```

COMMON_VALIDATION_SMOKE_PASSED가 나온 뒤 기존 main 명령을 실행한다. 새 계획의 runtime 기록에 정밀도 설정을 포함하고 smoke와 main 사이의 설정 변경도 거부한다.
