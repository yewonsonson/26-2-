# 공개 MH 데이터 기반 외부 평가: 준비 및 호환성 검사

이 패키지는 기존 모델을 다시 학습하지 않는다. 공식 MH 시연을 평가에만 사용하기 위한 준비와 실제 GPU/렌더링 호환성 검사만 제공한다. 전체 MSE 및 작업 성공률은 아직 실행하지 않는다.

## 고정한 평가 계획

- 공개 출처: robomimic/robomimic_datasets, revision 74fa018461f479cd9fd15b924a16103012096203, v1.5/lift/mh/demo_v15.hdf5.
- 원본 파일 42,784,716 bytes를 패키지에 포함했다. SHA256은 dataset_spec.json에 고정한다. 서버에서 새로 데이터를 수집하거나 인터넷에서 다른 파일을 다운로드하지 않는다.
- 공식 better 부분집합 100개 전체, 7228시점을 본 평가 대상으로 고정한다. PH로 학습한 기존 21개 모델만 평가한다.
- 본 평가와 겹치지 않는 okay_operator_1/2의 첫 시연 demo_250, demo_100을 호환성 검사에 사용한다. 이 결과로 본 평가 사례나 모델을 선별하지 않는다.
- 주 평가: 원래 MH 장면과 관측. 추가 진단: 이미지 RGB에 0.8을 곱한다. 0.8 조건은 연구자가 정한 조건이며 외부 공개 조명 변화 테스트셋이 아니다.
- 후속 본 평가 계획: MSE 21모델×2밝기=42조합, 작업 성공률 21모델×100초기상태×2밝기=4200회. 원본 조건을 먼저 별도로 보고한다.
- 성공률의 최대 step은 이전 프로젝트와 동일한 400이다. 공식 MH registry 권장 horizon 500을 그대로 재현한 평가라고 부르지 않는다.
- 전체 MSE는 전문가 관측에서 예측한 행동과 외부 전문가 행동의 차이다. 성공률은 외부 시연의 초기 상태에서 정책이 스스로 행동한 결과다. 전문가 행동을 재생한 성공률과 구분한다.

## 서버 Linux 실행

```bash
cd /path/to/research-project
source activate_project.sh
python -m zipfile -e outputs/mh_external_probe_upload_20261125.zip .
bash mh_external_20261125/run_mh_external.sh prepare
bash mh_external_20261125/run_mh_external.sh check
bash mh_external_20261125/run_mh_external.sh probe
```

prepare는 서버의 실제 PH 데이터와 MH의 궤적/초기 상태 중복, 물리 설정, 모델 신원을 확인하고 계획을 저장한다.

probe는 외부 시연의 상태를 복원하여 84×84 카메라 이미지와 로봇 관측을 생성한다. 모든 21개 모델에서 원본/0.8 입력에 대한 실제 추론 및 배치-RolloutPolicy 일치를 확인한다. 대표 모델 3개는 서로 다른 외부 초기 상태 2개에서 각 입력 조건으로 5 step씩 실행한다. 42개 추론 검사와 12개 짧은 실행이다. 작업 성공 여부는 통과 조건이 아니며 연구 성능 결과가 아니다.

완료 문구: MH_EXTERNAL_COMPATIBILITY_PASSED. 결과 ZIP: outputs/mh_external_probe_latest.zip.

ZIP에는 계획, PNG 미리보기, 실제 검사 입력/예측 NPZ, 상태 복원 수치와 짧은 실행 기록이 포함된다. 전체 원본 데이터와 모델 가중치는 결과 ZIP에 포함하지 않는다.

실제 GPU 호환성을 관찰한 다음 전체 이미지 추출과 본 MSE/성공률 평가 코드를 연결한다. 이 패키지에는 main 명령이 없다.

## 호환성 통과 후: MH 본 평가

`evaluate_mh_main.py`는 기존 PH 모델을 바꾸거나 MH에서 재학습하지 않는다. 별도 공개 자료인 MH `better` 시연 100개(7,228프레임)를 사용한다. 먼저 시연의 저장 상태에서 84×84 RGB와 저차원 관측을 새로 렌더링해 외부 데이터 캐시를 만든다.

- 행동 예측: MH 전문가 관측을 입력해 MH 전문가 행동과 비교한다. 시연별 비중첩 10프레임 구간에서 RNN을 초기화하고, 실제 7,228×7 성분의 MSE를 계산한다.
- 작업 성공률: MH의 각 시작 상태에서 정책이 폐루프로 행동한다. 기본 입력과 프레임별 RGB×0.8 입력을 비교하며, 각각 정책당 100개 시작 상태를 사용한다.
- 전체 규모: 21개 고정 정책×2 입력 조건으로 MSE 42개 조합, 성공률 21×100×2=4,200회.
- 각 조건의 기본 결과는 MH 원본 화면이다. ×0.8은 연구자가 만든 픽셀 밝기 진단 조건이며 외부 공개 조명 벤치마크가 아니다.
- 400스텝 제한은 이전 프로젝트와 맞춘다. MH 공식 500스텝 설정의 정확한 재현이라고 부르지 않는다.

### 실행 순서

호환성 검사 ZIP에 최신 패키지 ZIP을 다시 추출한 뒤, 서버 Linux 셸에서 실행한다.

```bash
cd /path/to/research-project
source activate_project.sh
python -m zipfile -e outputs/mh_external_main_upload_20261125.zip .
bash mh_external_20261125/run_mh_main.sh prepare
bash mh_external_20261125/run_mh_main.sh check
bash mh_external_20261125/run_mh_main.sh smoke
```

`prepare`는 100개 공개 시연의 실제 이미지 관측을 GPU/시뮬레이터에서 재구성하고, 평가 캐시와 계획을 고정한다. `smoke`는 모든 모델의 소규모 MSE 추론과 별도 12개 전체 에피소드로 실행 경로를 확인한다. 작업 성공 여부는 smoke 통과 조건이 아니다. `MH_MAIN_SMOKE_PASSED`가 확인된 뒤에만 본 평가를 실행한다.

```bash
bash mh_external_20261125/run_mh_main.sh main
bash mh_external_20261125/run_mh_main.sh status
```

본 평가는 모델별 200개 에피소드로 진행하며, 현재 모델의 평가를 마친 뒤 체크포인트를 바꾼다. `Ctrl+C`를 한 번 누르면 현재 에피소드 저장 후 멈추고, 같은 `main` 명령으로 재개한다. 요약 ZIP은 `outputs/mh_external_main_latest.zip`이다. 작업 중 `outputs/mh_external_main_latest.txt`가 가리키는 계획과 캐시를 변경하지 않는다.
