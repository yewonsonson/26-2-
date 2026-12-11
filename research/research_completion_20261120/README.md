# 무증강 기준선 및 외부 조명 호환성 검사

작성일: 2026-11-20. 회사 서버에서 실제 실행하는 것은 사용자다. 로컬 CPU 검사는 가상 데이터와 가짜 checkpoint를 사용하며 연구 성능을 생성하지 않는다.

## 이번 단계의 목적

1. RQ1의 원본 시연·복제본 배치·BC-RNN 구조·학습량에 맞춘 무증강 기준선 seed 1, 2, 3을 새로 학습한다.
2. RoboSaGA 공개 구현의 lighting 전용 규칙을 현재 robosuite 1.5/MuJoCo 환경에 적용할 수 있는지 확인한다.
3. 이 두 기록을 분석한 다음 공통 오프라인 평가와 새 초기 상태의 최종 평가를 구현·고정한다. 최종 평가가 이미 준비·완료됐다고 해석하지 않는다.

## 무증강 조건

- 원본 학습 시연 180개와 원본 검증 시연 20개를 기존 split 그대로 사용한다.
- RQ1과 같은 이름·순서로 원본 학습 시연을 3번 복제한다. 학습 시연 540개는 새로운 전문가 시연 540개가 아니다.
- 모든 RGB·상태·행동은 원본과 완전히 같고, 학습 brightness_factors는 모두 1이다. 검증 시연에는 factor를 추가하지 않는다.
- BC-RNN과 나머지 학습 설정은 RQ1 shuffled seed 1~3 config에서 가져온다. 실험명·데이터 경로·출력 폴더만 바꾼다.
- 학습 seed 1, 2, 3 각각 50 epochs × 100 updates = 5,000 updates. 학습 중 정책 rollout은 하지 않는다.
- 별도 1 epoch × 10 updates 시험 학습에서 검증 filter는 None이고 validate=False다. 본 학습은 validate=True, valid filter를 사용한다.
- 최종 epoch 50을 사용한다. 성능이 낮은 seed만 교체하거나 가장 좋은 중간 모델로 바꾸지 않는다.
- prepare 단계는 기존 RQ1 manifest, 원본 RGB checksum, 원본 train.py checksum을 확인한다. 데이터·원본 시연별 매핑·이미지와 행동·설정·완료 기록도 검사한다.
- 이미 성공한 학습은 hash 검증 후 건너뛴다. 실패/중단 기록은 자동으로 덮어쓰거나 재학습하지 않는다.
- 기본 경로는 data/matched_noaug_latest.txt에 기록한다. data/brightness_order_*와 기존 모델을 변경하지 않는다.

## 서버 실행 순서

모든 bash 명령은 회사 서버의 Linux 셸에서 실행한다. Windows PowerShell에서는 실행하지 않는다.

```bash
cd /path/to/research-project
source activate_project.sh
python -m zipfile -e outputs/research_completion_upload_20261120.zip .
bash research_completion_20261120/run_completion.sh prepare
bash research_completion_20261120/run_completion.sh check
bash research_completion_20261120/run_completion.sh smoke
```

시험 학습의 실제 성공 표시는 MATCHED_NOAUG_SMOKE_COMPLETED seed=1 이다. check의 성공은 파일 검사만 통과한 것이다.

```bash
bash research_completion_20261120/run_completion.sh main
bash research_completion_20261120/run_completion.sh status
```

본 학습 완료 표시는 MATCHED_NOAUG_ALL_COMPLETED: 3/3 new controls 이다. 기록 ZIP은 outputs/matched_noaug_training_latest.zip 이다. 데이터와 무거운 모델 파일은 ZIP에 포함하지 않으며 서버에 보존한다.

tmux 안에서 실행하면 로컬 컴퓨터를 끄거나 SSH 연결이 끊겨도 서버에서 계속 실행한다. Ctrl+B를 누른 뒤 놓고 D를 누르면 tmux에서 나간다. 실행 중인 학습을 Ctrl+C로 종료하지 않는다.

## 외부 조명 검사

```bash
bash research_completion_20261120/run_completion.sh probe-lighting
```

규칙 출처: https://github.com/Zheyu-Zhuang/RoboSaGA/blob/master/robosuite/robosuite/utils/saga_utils.py

- 공개 randomize_lighting의 lighting 전용 모드는 장면 XML의 각 light diffuse RGB를 각각 U(0.1,0.8)에서 뽑는다. lighting_and_shadow 모드는 이번 범위에 넣지 않는다.
- snapshot SHA256: 542701928faf848ffc7c30eb3444ca3c5b76a6123657692b59fe35a51309643b.
- 원본 코드는 .source.txt로 보관만 하며 실행하지 않는다. RGB diffuse 속성만 바꾸는 작은 함수를 별도 구현했다.
- 기존 shuffled seed 1 epoch 50 모델과 기존 개발 초기 상태 2개로 호환성만 검사한다. 각 조건에서 모델 행동 1회와 simulator step 1회만 확인한다. 이 상태들은 최종 평가에 쓰지 않는다.
- native와 외부 조명에서 물리 상태가 1e-10 안에서 같고 로봇 관측이 같아야 한다. 실제 84×84 모델 입력 이미지가 바뀌고 CUDA 행동 예측과 step이 유한한지도 확인한다.
- 결과: outputs/external_lighting_probe_latest.zip. 성공 시 EXTERNAL_LIGHTING_COMPATIBILITY_PASSED가 표시된다. 실패해도 error와 부분 검사 기록 ZIP을 보존한다.
- 에피소드 내 조명은 고정이다. 시간에 따라 변하는 조명 시험이나 최종 성공률 평가는 아니다.
- 현재 환경으로 옮긴 외부 조명 규칙의 호환성 검사이며 RoboSaGA의 전체 벤치마크 재현/공인 테스트셋이라고 부르지 않는다. RoboSaGA augmentation이나 구버전 환경을 설치하지 않는다.

## 다음에 고정할 최종 평가 초안

아래는 호환성 검사 전의 초안이며 아직 실행하거나 동결하지 않았다.

- 기존 고유 모델 18개와 새 무증강 모델 3개, 총 21개를 모두 포함한다. RQ1 shuffled/0.05 모델은 한 번만 센다.
- 모델은 epoch 50으로 고정하고 3개 seed를 모두 유지한다.
- 공식 Lift 초기화 분포에서 새 초기 상태 50개를 생성해 XML·상태·episode metadata와 함께 저장한다. 기존 개발 50개 및 원본 시연 초기 상태와의 중복 여부를 점검한다.
- native + 외부 조명 규칙, 2개 평가 조건을 사전에 고정한다. 두 조건 모두 같은 물리 초기 상태를 사용하며 외부 조명 표본도 모델마다 같게 고정한다.
- 각 모델·각 상태·각 평가 조건을 1회씩, 총 21×50×2=2,100회를 계획한다. 기존 개발 결과는 별도로 남긴다.
- 이식이 불가능하면 임의 조건을 외부 벤치마크라고 명명하지 않는다. native/0.8의 독립 새 사례 평가로 범위를 제한하고 외부 조명 미검증을 한계로 보고한다.
- 기존 valid 20개는 개발 검증 자료다. 전체 모델에 공통된 시퀀스·RNN reset·padding mask·집계 방식으로 오프라인 MSE를 따로 측정한다. 현재 학습 로그의 검증 10배치 MSE와 구분한다.
- 최종 결과를 보고 checkpoint·시드·계수 범위·시험 난도를 바꾸지 않는다. 기본 성능 손실과 변화 조건의 이득을 모두 기록한다.
