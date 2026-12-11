# 새 초기 상태에서의 조명 평가

## 평가 목적과 범위

무증강과 기존 증강 모델의 기본 작업 능력 및 외부 조명 규칙에 대한 대응력을 비교한다. 기존 개발 상태 50개를 반복 사용하는 대신 새 초기 상태 50개를 사용한다. 기존 결과를 덮어쓰거나 결과가 좋은 모델을 선택하지 않는다.

- 기존 18개 모델과 새 무증강 3개, 고유 모델 21개 전부. checkpoint는 epoch 50.
- 공식 Lift 초기화 분포에서 실행 검사 2개와 본 평가 50개를 별도로 생성한다.
- 이전 개발 상태 50개, 원본 시연 200개의 초기 상태 및 새 상태 간 중복을 검사한다. 시뮬레이션 시간만 다른 상태는 다른 물리 사례로 인정하지 않는다. 중복이 나오면 자동으로 다른 사례를 뽑지 않고 중단한다.
- 기본 조명과 RoboSaGA 조명 전용 규칙을 적용한 조건. 각 light diffuse RGB를 각각 U(0.1,0.8)에서 뽑고 에피소드 동안 고정한다. 실제 시뮬레이터 XML 조명만 변경한다.
- 같은 사례의 물리 상태와 조명 표본은 모든 모델에서 같다. 조명 평가 순서를 모델마다 25/25로 균형 배정한다.
- 본 평가 21×50×2=2,100회. 각 조합은 1회이며 학습 seed는 조건별 3개다.
- 모델 성공률은 각 조명에서 50개 기준으로 계산하고, 조건 요약은 학습 seed 3개 평균과 표본 표준편차다. 150개의 서로 다른 초기 상태라고 부르지 않는다.
- 최대 400 step, 공식 Lift task success 판정을 사용한다. 무증강의 기본 성공률과 외부 조명 성능 저하 및 증강의 기본 성능 손실/이득을 함께 본다.
- 공통 MSE와 같은 FP32 설정을 사용하며, 모델·검증 자료·초기화 분포·난도를 평가 결과에 맞춰 변경하지 않는다.
- RoboSaGA 조명 규칙을 현재 robosuite에 옮긴 평가다. 전체 RoboSaGA 벤치마크 재현이나 공인 고정 테스트셋이라고 명명하지 않는다. 시간에 따라 변하는 조명, 실제 로봇, 다른 작업으로의 일반화를 평가하지 않는다.

## 실행 순서: 회사 서버 Linux 셸

```bash
cd /path/to/research-project
source activate_project.sh
python -m zipfile -e outputs/final_lighting_evaluation_upload_20261120.zip .
bash final_lighting_evaluation_20261120/run_final_lighting.sh freeze
bash final_lighting_evaluation_20261120/run_final_lighting.sh check
bash final_lighting_evaluation_20261120/run_final_lighting.sh smoke
```

freeze는 실제 환경에서 52개 초기 상태와 조명을 고정하고 정책의 작업 결과를 보지 않는다. 기존 폴더와 학습 모델은 변경하지 않는다. 파일은 outputs/final_lighting_eval_*에 저장하고 pointer는 outputs/final_lighting_eval_latest.txt다.

smoke는 별도 초기 상태 2개에서 무증강·무작위·점차 어두워짐 seed 1을 두 조명으로 실행한다. 총 12회이며 작업 실패도 정상적인 결과로 보존한다. 성공률이 높아야 통과하는 검사가 아니다. 기술적 상태 복원·입력 일치·실행 오류만 점검한다.

FINAL_LIGHTING_SMOKE_PASSED가 나온 다음:

```bash
bash final_lighting_evaluation_20261120/run_final_lighting.sh main
```

완료: FINAL_LIGHTING_MAIN_COMPLETED: 2100/2100 trials.

기록 ZIP: outputs/final_lighting_evaluation_latest.zip. 계획, 상태 HDF5, 실행별 결과, 오류 이력, 모델/조건별 CSV와 실행 코드가 포함된다. 모델 가중치·학습 데이터는 포함하지 않는다.

## 중단과 재개

tmux 안에서 실행한다. Ctrl+B를 누르고 놓은 다음 D를 누르면 접속을 끊어도 작업은 계속 진행한다.

명시적으로 멈추려면 Ctrl+C를 한 번 누른다. 현재 실행을 끝내고 저장한 다음 FINAL_EVALUATION_PAUSED가 출력된다. 같은 main 명령으로 재개하면 저장된 완료 결과의 신원과 hash를 확인하고 건너뛴다. 이미 완료된 결과를 재실행해 바꾸지 않는다.

```bash
bash final_lighting_evaluation_20261120/run_final_lighting.sh status
bash final_lighting_evaluation_20261120/run_final_lighting.sh main
```

기술적 오류는 오류 기록으로 보존하고 정책 실패로 집계하지 않는다. 잘못된 입력·상태 복원·다른 모델 hash·누락/중복은 중단한다. 일부 오류가 발생한 경우 데이터를 고쳐 임의로 계속하지 말고 기록부터 확인한다.
