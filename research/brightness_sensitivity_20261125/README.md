# 밝기별 오프라인 행동 예측 평가

기존 무증강 및 σ=0.02/0.05/0.10 모델 각 seed 3개를 재학습 없이 평가한다. 새로운 실험 결과는 회사 서버에서 실행하기 전에는 존재하지 않는다.

- 기존 원본 검증 시연 20개, 실제 프레임 1026개. 기존 공통 MSE와 동일한 겹치지 않는 길이 10 시퀀스와 RNN 초기화를 사용한다. 패딩은 제외한다.
- 입력 RGB에 계수 1.00, 0.95, 0.90, 0.85, 0.80을 곱한다. 각 평가에서 시퀀스 전체에 같은 계수를 적용한다. 로봇 상태와 전문가 행동은 바꾸지 않는다.
- 전처리: float32 곱셈, 반올림, [0,255] 제한, uint8. 계수 1.0은 원본 바이트를 보존한다.
- 12개 모델 × 5계수 = 60개 모델/계수 평가. 총 실제 프레임 예측 61560개. 시뮬레이터 실행이나 작업 성공률 측정이 아니다.
- 새 추론에서 계수 1.0의 모든 예측을 이미 저장된 공통 평가 예측과 비교한다. 허용 차이 1e-4를 고정한다. TF32를 끈 기존 FP32 설정을 그대로 사용한다.
- smoke는 모든 12개 모델에서 원본 및 0.8 입력, 전문가 닫기 전환이 들어 있는 시퀀스와 첫 시퀀스를 검사한다. 배치/공식 RolloutPolicy 전처리 및 RNN 일치도 확인한다.
- 기존 원본 검증 MSE, 그리퍼 명령 방향, 전환 전후 ±1/3/5 구간, 동일 모델의 원본 예측 대비 변화량을 저장한다. 예측이 변하지 않는 것만으로 좋은 정책이라고 판단하지 않는다.
- 이 분석은 기존 개발 검증 데이터에 대한 후속 진단이다. 새로운 최종 테스트나 물리적 조명 평가가 아니며, 작업 실패 원인을 입증하지 않는다.

## 서버 Linux에서 실행

```bash
cd /path/to/research-project
source activate_project.sh
python -m zipfile -e outputs/brightness_sensitivity_upload_20261125.zip .
bash brightness_sensitivity_20261125/run_sensitivity.sh prepare
bash brightness_sensitivity_20261125/run_sensitivity.sh check
bash brightness_sensitivity_20261125/run_sensitivity.sh smoke
```

BRIGHTNESS_SENSITIVITY_SMOKE_PASSED가 나온 뒤:

```bash
bash brightness_sensitivity_20261125/run_sensitivity.sh main
```

완료 문구: BRIGHTNESS_SENSITIVITY_MAIN_COMPLETED: 60/60 pairs.

기록 ZIP: outputs/brightness_sensitivity_latest.zip. 계획, 60개 평가 기록과 프레임별 예측/전문가 행동 NPZ, 코드가 포함된다. 원본 이미지와 모델 가중치는 포함하지 않는다.

중단 후 같은 main 명령으로 재개할 수 있다. 완료된 기록은 hash와 수치를 검증하고 건너뛴다. 저장 중 중단된 미완료 NPZ는 incomplete 폴더로 보존하고 해당 조합을 재계산한다. 오류는 errors 폴더에 남는다.

```bash
bash brightness_sensitivity_20261125/run_sensitivity.sh status
bash brightness_sensitivity_20261125/run_sensitivity.sh collect
```

기존 학습 모델과 이전 평가 파일은 읽기만 한다. 출력은 별도 outputs/brightness_sensitivity_*에 저장한다.
