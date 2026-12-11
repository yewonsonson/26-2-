# 아주대학교 2026학년도 2학기 산업체 연계 자기주도프로젝트

## 연구 주제

밝기 증강 설계가 로봇 모방학습 정책 성능에 미치는 영향

**Effects of Brightness Augmentation Design on Policy Performance in Robot Imitation Learning**

2026학년도 2학기 산업체 연계 자기주도프로젝트

같은 로봇 작업도 카메라 화면의 밝기가 바뀌면 학습된 정책이 다르게 행동할 수 있다. 이 연구는 밝기 증강 데이터를 만들 때 **같은 밝기 계수를 프레임에 배치하는 순서**와 **계수 분포의 폭**이 행동 예측 오차와 작업 성공률에 어떻게 나타나는지 비교했다. 공개 Lift 시연과 BC-RNN을 사용한 시뮬레이션 실험이다.

## 핵심 관찰

- **조명 변화에 따른 성능 저하:** 학습 조건을 맞춘 무증강 모델의 평균 성공률은 새 초기 상태에서 기본 조명 **84.0%**, 광원 변경 **52.0%로** 나타났다.
- **RQ1 — 적용 순서:** 시연·복제본마다 같은 계수 목록을 사용한 세 규칙 중, 무작위 배치는 공개 MH 원본/RGB×0.8 입력 모두에서 두 단방향 배치보다 성공률이 높고 MSE가 낮았다.
- **RQ2 — 분포 폭:** MH RGB×0.8에서 설정 σ=0.05의 MSE가 **0.04294**로 가장 낮았지만, 세 무작위 분포 중 성공률 평균은 σ=0.10에서 **82.7%로** 가장 높았다. MSE와 성공률의 순위가 일치하지 않았다.

모든 환경에서의 최적 증강이나 원인 기전을 입증한 결과는 아니다. 학습 seed는 조건당 3개이며, 실제 로봇·다른 작업·시간에 따라 변하는 광원은 평가하지 않았다.

## 문서 안내

| 읽고 싶은 내용 | 문서 |
|---|---|
| 연구 질문, 통제 조건, 지표 정의 | [실험 설계](docs/methods.md) |
| 방향 탐색부터 최종 검증까지 | [연구 과정](docs/research-process.md) |
| 초기 RQ1·RQ2와 최종 결과 전체 | [실험 결과와 해석](docs/results.md) |
| 결과표 재생성, CPU 검사, 학습 재현 범위 | [실행 및 재현 안내](docs/reproduction.md) |
| 코드별 역할과 시작점 | [코드 안내](docs/code-guide.md) |
| 자료 출처, 포함·제외 파일, 변경 이력 | [자료와 출처](docs/provenance.md) |
| GitHub 업로드와 이후 수정 방법 | [저장소 관리](docs/github-management.md) |
| 문서 표시·링크·결과 집계 점검 | [검증 기록](VALIDATION.md) |

## 공통 실험 설정

| 항목 | 설정 |
|---|---|
| 작업 / 정책 | robosuite·MuJoCo Lift / robomimic BC-RNN |
| 학습 데이터 | 공개 PH 200개 시연 → 원본 시연 단위 train 180 / valid 20 |
| 입력 | agentview RGB 84×84 + 로봇 저차원 관측 |
| 증강 데이터 | 학습 시연당 3복제 → 540개; 검증 영상은 원본 유지 |
| 학습 | seed 1·2·3, 50 epochs×100 updates=5,000 updates/모델 |
| 주요 설정 | batch 8, sequence length 10, learning rate 0.0001 |
| 최종 모델 | epoch 50 고정; 7조건×3 seed=21개 고유 모델 |
| 외부 공개 평가 | MH `better` 100개 시연, 7,228프레임; 재학습 없음 |
| 작업 평가 | 최대 400 step, 환경의 Lift 성공 판정 |

`shuffled` 모델은 RQ1과 RQ2의 σ=0.05 대조군에 공통 사용했다. 재평가를 새 모델로 중복 계산하지 않는다. 540개 학습 시연도 540개의 새로운 전문가 시연을 뜻하지 않는다.

## 최종 평가 결과

### 새 초기 상태 50개: 시뮬레이터 광원 변경

| 조건 | 공통 PH MSE ↓ | 기본 조명 성공률 | 광원 변경 성공률 |
|---|---:|---:|---:|
| 무증강 | 0.04348 | 84.0% | 52.0% |
| 무작위 (σ=0.05) | 0.04304 | 80.7% | 83.3% |
| 점차 밝아짐 | 0.05878 | 37.3% | 44.7% |
| 점차 어두워짐 | 0.18179 | 0.0% | 18.7% |
| 방향 혼합 | 0.04559 | 82.0% | 72.0% |
| 무작위 (σ=0.02) | 0.04416 | 84.7% | 69.3% |
| 무작위 (σ=0.10) | 0.05021 | 90.0% | 77.3% |

조건당 학습 seed 3개 평균. 각 모델은 조명별 같은 초기 상태 50개를 평가했다(전체 2,100회). 광원 변경은 각 light의 diffuse RGB를 U(0.1,0.8)에서 뽑아 에피소드 동안 고정한 조건이다. 픽셀에 0.8을 곱한 조건과 다르다. 표의 공통 PH MSE는 원본 valid 20개·1,026프레임 전체를 동일 프로토콜로 다시 평가한 값이다.

![기본 조명과 변경 조명의 조건별 성공률](results/figures/final_lighting.png)

### 별도 공개 MH 시연: 원본 / RGB×0.8

| 조건 | 원본 MSE ↓ | 원본 성공률 | RGB×0.8 MSE ↓ | RGB×0.8 성공률 |
|---|---:|---:|---:|---:|
| 무증강 | 0.04584 | 79.0% | 0.17657 | 0.0% |
| 무작위 (σ=0.05) | 0.04511 | 75.7% | 0.04294 | 80.3% |
| 점차 밝아짐 | 0.05542 | 38.3% | 0.11101 | 19.0% |
| 점차 어두워짐 | 0.15684 | 0.0% | 0.38483 | 0.3% |
| 방향 혼합 | 0.04791 | 77.0% | 0.04617 | 83.0% |
| 무작위 (σ=0.02) | 0.04606 | 80.3% | 0.04734 | 79.7% |
| 무작위 (σ=0.10) | 0.04989 | 88.0% | 0.04807 | 82.7% |

각 모델·각 입력에서 MH 시작 상태 100개를 사용했다(전체 4,200회). MSE는 전문가 관측·행동 7,228프레임에서, 성공률은 같은 시연의 시작 상태에서 정책이 직접 행동한 결과로 계산했다. RGB×0.8은 연구자가 만든 디지털 밝기 진단 조건이다.

![공개 MH 평가에서의 조건별 성공률](results/figures/mh_success.png)

원본 입력에서 무작위 증강이 무증강을 항상 이기지는 않았다. 또한 MH의 방향 혼합은 RGB×0.8에서 평균 83.0%로, 무작위 σ=0.05의 80.3%보다 높았다. 따라서 “무작위가 최고”라는 표현은 RQ1의 **세 규칙 직접 비교 범위**에서만 사용한다. seed별 값과 표준편차는 [결과표](results/tables/)에 보존했다.

## 폴더 구조

```text
.
├── README.md
├── docs/                 # 연구 과정·설계·결과·재현·코드 설명
├── research/             # 실제 사용한 Python·Bash 코드, 당시 설정/실행 기록
│   ├── build_brightness_order_datasets.py
│   ├── run_brightness_order_training.py
│   ├── brightness_variance_pilot.py
│   ├── run_brightness_variance_training.py
│   ├── research_completion_20261120/        # 무증강 기준선
│   ├── common_validation_20261120/          # 공통 MSE
│   ├── final_lighting_evaluation_20261120/  # 새 상태·광원 변경
│   └── mh_external_20261125/                # MH 외부 평가
├── configs/              # 새 데이터 준비에 사용할 경로 정리 템플릿
├── environment/          # 실제 실험 환경 기록
├── results/
│   ├── evidence/         # 기존 분석에서 검증된 JSON·CSV
│   ├── protocols/        # 최종 평가의 고정 계획·요약
│   ├── tables/           # seed별 수치와 본 평가 6,300회 기록
│   └── figures/          # 결과표에서 생성한 그래프
├── scripts/              # 가벼운 결과 재생성·저장소 검증
└── archive/              # 당시 연구 정리와 수정 전 코드
```

## 빠르게 확인하기

Python 3.12에서 저장소 루트 기준:

```bash
python scripts/verify_repository.py
python scripts/build_results.py
```

두 명령은 표준 라이브러리만 사용하며 GPU·원본 데이터·모델 가중치가 필요 없다. `build_results.py`는 포함된 검증 JSON에서 요약표와 [상세 결과표](results/tables/RESULTS.md)를 재생성한다. 연구 학습을 새로 수행하는 명령이 아니다. 그림 재생성:

```bash
python -m pip install -r requirements-analysis.txt
python scripts/plot_results.py
```

**재현 범위:** 이 저장소에는 코드·설정·검증된 결과 기록이 있다. 원본/증강 HDF5, 모델 가중치, 회사 서버 접속 정보는 포함하지 않았다. 과거 실행 코드는 당시 경로와 hash를 검사하므로 clone만으로 전체 학습이 즉시 재실행되지는 않는다. [실행 안내](docs/reproduction.md)에 필요한 자산과 경로 복원 절차를 구분했다.

## 참고한 공개 자원

- [robomimic](https://github.com/ARISE-Initiative/robomimic) · [공식 데이터 안내](https://robomimic.github.io/docs/datasets/overview.html): 시연 학습과 BC-RNN, 데이터 처리.
- [robosuite](https://github.com/ARISE-Initiative/robosuite): Lift 시뮬레이션.
- [RoboSaGA](https://github.com/Zheyu-Zhuang/RoboSaGA): 광원 변경의 lighting 전용 규칙을 현재 환경에 옮겨 사용. 전체 벤치마크 재현은 아니다.
- RoboSplat은 초기 관측 증강 방향 탐색의 참고 연구다. 이 프로젝트에서 3D Gaussian Splatting 렌더링을 수행하지 않았다.

출처와 사용 범위는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 정리했다. 저장소 전체에 새 오픈소스 라이선스를 임의로 지정하지 않았다.
