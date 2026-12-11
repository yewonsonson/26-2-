# RoboSplat / robomimic 공개 코드 범위 검증
확인일: 2026-10-29 KST
범위: 공개 저장소 기본 브랜치 코드 및 논문을 정적으로 검토. 회사 GPU 재접속, 패키지 설치, 시연 다운로드, RGB 렌더링, 정책 학습 및 rollout은 이번 조사에서 실행하지 않았다.

## 조회한 revision
- RoboSplat main: 372c9c735555ea79ffab1361afd4ca20f4ff1105
- robomimic master: d309eaecc18acf4152a830a895a6984b8ac71b05
- robosuite 성공 판정은 master와 v1.5.1에서 확인. 실제 실행환경 버전은 예비실험에서 고정한다.

## 확정된 주요 사실
1. RoboSplat의 조명 증강은 자동이다. generate_demo.py의 프레임 루프 안에서 augment_lighting_for_scene를 호출한다. 이 함수는 RGB 채널별 scale, offset과 Gaussian noise를 샘플링하고 Gaussian 색상 계수를 수정한다. GUI에서 프레임별로 밝기를 수동 편집하는 흐름이 아니다. 학습된 생성 모델이 밝기를 자동 최적화하는 방식과도 구분한다.
2. 공개 예제는 카메라/외관/물체 위치와 행동 궤적의 증강·렌더링 및 H5 기록을 포함한다. robot_util.py에는 SAPIEN 장면, Panda 로봇, MPLib planner, step 함수도 있다. 따라서 시뮬레이션 관련 코드가 전혀 없다고 표현하면 틀리다.
3. 조사한 RoboSplat 자체 코드에는 논문의 정책 학습 엔트리포인트, 실물 배포 제어기, 작업별 폐루프 평가 엔트리포인트와 성공 판정 루틴이 확인되지 않는다. 자산/전처리 코드의 외부 Google Drive 링크는 README 및 저자 답변에 존재하지만, 압축파일 내용 전체와 실행 가능성은 확인하지 않았다.
4. 논문 V는 실물 Franka Research 3 및 두 D435i 카메라를 사용한 평가를 기술하고, 성공률(SR), 설정당 정책별 30회 실행을 명시한다. 평가지표 미공개라는 표현은 부정확하다. 원 논문의 평가용 물리 시뮬레이터가 제공되지 않았다는 문제와 실물 실험의 실행 코드 공개 범위를 구분한다.
5. 공개 생성기의 action_list는 7개 관절 목표와 gripper의 8차원 명령으로 구성되며 DataRecorder가 이를 저장한다. 논문은 relative end-effector pose 학습을 기술하므로, 제공 H5를 다른 정책/제어기에 바로 투입할 수 있다고 보장하지 않는다. HDF5 필드명 변경만으로 해결되지 않는다.
6. Lift PH는 robomimic의 공개 시뮬레이션 작업 데이터이며 PH 문서는 숙련 조작자의 성공 시연 200개를 설명한다. 현재 v1.5/lift/ph 폴더에는 demo_v15.hdf5와 low_dim_v15.hdf5가 보이며 이미지 파일이 별도로 제공되는 것은 확인되지 않는다. raw states에서 RGB 추출 경로가 필요하다.
7. examples/train_bc_rnn.py의 robosuite 설정은 obs.rgb=[]이다. 이 예제를 그대로 실행하는 것을 RGB BC-RNN 밝기 실험으로 부르면 안 된다. generate_paper_configs.py의 image 설정과 BC-RNN 설정을 조합해 목적에 맞는 JSON을 구성해야 한다.
8. robomimic train.py에 GPU 선택, 학습, rollout 코드가 있고 run_trained_agent.py는 Success_Rate를 계산한다. env_robosuite.py는 robosuite _check_success로 연결한다. Lift v1.5.1 판정은 cube 중심 z > table 표면 z + 0.04m이다. 원래 위치로부터 4cm 상승 또는 일정 시간 유지와 동일하지 않다.

## 현재 추천하는 구현 연결
- robomimic/robosuite/MuJoCo: 공개 Lift 데이터, RGB 생성, BC-RNN 학습, 폐루프 평가 기반.
- 직접 구현할 것: 자동 시간 스케줄러, 밝기 변환 배치 처리, 데이터 구성·분할 검증, 조건/seed 설정 생성, 평가 관측 변환 wrapper, 결과 집계.
- 최소 RGB 실험은 RoboSplat-inspired 통제 연구이다. RoboSplat 원형의 데이터 생성과 학습/평가를 완전 재현했다고 표현하지 않는다.
- 실제 RoboSplat 조명 함수를 쓰는 보완 실험은 GS 자산/렌더러 실행 확인 후 별도 수행한다. 이를 Lift 학습/rollout에 바로 연결할 수 있다는 근거는 없다.
- 자동 실행과 자동 최적화/알고리즘 신규성은 서로 다른 주장이다. 규칙 기반 시간 스케줄러는 충분히 자동 실행할 수 있지만, 성능/독창성은 별도 검증 대상이다.
- 보고서의 점진적 변화는 Block 유지와 구분한다. 분포 통제 설계와 스케줄 정의는 예비실험에서 동결해야 한다.

## 출처
- [RoboSplat README](https://github.com/InternRobotics/RoboSplat/blob/main/README.md)
- [generation](https://github.com/InternRobotics/RoboSplat/blob/main/data_aug/generate_demo.py)
- [augmentation](https://github.com/InternRobotics/RoboSplat/blob/main/data_aug/util/augment_util.py)
- [robot utility](https://github.com/InternRobotics/RoboSplat/blob/main/data_aug/util/robot_util.py)
- [recording](https://github.com/InternRobotics/RoboSplat/blob/main/data_aug/util/data_record_util.py)
- [paper](https://arxiv.org/html/2504.13175v1)
- [author real world code reply](https://github.com/InternRobotics/RoboSplat/issues/2#issuecomment-2928896460)
- [preprocessing author reply](https://github.com/InternRobotics/RoboSplat/issues/9#issuecomment-3605176241)
- [datasets](https://huggingface.co/datasets/robomimic/robomimic_datasets/tree/main/v1.5/lift/ph)
- [dataset documentation](https://github.com/ARISE-Initiative/robomimic/blob/master/docs/datasets/robomimic_v0.1.md)
- [download](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/download_datasets.py)
- [RGB extraction](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/dataset_states_to_obs.py)
- [BC-RNN example](https://github.com/ARISE-Initiative/robomimic/blob/master/examples/train_bc_rnn.py)
- [image experiment settings](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/generate_paper_configs.py)
- [training](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/train.py)
- [sequence dataset](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/utils/dataset.py)
- [evaluation](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/scripts/run_trained_agent.py)
- [environment wrapper](https://github.com/ARISE-Initiative/robomimic/blob/master/robomimic/envs/env_robosuite.py)
- [Lift success](https://github.com/ARISE-Initiative/robosuite/blob/v1.5.1/robosuite/environments/manipulation/lift.py)

