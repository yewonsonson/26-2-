# 자료와 출처

## 포함한 자료

- 실제 사용한 학습·데이터 생성·평가·분석·CPU 검사 Python/Bash 소스.
- 원래 설정 템플릿과 날짜별 모델 registry·배포 manifest.
- 기존 분석에서 검증된 JSON·CSV와 최종 광원/MH 고정 계획.
- 최종 본 평가 에피소드 2,100+4,200회의 성공 여부·step·상태 ID·모델 및 계획 hash.
- 당시 환경 기록과 연구 과정·결과 해설.

소스 파일 출처와 SHA256은 [source_manifest.json](../source_manifest.json)에 있다. Python/Bash의 연구 로직과 실험 수치는 유지하면서, 개인정보가 포함된 로컬·서버 경로를 공개용 경로로 익명화했다. 변경한 파일은 원본 hash와 공개본 hash를 구분해 기록했다. 내부의 원본 checkpoint·계획 hash는 원래 실험 신원 기록이다.

`results/protocols/`의 계획·요약도 경로를 가린 공개본이다. 과거 trial의 `plan_sha256`과 공개본 파일 자체의 hash를 같다고 간주하지 않는다. 원본 byte-level 검증에는 원본 ZIP을 사용한다.

`/path/to/research-project`와 `/local/workspace` 등은 공개본의 예시 경로다. 실제 실행에서는 자신의 데이터·모델 위치를 지정하고 새 manifest를 생성해야 한다. 당시 배포 패키지의 hash는 원래 실행 자료를 가리키며, 경로를 익명화한 공개 파일의 hash와 다를 수 있다.

## 포함하지 않은 자료

원본/증강 HDF5, 모델 가중치, 예측 NPZ, 동영상, 결과 ZIP 원본, 가상환경, 회사 내부 문서, 다른 참여자의 계획, 학생번호가 포함된 제출 문서, 임시 문서 렌더링을 제외했다. 최종 보고서는 저장소용 Markdown으로 재구성했다. 서버 접속·인증 정보를 추가하지 않았다.

현재 성공률은 포함된 에피소드 CSV에서 재집계할 수 있다. MSE는 기존 원본 ZIP·예측 배열을 검증한 JSON을 근거로 보고하며, 경량 저장소만으로 원래 관측에서 정책 추론을 반복하지는 못한다.

## 공개 데이터

공식 데이터 저장소: [robomimic/robomimic_datasets](https://huggingface.co/datasets/robomimic/robomimic_datasets). MH 평가 원본은 `v1.5/lift/mh/demo_v15.hdf5`, revision `74fa018461f479cd9fd15b924a16103012096203`다. 경로·SHA256·시연 목록은 `research/mh_external_20261125/dataset_spec.json`에 있다. PH/MH 중복과 메타데이터 점검은 `results/evidence/external_lift_data_audit_20261125/`에 보존했다.

## 코드와 연구 아이디어의 출처

BC-RNN 학습은 robomimic, 환경은 robosuite/MuJoCo를 사용했다. 연구에서 작성한 코드는 이들 위에서 데이터를 구성하고 실행·평가·분석을 관리한다.

RoboSaGA의 `randomize_lighting` 중 lighting 전용 규칙을 참고해 XML light의 diffuse RGB만 변경하는 함수를 별도로 구현했다. 참고 snapshot SHA256은 `542701928faf848ffc7c30eb3444ca3c5b76a6123657692b59fe35a51309643b`이며 전체 RoboSaGA 코드를 실행한 것은 아니다. 원문 snapshot 자체는 이 저장소에 복사하지 않았다.

RoboSplat은 연구 방향 검토 때 참고했다. 2026-10-29 코드 점검에서 본 revision은 `archive/2026-10-29-code-audit.md`에 있다. 그 revision을 실제 모든 학습의 실행 commit으로 단정하지 않는다.
