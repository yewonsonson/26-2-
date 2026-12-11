# GitHub 저장소 관리

원격 저장소: https://github.com/yewonsonson/26-2-industry-project

## 정리 기준

새 실험은 기존 결과를 덮어쓰지 않고 새 run ID로 저장한다. 학습 seed, 증강 생성 seed, 평가 초기 상태, 입력 조건, checkpoint epoch, 코드·데이터 hash를 함께 기록한다. 성공률과 MSE의 평가 프로토콜이 바뀌면 별도 표로 구분한다.

결과 수정 시에는 원본 기록 → 검증 JSON → CSV → 그래프 → 본문 순서로 일치 여부를 확인한다. `scripts/verify_repository.py`와 `scripts/build_results.py --check`를 실행하고 변경 이유를 CHANGELOG에 남긴다. 성능이 낮은 seed나 실패 사례를 제거해서 표를 갱신하지 않는다.

의도한 변경을 검토한 뒤 `python scripts/update_manifest.py`로 공개 파일 목록과 hash를 갱신하고 `python scripts/verify_repository.py`를 다시 실행한다. 원본 연구 소스나 공개본 근거 파일을 바꾸면 `source_manifest.json`의 출처 이력도 함께 갱신한다.

## 이후 업데이트

GitHub 연결 권한이 유지되면 Codex에게 이 저장소를 지정해 README 수정·새 실험 추가·결과 검증·커밋·브랜치/PR 작업을 요청할 수 있다. 상시 자동 관리나 예약 실행은 별도로 설정한 경우에만 수행한다.

원본 데이터와 가중치는 `.gitignore` 대상이다. 필요한 경우 별도 배포 위치와 checksum을 문서화한다. 오픈소스 라이선스는 연구자·공동 작업 범위에 맞춰 별도로 선택하며 현재 임의의 라이선스를 부여하지 않았다.

로컬에서 시작할 경우:

```bash
git clone https://github.com/yewonsonson/26-2-industry-project.git
```

변경 사항을 push하려면 권한 있는 계정의 GitHub 인증이 필요하다. 인증 토큰이나 비밀번호를 README·코드에 넣지 않는다. 공개용 이력에는 GitHub의 이메일 비공개용 주소를 사용한다.
