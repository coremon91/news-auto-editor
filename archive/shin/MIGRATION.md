# 뉴스 자동 컷편집 프로젝트 이관 기록

## 저장소 목적과 공개범위

이 저장소는 WebRTC 영상 송수신 앱과 뉴스 자동 컷편집 도구를 분리하기 위해 2026-11-01에 만든 **비공개** 저장소입니다. 런타임은 Python 기반 shin CLI입니다. WebRTC Node.js 앱이나 다른 프로젝트 파일은 가져오지 않았습니다.

## 출처와 보존 방식

- 원 저장소: [coremon91/webrtc](https://github.com/coremon91/webrtc) (비공개)
- 원 PR: [webrtc #2](https://github.com/coremon91/webrtc/pull/2)
- 분리 추적: [webrtc #4](https://github.com/coremon91/webrtc/issues/4)
- 원 브랜치: cursor/news-auto-cut-editor-3fc5
- 원 커밋: 157b4d0f751df779b22074432f791977ae98dcb8
- 원 HEAD: 47951e06bf61469c4e0a28f4c8502fe973df3a65

원 PR의 변경 대상 19개 파일을 HEAD 기준으로 경로와 내용을 바꾸지 않고 저장했습니다. JPEG 샘플 이미지와 tests, 설정·문서·다운로드 도우미가 포함됩니다. 원 PR·브랜치는 수정하거나 닫거나 삭제하지 않았습니다.

이 저장소의 초기 커밋은 파일 스냅샷 저장입니다. 원 저장소의 Git 커밋 그래프를 그대로 이식한 것은 아닙니다. 원 커밋 작성자 정보와 변경 이력은 원 PR 및 [보존 패치](docs/migration/webrtc-pr-2.patch)를 참고하세요. 원본 19개 파일의 크기와 SHA-256은 [원본 파일 목록](docs/migration/source-files.json)에 있습니다. 원 코드·주석·저작권 표기는 유지했습니다.

## 현재 검증 범위

- 수행: 원본 파일 확보, 저장소 분리, 원본 파일 해시 기록 및 업로드 후 바이트 동일성 확인.
- 미실시: 의존성 설치, 모델 다운로드, CLI 실행, pytest/ruff 재실행, 실제 KBC 영상·편집 품질 검증.
- 원 PR의 합성 샘플 시험 보고는 과거 작성자 보고이며 이번 이관에서 재현한 결과가 아닙니다.

## 실행 전 확인할 사항

1. README의 Python >=3.10, ffmpeg, Tesseract 및 kor/eng 언어팩을 준비합니다. 합성 샘플 생성에는 espeak-ng가 필요합니다.
2. scripts/download_youtube.sh는 Bash·yt-dlp·Node를 별도로 필요로 합니다. yt-dlp는 현재 requirements.txt에 포함되지 않습니다.
3. 같은 출력 폴더로 컷편집을 다시 실행하면 기존 clips/item_*.mp4를 삭제·재생성하는 코드가 있습니다. 중요한 산출물과 분리된 새 폴더로 시험해야 합니다.
4. 업스트림 포팅 코드, 모델, 샘플 인물 이미지의 라이선스·권리 적합성은 아직 별도 확인 대상입니다. 원 코드의 MIT 표기만으로 모든 자산의 공개·재배포 허가가 확정된 것은 아닙니다.
5. 실제 뉴스 자료는 사용 권한을 확인한 뒤 처리합니다. 공개 전환·원본 영상 공개·장비 출력 변경은 별도 확인이 필요합니다.

## 다음 작업

의존성·삭제 방지·권리 확인 → 격리된 합성 샘플 테스트 → 허가된 실제 뉴스로 검증 → 필요 시 개선 PR. 이관 저장 완료와 기능·품질 검증 완료를 구분합니다.

## 파일 모드 보관 참고

웹 업로드 스냅샷은 원본 Git 실행 권한 비트를 그대로 복원하지 않습니다. 원본에서 실행 가능으로 표시된 파일: `scripts/download_youtube.sh`. 원본 모드는 보존 패치에 남아 있습니다. 다운로드 도우미는 `bash scripts/download_youtube.sh`로 실행하거나 로컬에서 권한을 설정한 뒤 사용하세요.
