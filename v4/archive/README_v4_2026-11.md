# KBC 뉴스 컷편집 v4 기준 실험

## 범위와 금지 사항

- 원본 Qwen 체크포인트를 어댑터 없이 4비트 NF4로 읽어 추론한다. 원본 파일 자체를 변환·덮어쓰지 않는다.
- faster-whisper large-v3 한국어 STT, A=영상, B=STT, C=영상+STT를 같은 Qwen으로 비교한다.
- LoRA/QLoRA 학습, optimizer, 자동 재학습, Windows 예약 작업, Aside routine을 만들거나 실행하지 않는다.
- v2/v3 코드·체크포인트·어댑터는 입력으로도 사용하지 않는다. 기존 라벨은 추론 입력에 사용하지 않는다.
- 모든 새 코드/모델/산출물은 이 v4 폴더에 둔다. 원본 방송은 상위 폴더에서 읽기만 한다.
- 현재 작업은 실험과 사람 검수용 출력이다. 검수된 정답이 없으면 정확도·LoRA 효과를 주장하지 않는다.

## 데이터 분리

개발: 2026-10-28 `l8kl_k2YpoY`, 2026-10-27 `a3MZn5k1evw`.
평가: 2026-10-26 `uVU5M3Y6IkY`.

평가 방송은 과거 v2/v3 작업에서 이미 살펴본 자료다. 새 프롬프트에는 정답을 주지 않지만, 완전히 미노출된 최종 검증 데이터라고 부를 수 없다. 실제 운영 일반화 검증에는 새로운 방송일이 추가로 필요하다.

## 환경

- STT Python: `.venv-stt\Scripts\python.exe`
- Qwen Python: `C:\Users\tech\.aside\runtime\python\runtime\python.exe`
- 원본 Qwen: `D:\models\Qwen3.8-27B` (config의 실제 architecture는 Qwen3_5)
- STT 모델: `models\faster-whisper-large-v3`, Hugging Face revision `edaa852ec7e145841d8ffdb056a99866b5f0a478` 고정 및 파일 해시 검증
- GPU: 사용자 앱이 있는 GPU 0은 건드리지 않고 GPU 1 UUID로 고정한다. Quadro RTX 8000 SM7.5이므로 FP16 연산을 사용한다.
- FFmpeg는 기존 런타임의 실행 파일을 읽기 전용으로 재사용한다.
- 모델 다운로드/패키지 설치는 실행 스크립트에 포함되지 않는다. 환경을 재설치할 때는 상속된 `PIP_PREFIX`를 반드시 확인해야 한다.

초기 설치 중 상속된 `PIP_PREFIX` 때문에 공용 런타임에 STT 패키지가 들어간 문제가 있었다. 추가 패키지 제거와 변경 버전 복원을 수행했고 공용/격리 환경의 `pip check`를 통과했다. 복원 기록은 `runtime-restoration.json`, STT 고정 버전 목록은 `requirements-stt.lock.txt`에 있다. 이 문제를 숨기거나 처음부터 완전히 격리되어 있었다고 간주하지 않는다.

## 파일

- `media_stt.py`: 원본 해시/스트림 메타데이터, PTS 기반 오디오 정렬, RGB 프레임, STT, YouTube 자막 비교, 120초 입력.
- `infer_qwen.py`: A/B/C 원본 모델 추론, 응답 검증, 원본 시간 복원, 클립 경계 병합 및 애매한 경계 재분석.
- `remote_llm/`: 이 PC에 LLM이 없을 때, 다른 컴퓨터의 llama.cpp 서버(IP:포트)에 같은 질문을 보내 같은 형식의 결과를 만든다. 연결 확인 `check_llm.py`, 추론 `infer_remote.py`, 쉬운 안내 `remote_llm/README.md`.
- `postprocess_seams.py`: 추론 원문을 보존하고, 경계 JSON 코드 블록만 동일하게 정규화한 뒤 재병합한다. 평가 영상 추론 전에 별도 프로토콜을 고정하며 모델·정답은 사용하지 않는다.
- `export_review.py`: 원본 프레임 변화·음성 저에너지·STT 단어 중간 절단 진단, 사람 검수용 MP4와 CSV/HTML.
- `evaluate_baseline.py`: 사람 검수 정답만 허용하는 기사 구간/경계/전환 평가.
- `labels.schema.json`: 임시 예측과 검수 라벨 스키마.
- `check_inputs.py`: 타임코드·파일·Qwen 전처리 검사. 모델 가중치는 적재하지 않는다.
- `test_pipeline.py`, `test_evaluate.py`, `test_media_export.py`: 병합/시간/평가 단위 테스트와 실제 FFmpeg 출력 통합 테스트(총 28개).
- `report_results.py`: 실제 파일에서 진행·결과 요약을 집계하며, 진단 수치를 정확도로 바꾸지 않는다.
- `serve_review.py`: 원본 3개와 review 산출물만 제공하는 읽기 전용 localhost 검수 서버. 업로드/외부 접속/자동 시작 없음.
- `build_catalog.py`, `catalog.sqlite`, `PLATFORM_METADATA.md`: 데이터/모델 분리와 재사용용 출처 카탈로그. RAG/학습 시스템 자체를 구현한 것은 아니다.

## 수동 실행 명령

관리자 권한이나 예약 등록은 필요 없다. 같은 실험을 중복 실행하지 않는다.

```powershell
cd D:\data\kbc\v4
.\run_baseline.ps1 -Stage prepare
.\run_baseline.ps1 -Stage stt
.\run_baseline.ps1 -Stage infer
.\run_baseline.ps1 -Stage export
.\run_baseline.ps1 -Stage evaluate
.\run_baseline.ps1 -Stage catalog
```

선택 영상은 `-Asset l8kl_k2YpoY`처럼 지정한다. `-Stage all`은 위 단계들을 수동 호출 시 순서대로 실행할 뿐이며, 예약/자동 재실행은 없다. 추론은 기존 완료 결과를 동일 실험 설정일 때만 재사용한다. `experiment.json` 생성 이후 프롬프트·추론 코드·입력이 달라지면 중단한다. 조건을 바꾼 실험은 별도 run 폴더와 설정이 필요하다.

개발 영상 한 클립 점검:

```powershell
& 'C:\Users\tech\.aside\runtime\python\runtime\python.exe' .\check_inputs.py --asset l8kl_k2YpoY --encode
& 'C:\Users\tech\.aside\runtime\python\runtime\python.exe' .\infer_qwen.py --asset l8kl_k2YpoY --methods C --max-clips 1
.\.venv-stt\Scripts\python.exe .\test_pipeline.py
.\.venv-stt\Scripts\python.exe .\test_evaluate.py
```

## 시간축과 병합

모든 타임코드는 최초 디코딩 원본 영상 프레임을 0초로 한다. 오디오의 원래 시작 오프셋을 기록하고 FFmpeg가 오디오를 이 시간축에 맞춘다. VAD는 faster-whisper 내부에서 원본 WAV 시간으로 되돌린 결과를 사용한다. 원본 방송 전체와 추출 오디오 길이를 비교하지만, 이는 사람이 음성을 듣고 프레임 단위로 확인했다는 뜻이 아니다.

STT는 문장/단어 시간과 원문을 별도로 보존한다. 클립 입력의 상대 시간은 0~클립 길이 안으로 제한하며, 경계를 넘는 단어에는 절단 플래그를 둔다. Qwen 영상 입력은 2초 간격 576×320 RGB 프레임이며, 실제 프레임 PTS를 밀리초 단위 인덱스로 전달한다.

양쪽 continuation 플래그와 유형이 맞으면 병합한다. 애매한 120초 경계는 원본 기준 앞뒤 25초의 해당 모달리티로 다시 판단한다. 해결하지 못한 경계·중복·파싱 실패는 숨기지 않고 검수 경고에 남긴다. 완벽한 병합을 보장하지 않는다.

## 사람 검수와 평가

완료된 C 예측의 검수 화면: `runs\baseline_20261103\review\index.html`.

1. 원본 영상과 음성에서 기사 시작/끝, 앵커→기자 전환, 마무리 멘트를 확인한다.
2. 빠진 기사를 추가하고 잘못 나뉜 기사를 병합한다. `unknown` 유형과 겹침을 해결한다.
3. 화면의 JSON 초안을 수정한다. 관찰 불가능한 전환은 `null`로 유지한다.
4. 모든 병합/구간 경고의 해결 내용을 기록하고 검수자 이름과 직접 검수 확인을 입력한다.
5. 내려받은 `gold_영상ID.json`을 해당 `review` 폴더에 두고 evaluate 단계를 실행한다.

이 화면은 AI 예측을 바탕으로 한 초안이므로 확인 편향의 위험이 있다. 최종 연구 성능은 예측을 보지 않은 별도 검수자의 독립 라벨과 대조하는 것이 좋다.

검수용 MP4에는 단어 절단 완화, 가까운 KBC 기자 마무리 멘트 끝까지의 확장 제안, 양쪽 0.5초의 문맥 여유를 둔다. CSV에는 raw 예측과 실제 검수 영상의 원본 시작/끝을 따로 기록한다. 확정 방송용 컷이나 정확한 최종 정답으로 간주하지 않는다. 프레임 변화/침묵이 곧 기사 경계인 것도 아니다. raw 예측에 대한 A/B/C 평가와 이 검수용 보정 컷은 분리한다.

## 해석 주의

- YouTube 자막과 STT의 차이는 정답 대비 WER가 아니다. 둘 다 오류가 있을 수 있다.
- STT 초기 시도에서 반복 환각을 발견해 실패본을 보존했다. 최종 설정은 VAD, 이전 텍스트 조건 해제, temperature fallback이다. 동일 문구가 과도하게 반복되면 Qwen 입력 생성을 차단한다.
- Qwen 토큰 수/처리 시간/VRAM/출력 건수는 실행 진단이지 정확도 지표가 아니다.
- 사람 정답이 없으면 평가 도구는 blocked 상태를 기록한다. 실패율·방식 간 차이는 기술할 수 있지만 STT 기여도나 LoRA 필요성을 확정하지 않는다.

## 결과 보고와 검수 화면 열기

```powershell
.\.venv-stt\Scripts\python.exe .\report_results.py --verify-source
.\.venv-stt\Scripts\python.exe .\serve_review.py
```

서버가 출력한 `http://127.0.0.1:포트/v4/runs/baseline_20261103/review/index.html`을 연다. 실제 주소는 run 폴더의 `review_server.json`에도 저장된다. 서버는 127.0.0.1에서만 듣고, Ctrl+C로 종료하며, 재부팅 시 자동 실행되지 않는다. 정답 파일은 브라우저에서 내려받아 사용자가 review 폴더로 옮긴다.

`REPORT.md`와 `SUMMARY.json`은 실행 중에도 만들 수 있으므로 완료 건수와 집계 시각을 확인한다. 불완전한 클립 범위는 영상 내보내기를 차단하고, 예측이 바뀐 기존 검수 영상은 조용히 재사용하거나 덮어쓰지 않는다.
