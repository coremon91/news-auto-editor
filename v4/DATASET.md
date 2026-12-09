# 학습용 데이터셋 구축 (계획 2단계)

`kbc_dataset/`는 기사 경계 정답을 로컬 LoRA 학습용 JSONL로 바꾸고, 방송일 단위 분할과 데이터셋 버전을 고정한다. 모델 가중치·원본 영상·v2/v3 자산은 읽거나 쓰지 않는다.

## 입력
방송 1개마다 아래 파일을 `inputs.json`에 적는다 (경로는 inputs.json 기준 상대경로 가능).

| 키 | 파일 | 비고 |
|---|---|---|
| `label` | `kbc.boundary-labels/1` (1단계 자동 정답, 사람 검수 저장본) 또는 `kbc.human_annotations.v1` (검수 UI 최종본, 예: records/2026-10-28/final/human_review_simple.json) | 필수 |
| `signals` | v4 `signals.json` (장면 전환, YuNet 얼굴 위치, 영상 ID·날짜·URL·sha256) | 필수 |
| `stt` | `stt_aligned.json` 등 `kbc.stt/1` Whisper 전사 | 필수 |
| `anchors` | `kbc.anchor-faces/1` 여성/남성 앵커 얼굴 분류 (1단계 산출) | 선택. 없으면 앵커는 null |

```json
{"broadcasts": [
  {"label": "labels/l8kl_k2YpoY.json", "signals": "runs/x/signals.json",
   "stt": "runs/x/stt_aligned.json", "anchors": "anchors/l8kl_k2YpoY.json"}
]}
```

`needs_review: true` 기사가 하나라도 있는 방송은 학습에서 빠지고 manifest의 `excluded`에 이유가 남는다. 같은 원본(sha256)에 자동 정답과 사람 검수본이 함께 있으면 사람 검수본을 쓰고 자동 정답은 `superseded`로 기록한다.

## 실행 (Windows PC, v4 폴더에서)
```powershell
python -m kbc_dataset.build --inputs inputs.json --splits splits\broadcast_splits.json --out datasets
```
- `--pin DATE=train|val|test`: 아직 배정되지 않은 방송일만 지정할 수 있다. 지정하지 않으면 seed 해시로 배정(기본 val 10%, test 10%).
- `--window-sec 360 --stride-sec 240`(기본): 6분 창을 4분 간격으로 겹쳐 자른다. `--whole-broadcast`는 방송 1개를 레코드 1개로 만든다.

## 분할 규칙 (splits/broadcast_splits.json)
- 단위는 방송일이다. 같은 날짜의 모든 영상은 같은 분할에 들어간다.
- 2026-10-28 사람 검수 방송은 검증(val)으로 고정되어 있다 (2026-12-09 결정). 이미 본 영상이라 평가(test)로 쓰지 않는다.
- 파일은 추가만 된다. 한 번 배정된 날짜는 바뀌지 않으므로 평가(test) 방송이 나중에 학습으로 옮겨갈 수 없다. 이 파일은 Git에 커밋해 고정한다.
- 빌드 때마다 누수 검사: 학습·검증 방송이 평가 방송과 날짜, 원본 sha256, 전체본·기사 클립 영상 ID 중 하나라도 공유하면 실패한다.
- `retrieval_pool.json`은 과거 사례 검색에 넣어도 되는 방송 목록이다. train만 들어가고 val/test는 빠진다. 추론 대상 방송이 있으면 `splits.retrieval_pool(doc, labels, target=...)`으로 같은 날짜·원본도 뺀다.

## 출력 (datasets/<version>/)
- `train.jsonl`, `val.jsonl`, `test.jsonl`: 한 줄에 `{"id", "messages":[system, user, assistant], "metadata"}`. `messages`는 Qwen과 Nemotron 모두 `tokenizer.apply_chat_template`로 바로 쓰는 role/content 형식이고, assistant 답은 `{"articles":[{title,start_sec,end_sec,anchor,starts_before_window,ends_after_window}]}` JSON이다. `metadata`는 모델 입력에 넣지 않는다.
- `manifest.json`: 방송별 원본 URL·영상 ID·원본 sha256·정답/근거 파일 sha256·분할, 파일별 sha256, 빌더 코드 해시, 프롬프트 버전, git 커밋.
- version id(`kbcds-…`)는 내용 해시에서 나온다. 입력이 같으면 같은 버전이 되고, 이미 있는 버전 폴더는 다시 쓰지 않는다(파일이 바뀌었으면 오류). JSONL은 전사문을 담고 있어 Git에서 제외되고 manifest만 커밋할 수 있다.

## 검수 UI 수정 내역 자동 저장
```powershell
python refine_review_simple.py --run-dir RUN
python serve_feedback.py --run-dir RUN          # http://127.0.0.1:8765/review_simple.html
```
- 경계·제목·메모·상태 변경, AI 제안 적용, 최종 제출이 `kbc.review-event/1` 이벤트로 `feedback/<원본sha256>/events.jsonl`에 추가된다. 덮어쓰지 않고, 같은 이벤트 재전송은 한 번만 기록된다.
- 브라우저는 이벤트를 localStorage 대기열에 먼저 넣고, 서버가 확인한 것만 지운다. 화면에는 "디스크 저장 완료"와 "디스크 미저장 · 대기 n건"이 구별되어 표시된다. 서버 없이 파일로 열면 "자동 저장 꺼짐"으로 표시되고 기존처럼 다운로드로 보관한다.
- 최종 사람 검수본은 `feedback/<sha>/finals/`에 원본 그대로, `feedback/<sha>/labels/`에 `kbc.boundary-labels/1`(label_source=human_review)로 저장된다. 이 label 파일을 inputs.json에 그대로 넣으면 된다. 초안과 이벤트는 학습 정답으로 쓰지 않는다.

## 테스트
```powershell
python -B -m unittest test_kbc_dataset -v
```
records/2026-10-28 기록(읽기 전용)과 임시 폴더의 가짜 방송으로 실행한다. 영상, GPU, 네트워크가 필요 없다. node가 있으면 검수 화면 스크립트의 전송·재전송도 검사한다.
