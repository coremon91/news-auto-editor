# 재생목록으로 기사 경계 정답 자동 생성 (1단계)

전체 방송(모닝와이드, 8뉴스)을 **먼저 기사별로 자르고**, 그다음 유튜브 기사 클립과 비교해
맞는지 확인합니다. 클립은 정답이 아니라 "전체 방송의 어디를 자르는지" 보여 주는 참고 자료입니다.
결과는 `kbc.boundary-labels/1` 형식(방송 1개당 파일 1개)이며 `human_verified: false`입니다.
사람 검수본을 대신하지 않습니다.

| 재생목록 | 역할 | program |
|---|---|---|
| [KBC 모닝와이드](https://www.youtube.com/playlist?list=PLksVplp0JSVp7F-n9fBIw6vesQUHETP86) | 아침 방송 전체본 | `morningwide` |
| [KBC 8뉴스](https://www.youtube.com/playlist?list=PLksVplp0JSVqQmizef1xDz6lp6gLtmdDb) | 저녁 방송 전체본 | `8news` |
| [KBC뉴스 기사 클립](https://www.youtube.com/playlist?list=PLksVplp0JSVrcbk1MesDsZoa8RiAIdo3i) | 기사별 클립 (참고용) | `clip` |

같은 기사라도 클립이 **여자 앵커 버전 / 남자 앵커 버전**으로 따로 있을 수 있고, 같은 리포트가
아침·저녁 방송에 모두 나올 수 있습니다. 그래서 클립 하나를 여러 방송에서 찾고, 찾은 곳을 모두 씁니다.

| 파일 | 하는 일 |
|---|---|
| `collect_playlists.py` | yt-dlp로 세 재생목록의 영상 ID·날짜·제목·자막 목록화, 영상·한국어 자막 다운로드 |
| `anchor_faces.py` | YuNet 얼굴 검출 + SFace 임베딩 군집화로 앵커 분류 (여성/남성 이름은 사람이 한 번 지정) |
| `segment_broadcast.py` | **① 자르기**: 앵커 화면이 다시 나오는 곳 = 새 기사 시작. 정확한 화면 전환 프레임으로 맞춤 |
| `match_clips.py` | **② 확인**: 클립 음성을 같은 날짜(±1일) 모든 전체본에서 찾고, 이어서 `verify_cuts.py` 실행 |
| `verify_cuts.py` | ①의 자른 결과를 클립 위치와 비교해 확정·수정·검수 표시, `labels/` 저장 |
| `clip_rules.py` | 유튜브 클립의 앞 무음·끝 무음·끝맺음을 재서 앞뒤 자르기 규칙 만들기 |
| `cut_one_broadcast.py` | 방송 1편을 처음부터 끝까지: 자르기 + 원격 LLM 판단 + 클립과 시작·끝 차이 표 |
| `validate_against_human.py` | 2026-10-28 사람 검수본(15개 기사)과 ①, ② 결과를 각각 비교 |
| `config.example.json` | 재생목록, 경로, 임계값 설정 예시 |

## 실행 환경 (사용자 Windows PC)

클라우드 작업 환경은 YouTube에 접속할 수 없으므로 모든 명령은 PC에서 실행합니다.

1. Python 3.10 이상, FFmpeg(ffmpeg·ffprobe가 PATH에 있거나 config의 `tools`에 경로 지정)
2. 패키지

   ```powershell
   v4 폴더의 install.bat 더블클릭 (= python -m pip install -U -r ..\requirements.txt, faster-whisper 포함)
   ```

   yt-dlp는 YouTube 처리에 JavaScript 런타임이 필요합니다. config의 `download.js_runtimes`가
   `"node"`로 되어 있습니다. Deno를 쓰려면 `"deno"`로 바꾸세요.
3. 얼굴 모델 2개를 OpenCV Zoo에서 받아 `playlist_gold\models\`에 둡니다.
   - `face_detection_yunet_2023mar.onnx` (기존 v4에서 쓰던 YuNet 파일을 복사해도 됩니다)
   - `face_recognition_sface_2021dec.onnx`
4. 설정 파일 만들기

   ```powershell
   Copy-Item config.example.json config.json
   notepad config.json
   ```

   - `data_root`: 영상과 결과를 둘 폴더 (기본 `D:\data\kbc\playlists`)
   - `playlists`: 전체본 2개(`role: broadcast`)와 클립 1개(`role: clip`). **예전 config.json을 쓰고 있다면
     8뉴스 항목이 없으니 config.example.json을 다시 복사**하세요(`data_root`만 옮겨 적으면 됩니다).
   - 로그인이 필요하면 `download.cookies_from_browser`에 `"chrome"`, 또는 `cookies_file`에 cookies.txt 경로

## 실행 순서

```powershell
cd D:\src\news-auto-editor\v4\playlist_gold

# 0) 목록 만들기 (다운로드 없음): catalog.json / catalog.csv
python collect_playlists.py list
#    "dates with both 8news and clips" 와 "... morningwide and clips" 가 각각 나옵니다.

# 0-1) 다운로드. 이미 받은 영상은 다시 받지 않습니다.
#      처음엔 10-28 하나만: 8뉴스 전체본 l8kl_k2YpoY 와 그날 클립
python collect_playlists.py download --limit 3
python collect_playlists.py download

# 1) 앵커 얼굴: 전체본마다 1초 간격 얼굴 검출 → 군집 → 사진 보고 여자/남자 지정
python anchor_faces.py extract
python anchor_faces.py cluster        # faces\anchor_A.jpg, anchor_B.jpg 생성
#   두 사진을 열어 보고 config.json 의 faces.anchor_labels 를 {"A": "female", "B": "male"} 처럼 채움
#   (또는 앵커 사진이 있으면 다음 단계에 --female-ref 여성.jpg --male-ref 남성.jpg 를 붙여도 됩니다)

# 2) ① 전체 방송을 기사별로 자르기 → segments\<전체본ID>.json
python segment_broadcast.py run
python segment_broadcast.py run --videos l8kl_k2YpoY   # 한 방송만

# 3) ② 클립과 비교 → matches\matches.json, labels\<전체본ID>.json, matches\review_queue.csv
python match_clips.py run
python match_clips.py run --dates 2026-10-28           # 특정 날짜만
#   ①을 다시 돌렸으면 오디오 매칭 없이 비교만: python verify_cuts.py

# 4) 10-28 사람 검수본과 비교 → validation\l8kl_k2YpoY.md / .json
python validate_against_human.py
```

`dates with both ... and clips`가 0이면 날짜 인식이 안 된 것입니다. `catalog.csv`의
`broadcast_date`를 확인하고, 틀린 영상은 `date_overrides.csv`(`video_id,broadcast_date`)에 적은 뒤
`python collect_playlists.py scan`을 실행하세요. 날짜는 제목 → release_date → upload_date 순으로 읽습니다.

## ① 자르기 (`segment_broadcast.py`)

뉴스는 "앵커 소개 → 기자 리포트 → 다음 앵커 소개" 순서라서, 리포트 화면 뒤에 앵커가 다시 나오는 곳이
새 기사 시작입니다.

1. `anchor_faces.py extract`가 1초 간격으로 저장한 얼굴을 앵커 군집에 배정해 앵커 화면 구간을 만듭니다.
2. 앞 앵커 구간과 `segment.min_gap_sec`(3초) 넘게 떨어진 앵커 구간 = 기사 시작. 앵커가 바뀌며 바로 이어지면
   `anchor_switch`로 표시하고 나눕니다.
3. 시작점을 FFmpeg로 앞 1초 안의 화면 전환 프레임에 맞춥니다(`refine_cut`). 못 찾으면 `no_cut_found`.
4. 기사 끝 = 다음 기사 시작. 맨 끝 20초 이하 앵커 구간은 클로징으로 빼고, 첫 기사 앞은 오프닝입니다.

검수 표시(`needs_review`)가 붙는 경우: `opening_greeting_possible`(첫 기사에 방송 인사가 들어 있을 수 있음),
`last_end_unverified`(마지막 기사 끝), `short_segment`(25초 미만)와 그 다음 기사(`after_short_segment`),
`anchor_switch`, `no_cut_found`.
이 표시는 ②에서 클립으로 확인되면 지워집니다.

10-28 저장 자료(얼굴 위치·화면 전환)로 시험하면 16개로 잘리고, 사람 정답 15개 중 13개 시작이 1프레임 안에서
맞았습니다. 첫 기사는 방송 인사(약 4.2초)가 들어가 어긋났고, 11번 기사(광융합엑스포)는 중간에 앵커가 다시
나온 917초에서 한 번 더 잘렸습니다. 두 곳 모두 검수 표시가 붙고, 해당 클립이 있으면 ②에서 고쳐집니다.
(실제 PC에서는 SFace 군집으로 앵커를 찾으므로 결과가 다를 수 있습니다.)

## 클립에서 앞뒤 자르는 규칙 배우기 (`clip_rules.py`)

유튜브 클립은 **정답이 아니라 편집 습관의 예시**입니다. 최종 프로그램은 자른 클립을 바로 올리므로
그때는 비교할 클립이 없습니다. 그래서 클립들에서 "앞에 무음이 몇 초 있는지, 끝은 어떻게 끝나는지"를
재서 규칙으로 만들고, 자동 컷은 그 규칙만으로 앞뒤를 다듬습니다.

```powershell
python collect_playlists.py download --roles clip --limit 100   # 클립 100개쯤 받기 (이미 받은 것은 건너뜀)
python clip_rules.py all                                         # 재기 + 규칙 만들기
```

- **엔딩 화면 먼저 빼기**: 완성된 클립은 끝에 모두 같은 화면으로 끝납니다. 클립들의 마지막 15초를 끝에서부터
  서로 맞대서(1초에 10장, 작은 흑백 그림) 공통 화면의 길이를 찾고, 그만큼 빼고 잽니다. 찾은 화면은
  `rules\end_card.mp4`로 저장되고, `cut_one_broadcast.py --mp4`가 우리 클립 끝에 붙입니다.
  (앞쪽 공통 화면은 앵커 화면과 헷갈릴 수 있어 기본으로 찾지 않습니다. config `clip_rules.detect_head_card`)
- 그다음 본문 기준으로(FFmpeg `silencedetect` + `blackdetect`): 앞 무음, 끝 무음, 앞·끝 검은 화면, 끝 20초 안에
  기자 끝인사("KBC 000입니다") 자막이 있는지와 그 뒤 몇 초에 본문이 끝나는지.
- 규칙 = 클립들의 가운데 값. 클립이 5개보다 적으면 규칙을 만들지 않습니다.
- 결과: `<data_root>\rules\clip_rules.md`(쉬운 표), `clip_rules.json`(프로그램용), `clip_measurements.json`(클립별 값).
- `cut_one_broadcast.py`는 `clip_rules.json`이 있으면 기사마다 **첫 소리 − 앞 무음**에서 시작하고
  **마지막 소리 + 끝 무음**에서 끝냅니다. 컷 위치에서 말이 끊기지 않고 이어지면 그쪽은 그대로 둡니다
  (0.15초보다 짧은 틈은 말 사이 숨으로 봄). 끄려면 `--no-rules`.
- 무음 기준은 config.json에 `"clip_rules": {"silence_db": -45}`처럼 바꿀 수 있습니다.

## 한 방송 끝까지 시험 (`cut_one_broadcast.py`)

8뉴스 1편을 골라 **내려받기 → 앵커 얼굴 → 자르기 후보 → 자막 → 원격 LLM 판단 → 클립 비교**를
명령 하나로 합니다. 재생목록 전체를 받지 않고 그 방송과 같은 날짜 클립만 받습니다.

```powershell
python cut_one_broadcast.py                      # 클립이 3개 이상 있는 가장 최근 8뉴스를 자동 선택
python cut_one_broadcast.py --video l8kl_k2YpoY  # 방송 직접 지정
python cut_one_broadcast.py --mp4                # 기사별 MP4도 만들기
python cut_one_broadcast.py --no-llm             # LLM 없이 얼굴 규칙만
python cut_one_broadcast.py --profile nemotron   # 다른 LLM 프로필
```

- LLM 서버 주소·KEY는 `..\remote_llm\.env`를 그대로 씁니다 (`check_llm.py`가 통과하면 준비 끝).
- LLM은 얼굴 규칙이 만든 후보 지점마다 앞뒤 45초 자막과 신호(앞뒤 앵커, 바로 앞 기자 클로징
  "KBC 000입니다", 앵커 연결 말, 끝인사)를 받아 `new_item` / `same_item` / `closing`을 고르고 기사 제목과
  검색용 핵심어를 붙입니다. 컷 시각 자체는 화면 전환 프레임을 그대로 씁니다. 답이 깨지면 얼굴 규칙대로 둡니다.
- 자막: 유튜브 한국어 자막(.vtt)을 먼저 쓰고, 없으면 `faster-whisper`가 설치돼 있을 때 그것으로 만듭니다.
- 온에어 전체 파일에서 광주뉴스만 자를 때는 자막으로 **광주뉴스 처음·끝을 먼저** 찾고(`local_section.py`), 앵커와 자르기 후보는 그 안에서만 고릅니다.
- 첫 인사는 **앵커 얼굴이 처음 나온 자리**를 먼저 보고 찾습니다(`greeting.py`). 자막은 인사가 어디서 끝나는지 정할 때 쓰고, 두 줄로 나뉘거나 프로그램 이름을 잘못 들어도 끝까지 뺍니다. 인사가 자막에 아예 없으면 빼지 않고 ★확인으로 남깁니다.
  끝은 마지막 광주 기사 뒤에서 찾습니다: 영상뉴스(말 없는 음악 12초 이상, 평일)와 광고(주말·휴일) 중 먼저 나온 곳. 날짜로 자리를 정하지는 않고, 쉬는 날이 아닌데 광고에서 끝나면 ★확인만 붙입니다. 설·추석·대체공휴일은 `understand.holidays`에 날짜를 적으면 ★가 붙지 않습니다.
- 앵커 얼굴은 이 방송 안에서 **같은 자리에 여러 번 돌아온** 얼굴 **한 명**입니다 (3번 넘게 돌아온 사람이 없으면 가장 많이 나온 얼굴). 방송 하나에는 앵커가 한 명만 나오고,
  여자/남자 앵커는 방송마다 번갈아 나옵니다(`faces.anchors_per_broadcast`, 기본 1). 그래서 기자·손님 얼굴은 앵커가 되지 않습니다.
  얼굴 모델 파일이 없으면 OpenCV Zoo에서 자동으로 받습니다.
- 결과 `<data_root>\one_test\<방송ID>\`: `report.md`(기사별 시작·끝 차이 표, "얼굴 규칙만"과 "얼굴 + LLM" 요약),
  `report.csv`, `items.json`(최종 기사, 제목, 핵심어), `llm_qwen\`(후보별 질문 답), `anchor_A.jpg`(이 방송의 앵커),
  `matches.json`, `mp4\`.
- 차이 = 우리 컷 − 클립(초). 시작은 앵커 소개까지 같은 클립만 비교하고, 다른 앵커 버전 클립은 본문 위치만 봅니다.
- 이미 끝난 단계는 건너뜁니다. 단계를 다시 하려면 결과 폴더의 해당 파일(`transcript.json`, `segments_faces.json`,
  `llm_*\`, `matches.json`)을 지우세요.

## 2단계: 내용 이해로 자르기 (`understand_cut.py`)

1단계(얼굴·무음·엔딩 화면)는 "끊을 수 있는 자리 후보"만 넉넉하게 찾고, "여기부터 저기까지가 한 기사"는
2단계가 **내용을 읽고** 정합니다. LLM은 영상을 통째로 못 보니까, 방송을 LLM이 읽을 수 있는 **시간표 글**로 바꿔 줍니다.

```powershell
python understand_cut.py run --video SpML_ALR200          # 방송 한 편 (1~5단계는 cut_one_broadcast.py 와 같은 것을 재사용)
python understand_cut.py run --video SpML_ALR200 --mp4    # 기사별 MP4까지 (공통 엔딩 화면 포함)
python understand_cut.py run --no-vision                  # 화면 설명 없이 빠르게 (말 + 앵커 얼굴만)
python understand_cut.py learn --limit 5                  # 클립 있는 방송 5편에서 사례만 모으기 (= 학습, LLM 판단 없음)
python understand_cut.py filler-add --video SpML_ALR200 --start 612 --end 627 --name 날씨예고
python understand_cut.py cases                            # 사례집에 모인 사례 수
```

| 단계 | 하는 일 |
|---|---|
| 6 후보 | 앵커 얼굴이 다시 나온 곳 + 1.2초 이상 무음 끝 + 기자 끝인사("KBC 000입니다") 뒤 + 알려진 필러·말 없는 구간 앞뒤. 4초 안의 후보는 하나로 |
| 7 화면 설명 | 3초마다 화면을 찍어 8장씩 Nemotron VL(`--vision-profile`, 기본 `nemotron`)에 보내 "앵커 스튜디오 / 기자 현장 / 인터뷰 / 예고·로고 …" + 화면 자막 글 |
| 8 시간표 글 | 말(자막) + 화면 설명 + 앵커 얼굴 + 필러 + "말 없이 소리만" + 무음을 시각 순서로 → `timeline.txt` |
| 9 LLM 판단 | 후보 사이 구간마다 `new_item` / `same_item` / `filler` / `skip` + 확신(0~1) + 제목 + 예외 이름. 사례집에서 비슷한 사례 4개(새 기사·같은 기사 한 개씩은 꼭, 예외 사례 최대 2개)를 같이 보여 줍니다 |
| 10 묶기 | 같은 기사는 앞 기사에 붙이고, 필러 뒤에 같은 기사가 이어지면 필러도 그 기사 안에, 기사 사이 필러와 `skip`은 뺍니다. 그다음 `clip_rules.json` 규칙(앞 무음, 끝 무음)으로 앞뒤를 코드가 정확히 맞춥니다 |
| 11 참고 비교 | 화면 자막(`caption_ocr.py`, EasyOCR)과 앵커 원고(`--script 원고.txt`, 기사 사이 `@@@@@@`)를 음성 글자와 비교 → `captions.csv`, `script.csv`, `review.csv` 의 "화면 제목/자막 비교/원고 비교" 칸, `report.md`. 참고만 하고 자르는 자리·음성 글자는 안 바꿈. `--no-ocr` 로 끔. easyocr 이 없으면 건너뜀 |
| 11 사람 확인 | 확신 0.6 미만은 `review.csv` 에 ★. "고친판단" 칸에 `새기사/같은기사/필러/빼기` 를 적고 다시 돌리면 LLM 답 대신 그대로 쓰고, 사례집에 `review` 사례로 저장 |
| 12 학습용 | 그날 유튜브 클립이 있으면 1단계와 2단계 각각 클립과 몇 초 차이 나는지 비교하고, 클립 위치로 정답을 아는 구간을 사례집에 넣습니다 (예외 이름표 자동: 앵커 소개 없이 시작 / 기사 중간 필러 / 기사 중간 앵커 화면) |

- **배우는 방법**: 사례집이 비어 있으면 LLM은 예시 없이 판단해서 1단계와 거의 같게 나오기 쉽습니다. 먼저 `learn` 으로
  클립이 있는 다른 방송에서 사례를 모으세요. 같은 방송에서 모은 사례는 그 방송을 자를 때 쓰지 않으므로, 한 방송만
  여러 번 돌리면 "안 배우는 것처럼" 보입니다. `report.md` 의 "1단계와 달라진 곳"과 로그의 "다른 방송 사례 ○개"로 확인합니다.
- 실제 사용(정답 클립 없음)에서는 12단계가 없습니다. 클립은 사례와 앞뒤 규칙을 배우는 데만 씁니다.
- 같은 방송에서 뽑은 사례는 그 방송을 자를 때 예시로 쓰지 않습니다 (정답을 미리 보는 셈이라서).
- 필러: 1초마다 화면 지문(64점)을 만들어 두고, 등록한 필러와 평균 10점 이하로 다르면 같은 필러로 봅니다.
  검은 화면처럼 거의 안 바뀌는 구간은 등록을 거절합니다.
- 결과 `<data_root>\one_test\<방송ID>\understand\`: `report.md`, `review.csv`, `items.json`, `timeline.txt`,
  `timeline.json`, `vision_*.json`(화면 설명 캐시), `llm_*\`(구간별 질문·답), `mp4\`.
  사례집 `<data_root>\cases\cases.jsonl`, 필러 `<data_root>\fillers\*.json`.
- 설정은 `config.json` 의 `"understand": {...}` 로 바꿉니다 (기본값은 `understand_cut.py` 의 `DEFAULTS`).

## ② 클립과 비교 (`match_clips.py` → `verify_cuts.py`)

클립 음성을 같은 날짜(±1일) **모든** 전체본에서 찾습니다. 찾은 위치마다:

- `intro_matched: true`: 클립 앞부분(앵커 소개)까지 이 방송과 같음 → 시작점을 정확히 확인할 수 있음
- `intro_matched: false`: 다른 앵커 버전이라 소개는 다르고 리포트만 같음 → 리포트가 이 기사 안에 있는지만 확인
- `outro_matched`: 클립 끝까지 같은지 → 끝점 확인

그다음 ①의 결과에 규칙을 적용합니다.

1. **합치기**: 클립 하나의 리포트 한가운데에 ① 자른 점이 있으면 그 점은 잘못 자른 것이라 지웁니다(`merged_by_clip`).
2. **나누기**: ① 기사 하나에 서로 다른 기사 클립이 둘 들어 있으면, 같은 소개 클립의 시작에서 나눕니다(`split_by_clip`).
   나눌 수 없으면 `multiple_articles_in_segment`로 검수 대상.
3. **확인**: 같은 소개 클립과 시작이 0.5초, 끝이 1초 안이면 `confirmed`. 첫 기사는 클립이 방송 인사를 빼고
   시작하면 클립 시작으로 옮기고(`start_from_clip`), 마지막 기사는 클립 끝으로 맞춥니다(`end_from_clip`).

`clip_check` 값: `confirmed`(시작·끝 모두 확인), `partly_confirmed`(일부만), `no_clip`(클립 없음, ① 결과 그대로),
`conflict`(클립과 어긋남 → 항상 검수 대상). 클립이 없는 기사를 모두 검수 대상으로 하려면
`verify.review_unverified`를 `true`로 바꾸세요.

## 결과 파일

`data_root` 아래:

- `catalog.json`, `catalog.csv`: 영상 ID, 역할, program, 방송일, 제목, 길이, 자막 언어, 내려받은 파일
- `media\broadcast\`, `media\clip\`: 영상(`<ID>.mp4`), 자막(`.vtt`), `.info.json`
- `faces\`: 얼굴 검출(`<ID>.npz`), 앵커 군집(`anchors.json`, `anchor_A.jpg` …)
- `segments\<전체본ID>.json`: ① 자른 결과 (`kbc.auto-segments/1`)
- `matches\matches.json`: 클립마다 찾아 본 모든 전체본, 위치, 점수, 소개/끝 일치 여부
- `matches\review_queue.csv`: 사람이 봐야 하는 기사(`kind=article`)와 어디서도 못 찾은 클립(`kind=clip`)
- `labels\<전체본ID>.json`: 2단계 데이터셋 입력 (`kbc.boundary-labels/1`, `label_method: anchor_cut_then_clip_check`)
- `validation\l8kl_k2YpoY.md`: 검수본 비교표 (①만, ①+② 두 단계)

시각은 전체본의 첫 영상 프레임을 0초로 하는 초 단위이고(오디오 시작 오프셋 보정),
프레임 번호는 `round(초 × 29.97)`입니다. 기존 v4 시간축과 같습니다.

## 오디오 매칭과 신뢰도

1. 16 kHz 모노 음성에서 20 ms 간격 32개 대역 로그 에너지를 만듭니다(전체본은 `cache\features`에 저장).
2. 클립의 앞·가운데·뒤 8초를 전체본 전체와 정규화 상호상관으로 비교해 위치를 찾습니다.
3. 원 파형으로 위치를 샘플 단위까지 다듬습니다.
4. 그 위치에서 클립을 1초씩 나눠 전체본과 맞는지 봅니다(`coverage`).

`confidence = coverage × min(1, distinctiveness / 0.5)`. 신뢰도 `match.accept_confidence`(0.5) 이상,
`min_distinctiveness` 이상, `anchors_disagree`(클립 조각이 방송의 서로 다른 곳에 맞음)와 `out_of_bounds`가
없을 때만 그 위치를 비교에 씁니다. 앞이 안 맞는 것(`head_unmatched`)은 다른 앵커 버전일 수 있으므로 오류가
아닙니다. 임계값은 합성 음성으로 정했습니다. 10-28 비교 결과를 보고 config의 값을 조정하세요.

## 한계

- 앵커가 아닌 사람(대담 손님 등)이 앵커 군집에 섞이면 잘못 자를 수 있습니다. `anchor_A.jpg`/`anchor_B.jpg`를 꼭 보세요.
  모닝와이드 진행자가 8뉴스와 다르면 `faces.anchor_count`를 늘려 `cluster`를 다시 돌리세요.
- 앵커 화면 없이 바로 이어지는 단신(앵커 목소리만 나오는 화면)은 ①에서 앞 기사와 합쳐집니다. 그 기사의 클립이
  있으면 ②에서 나뉘고, 없으면 그대로 남습니다.
- 여성/남성 이름은 사람이 군집 사진을 보고 한 번 정해야 합니다. 임베딩만으로 성별을 정하지 않습니다.
- 10-28 검수본은 모델 보조 후 사람이 확정한 편집본이므로, 비교 결과는 독립 정확도가 아니라 확정 편집과의 일치도입니다.

## 테스트 (YouTube·모델 없이)

```powershell
python -m pip install pytest
python -m pytest -q
```

합성 음성을 AAC로 인코딩해 매칭 위치(±0.05초), 다른 앵커 소개가 붙은 클립, 아침·저녁 방송 양쪽에서 찾기,
무관한 클립 거부, ① 앵커 구간 → 기사 나누기, FFmpeg 화면 전환 프레임 찾기, ② 합치기·나누기·인사 제거,
실제 10-28 저장 자료로 ①과 ②를 돌려 사람 검수본과 비교, 앵커 군집을 확인합니다.
