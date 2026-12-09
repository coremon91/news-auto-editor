# 재생목록으로 기사 경계 정답 자동 생성 (1단계)

방송 전체본 재생목록과 기사별 클립 재생목록을 내려받고, 클립 음성을 같은 날짜 전체본에서 찾아
기사별 시작·끝 시각을 자동으로 만듭니다. 앵커 얼굴은 여성·남성 2명으로 나눠 기사마다
처음 등장하는 앵커를 붙입니다. 결과는 `kbc.boundary-labels/1` 형식(방송 1개당 파일 1개)이며
`human_verified: false`입니다. 사람 검수본을 대신하지 않습니다.

| 파일 | 하는 일 |
|---|---|
| `collect_playlists.py` | yt-dlp로 두 재생목록의 영상 ID·날짜·제목·자막 목록화, 영상·한국어 자막 다운로드 |
| `match_clips.py` | 클립 음성 → 같은 날짜 전체본 오디오 매칭, 기사별 시작·끝·신뢰도, 검수 대상 표시 |
| `anchor_faces.py` | YuNet 얼굴 검출 + SFace 임베딩 군집화로 앵커 2명 분류, 기사별 앵커 기록 |
| `validate_against_human.py` | 2026-10-28 사람 검수본(15개 기사)과 비교 |
| `config.example.json` | 재생목록 역할, 경로, 임계값 설정 예시 |

## 실행 환경 (사용자 Windows PC)

클라우드 작업 환경은 YouTube에 접속할 수 없으므로 모든 명령은 PC에서 실행합니다.

1. Python 3.10 이상, FFmpeg(ffmpeg·ffprobe가 PATH에 있거나 config의 `tools`에 경로 지정)
2. 패키지 (기존 `.venv-stt`를 써도 되고 새 가상환경을 만들어도 됩니다)

   ```powershell
   cd D:\data\kbc\v4\playlist_gold
   python -m pip install -U "yt-dlp[default]" numpy opencv-python-headless
   ```

   yt-dlp는 YouTube 처리에 JavaScript 런타임이 필요합니다. 기존 다운로드 스크립트처럼 Node.js를
   쓰도록 config의 `download.js_runtimes`가 `"node"`로 되어 있습니다. Deno를 쓰려면 `"deno"`로 바꾸세요.
3. 얼굴 모델 2개를 OpenCV Zoo에서 받아 `playlist_gold\models\`에 둡니다.
   - `face_detection_yunet_2023mar.onnx` (기존 v4에서 쓰던 YuNet 파일을 복사해도 됩니다)
   - `face_recognition_sface_2021dec.onnx`
4. 설정 파일 만들기

   ```powershell
   Copy-Item config.example.json config.json
   notepad config.json
   ```

   - `data_root`: 영상과 결과를 둘 폴더 (기본 `D:\data\kbc\playlists`)
   - `playlists[].role`: `broadcast`(방송 전체본) 또는 `clip`(기사별 클립). 현재는 목록 A=전체본,
     목록 B=클립이라는 **가정**입니다. 반대로 확인되면 두 값만 바꾸고 `scan`부터 다시 실행하면 됩니다.
   - 로그인이 필요하면 `download.cookies_from_browser`에 `"chrome"`, 또는 `cookies_file`에 cookies.txt 경로

## 실행 순서

```powershell
cd D:\data\kbc\v4\playlist_gold

# 1) 목록만 만들기 (다운로드 없음): catalog.json / catalog.csv
python collect_playlists.py list

# 2) 다운로드. 처음에는 --limit 3 으로 시험해 보세요. 받은 영상은 다시 받지 않습니다.
python collect_playlists.py download --limit 3
python collect_playlists.py download

# 3) 오디오 매칭 → matches\matches.json, matches\review_queue.csv, labels\<전체본ID>.json
python match_clips.py run
python match_clips.py run --dates 2026-10-28      # 특정 날짜만

# 4) 앵커 얼굴 분류
python anchor_faces.py extract                    # 전체본마다 1초 간격 얼굴 검출·임베딩
python anchor_faces.py cluster                    # faces\anchor_A.jpg, anchor_B.jpg 생성
#   두 사진을 열어 보고 config.json 의 faces.anchor_labels 를 {"A": "female", "B": "male"} 처럼 채움
#   (또는 앵커 사진이 있으면: --female-ref 여성.jpg --male-ref 남성.jpg)
python anchor_faces.py assign                     # labels\*.json 의 articles[].anchor 채움

# 5) 10-28 사람 검수본과 비교 → validation\l8kl_k2YpoY.md / .json
python validate_against_human.py
```

목록 단계에서 `dates with both broadcast and clips`가 0이면 날짜 인식이 안 된 것입니다.
`catalog.csv`의 `broadcast_date`를 확인하고, 틀린 영상은 `date_overrides.csv`
(`video_id,broadcast_date`)에 적은 뒤 `python collect_playlists.py scan`을 실행하세요.
날짜는 제목 → release_date → upload_date 순으로 읽습니다(`date.sources`).

## 결과 파일

`data_root` 아래:

- `catalog.json`, `catalog.csv`: 영상 ID, 역할, 방송일과 그 출처, 제목, 길이, 자막 언어, 내려받은 파일
- `media\broadcast\`, `media\clip\`: 영상(`<ID>.mp4`), 자막(`.vtt`), `.info.json`
- `matches\matches.json`: 클립마다 고른 전체본, 위치, 점수, 플래그
- `matches\review_queue.csv`: 사람이 봐야 하는 클립만
- `labels\<전체본ID>.json`: 2단계 데이터셋 입력 (`kbc.boundary-labels/1`)
- `faces\<전체본ID>.anchor_faces.json`: 얼굴별 앵커 분류와 앵커 화면 구간 (`kbc.anchor-faces/1`)
- `validation\l8kl_k2YpoY.md`: 검수본 비교표

시각은 전체본의 첫 영상 프레임을 0초로 하는 초 단위이고(오디오 시작 오프셋 보정),
프레임 번호는 `round(초 × 29.97)`입니다. 기존 v4 시간축과 같습니다.

## 오디오 매칭과 신뢰도

1. 16 kHz 모노 음성에서 20 ms 간격 32개 대역 로그 에너지를 만듭니다(전체본은 `cache\features`에 저장).
2. 클립의 앞·가운데·뒤 8초를 전체본 전체와 정규화 상호상관으로 비교해 위치를 찾습니다.
3. 원 파형으로 앞부분 위치를 샘플 단위까지 다듬습니다.
4. 그 위치에서 클립을 1초씩 나눠 전체본과 맞는지 봅니다(`coverage`).

`confidence = coverage × min(1, distinctiveness / 0.5)` 이고 앞·가운데·뒤 위치가 서로 다르면 절반으로 줄입니다.
아래 중 하나면 `needs_review: true`가 되어 검수 대상에 올라갑니다.

- 신뢰도 < `match.review_confidence`(0.6), 또는 두 번째 후보와 차이가 작음(`min_distinctiveness`)
- `anchors_disagree`: 클립 앞·가운데·뒤가 전체본의 서로 다른 곳에 맞음(편집으로 이어 붙인 클립)
- `head_unmatched` / `tail_unmatched`: 클립 앞이나 뒤에 전체본에 없는 소리(타이틀, 다른 멘트)
- `overlap` / `duplicate`: 같은 방송에서 다른 클립과 구간이 겹침
- `out_of_bounds`, 같은 날짜 전체본 없음(`no_broadcast_for_date`), 날짜 없음(`no_date`), 미다운로드

임계값은 합성 음성 테스트로만 정했습니다. 10-28 비교 결과를 보고 `config.json`의 `match` 값을 조정하세요.

## 한계

- 재생목록 역할과 "같은 날짜 전체본이 있는지"는 아직 확인되지 않았습니다. `list` 결과의
  `dates with both broadcast and clips`로 먼저 확인하세요.
- 유튜브 클립이 방송 인사나 다음 기사 소개를 포함하거나 빼면, 그 차이가 그대로 경계 차이로 나옵니다.
  10-28 검수본의 첫 기사는 방송 인사를 빼고 59초에서 시작합니다.
- 여성/남성 이름은 사람이 군집 사진을 보고 한 번 정해야 합니다. 임베딩만으로 성별을 정하지 않습니다.
- 10-28 검수본은 모델 보조 후 사람이 확정한 편집본이므로, 비교 결과는 독립 정확도가 아니라 확정 편집과의 일치도입니다.

## 테스트 (YouTube·모델 없이)

```powershell
python -m pip install pytest
python -m pytest -q
```

합성 음성을 AAC로 인코딩해 매칭 위치(±0.05초), 무관한 클립 거부, 앞에 타이틀이 붙은 클립 표시,
재생목록 역할 바꾸기, 날짜 인식, 실제 10-28 검수본 비교, 앵커 군집·할당을 확인합니다.
