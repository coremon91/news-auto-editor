# 자체 검색 DB (계획 5단계)

처리한 방송과 기사를 로컬 SQLite 한 파일에 쌓고, `사건 사고`, `광주시장` 같은 키워드로 기사 영상을 찾는다.

- 코드: `search_db.py`(DB·검색·CLI), `search_text.py`(한국어 분석), `search_tagger.py`(LLM 태깅 인터페이스)
- 테스트: `python -m pytest v4/test_search_db.py` (LLM 대신 목 태거 사용, 네트워크·GPU 불필요)
- DB 파일(`*.sqlite`)은 Git에 넣지 않는다.
- 지원 Python: **3.8 이상** (3.8, 3.9, 3.13에서 테스트). 표준 라이브러리 `sqlite3`에 FTS5가 들어 있어야 하며, python.org Windows 배포본에는 기본 포함이다.

## 저장 항목

| 표 | 내용 |
|---|---|
| broadcasts | 영상 ID, URL, 방송일, 방송 제목, split(train/validation/dev/eval …), 원본 SHA-256, 길이 |
| articles | 기사 ID, 제목, 시작·끝 초, 전사문, 담당 앵커(female/male), 클립 경로, 검수 상태, 요약, 태거 이름·시각 |
| tags | 분류(category), 인물(person), 직함(title), 지명(place), 기관(organization), 핵심어(keyword) |
| articles_fts | FTS5 색인: 형태소 토큰 + 한글 2-gram |

분류 태그 목록은 `search_tagger.CATEGORIES`에 고정되어 있다 (사건사고, 정치, 경제, 사회, 날씨, 교육, 문화, 스포츠, 건강의료, 환경, 교통, 지역행정, 국제, 기타).

## 검색 방식

1. 검색어를 띄어쓰기로 나누고, 단어마다 **태그 일치 또는 본문 일치**가 있어야 한다(AND).
2. 띄어 쓴 검색어를 붙인 형태가 태그와 같으면 그것만으로 찾는다. `사건 사고` → 태그 `사건사고`. 그래서 본문에 없는 분류어로도 찾힌다.
3. 본문 일치는 형태소(kiwipiepy가 설치되어 있으면 Kiwi, 없으면 조사 제거 간이 분석) 또는 2-gram으로 본다. `광주 시장`처럼 띄어 써도 `광주시장`이 찾힌다.
4. 점수: 분류 태그 정확 일치 > 인물·직함·지명 태그 정확 일치 > 본문(BM25) > 태그 부분 일치. 같은 점수면 최근 방송이 먼저.

결과에는 분류, 기사 제목, 방송일, 구간 시각, 앵커, 영상 ID·방송 제목·시각 포함 링크, 요약, 키워드, 클립 경로, 일치 근거가 나온다.

## 평가용 방송 제외 (누수 방지)

- `--for-training`: split이 `eval`/`test`/`held_out`인 방송을 결과에서 뺀다. **학습 데이터 구성과 과거 사례 검색은 항상 이 옵션으로 부른다.**
- `--exclude-video`, `--exclude-date`: 현재 편집 대상 방송이나 같은 방송일을 뺀다. (Python API는 `exclude_sha256`도 지원)
- `set-split <영상ID> eval`로 평가용 지정을 바꿀 수 있다.

## 사용법 (PC)

```powershell
pip install kiwipiepy   # 선택: 형태소 분석 품질 향상. 바꾸면 다음 실행 때 자동 재색인
cd D:\data\kbc\v4

# 1) 적재: 검수 확정본 기록 폴더 또는 kbc.search-ingest/1 JSON
python search_db.py ingest-record records\2026-10-28 --split dev --title "KBC 뉴스" --anchors anchors.csv
python search_db.py ingest-json broadcast_2026-11-02.json

# 2) 태깅: OpenAI 호환 로컬 서버(Ollama, llama.cpp, vLLM, LM Studio)
python search_db.py tag --model qwen3:14b --base-url http://localhost:11434/v1
python search_db.py tag --model nemotron --base-url http://localhost:8000/v1 --retag

# 3) 검색
python search_db.py search 사건 사고
python search_db.py search 광주시장 --from 2026-10-01 --category 정치
python search_db.py search 광주시장 --for-training --json
python search_db.py stats
```

`anchors.csv`는 `article_id,anchor` 두 열이고 anchor는 `female`/`male`이다. 얼굴 분류(1단계)가 연결되면 그 결과를 이 형식이나 적재 JSON의 `anchor` 필드로 넣는다.

### 적재 JSON 형식 (`kbc.search-ingest/1`)

```json
{
  "schema_version": "kbc.search-ingest/1",
  "broadcast": {"video_id": "l8kl_k2YpoY", "url": "https://www.youtube.com/watch?v=l8kl_k2YpoY",
                "broadcast_date": "2026-10-28", "title": "KBC 뉴스", "split": "dev",
                "source_sha256": "…", "duration_sec": 1116.4},
  "articles": [{"article_id": "article_01", "title": "…", "start_sec": 59.226, "end_sec": 210.343,
                "transcript": "…", "anchor": "female", "clip_path": "D:\\…\\article_01.mp4",
                "review_status": "reviewed"}]
}
```

같은 영상을 다시 적재하면 메타데이터를 갱신하고, 제목·전사문이 바뀐 기사만 태그를 지워 재태깅 대상으로 만든다. 새 적재본에 없는 기사는 지운다.

## 태거 교체

`search_tagger.Tagger`는 `name` 속성과 `tag(ArticleText) -> TagResult`만 요구한다. 모델 응답은 `parse_tag_response`가 `<think>` 블록과 코드 펜스를 걷어내고, 목록 밖 분류는 버린다(없으면 `기타`). 태깅에 실패한 기사는 건너뛰고 실패 목록으로 보고하며 다음 실행 때 다시 시도한다.

## 아직 하지 않은 것

- 임베딩 의미 검색, 문장 질문을 LLM이 검색어로 바꾸는 단계
- 검수 UI 안의 검색 화면 (지금은 CLI와 `--json` 출력)
- 실제 Qwen·Nemotron 태깅 품질 비교 (PC에서 실행 필요)
