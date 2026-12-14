# 추가 도구 버튼 넣는 법

이 폴더에 JSON 파일을 하나 넣으면 화면의 **2. 준비와 자르기** 칸에 버튼이 저절로 생깁니다.
`gui/app.py` 나 `index.html` 은 고치지 않아도 됩니다 (다른 작업과 겹치지 않게).

- 파일 이름(확장자 뺀 것)이 도구 ID 입니다. **머리·꼬리 규칙 도구는 `head_tail.json`** 으로 만드세요.
  이 파일이 생기면 "준비 중" 안내 칸이 사라지고 진짜 버튼이 나옵니다.
- `script` 는 `v4` 폴더 기준 경로입니다. 실행 위치(cwd)도 `v4` 입니다.
- 화면은 그 스크립트를 `.venv-test` 의 파이썬으로 `python -u <script> <args...> <fields...>` 처럼 실행하고,
  출력(print)을 "진행 상황" 칸에 그대로 보여 줍니다. `[1/3] ...` 으로 시작하는 줄은 파란색,
  `[실패]` 는 빨간색, `[성공]` 은 초록색으로 보입니다.

```json
{
  "title": "머리·꼬리 규칙 재기",
  "description": "유튜브 클립의 앞 무음 길이와 끝나는 모양을 잽니다.",
  "button": "재기 시작",
  "script": "playlist_gold/head_tail_rules.py",
  "args": ["run"],
  "fields": [
    {"name": "limit", "label": "클립 몇 개만 (비우면 전부)", "type": "text", "flag": "--limit", "placeholder": "예: 50"},
    {"name": "program", "label": "방송", "type": "select", "flag": "--program", "options": ["8news", "morningwide"], "default": "8news"},
    {"name": "force", "label": "처음부터 다시", "type": "checkbox", "flag": "--force"}
  ]
}
```

버튼 순서는 `"order": 3` 처럼 숫자로 정합니다 (작은 것이 위). 없으면 파일 이름 순서입니다.

필드 종류: `text` (빈칸이면 안 붙임), `select` (options 중 하나만 허용), `checkbox` (체크하면 flag 만 붙임).
`flag` 가 없는 text/select 는 값만 위치 인자로 붙습니다. `-` 로 시작하는 값은 막습니다.
