# AUTO_CUT v4 (지금 쓰는 부분)

뉴스 방송 한 편을 기사별 클립으로 자동으로 자릅니다.
최종 목표: 항상 켜져 있는 LLM 컴퓨터에 웹페이지를 띄워, 설치 없이 방송 파일을 올리면 잘린 클립 묶음(zip)을 받는 것.

## 쓰는 법

처음 한 번(코드를 새로 받은 뒤에도) `install.bat` 을 더블클릭해서 필요한 패키지(`requirements.txt`: faster-whisper, Silero VAD, TransNet V2 등)를 설치합니다. NVIDIA 그래픽카드가 보이면 CUDA판 torch와 `requirements-gpu.txt`도 설치합니다. 그다음 `start_gui.bat` 을 더블클릭하면 버튼 화면이 열립니다. 자세한 쉬운 설명은 [gui/GUIDE_KO.md](gui/GUIDE_KO.md).

**웹 페이지 (다른 컴퓨터에서 브라우저로)**: LLM 컴퓨터에서 `web_setup.bat` 을 한 번 더블클릭하면(비밀번호·방화벽·자동 시작), 같은 망의 어느 컴퓨터든 `http://<LLM 컴퓨터 IP>:8800` 에서 방송 파일을 올리고 기사별 MP4 zip 을 받습니다. 설명은 [web/GUIDE_KO.md](web/GUIDE_KO.md).

| 화면 버튼 | 하는 일 | 파일 |
|---|---|---|
| 1. LLM 서버 설정 | LLM 컴퓨터 주소 저장, 연결 확인 | `remote_llm/` |
| ① 클립 내려받기 | 유튜브 기사 클립 받기 (배우기 재료) | `playlist_gold/collect_playlists.py` |
| ② 사례 모으기 | "여기서 새 기사" 정답 사례 모으기 | `playlist_gold/understand_cut.py learn` |
| ③ 내용 이해로 자르기 | 1단계 후보 + 2단계 LLM 판단(목차) → 가위: 말과 말 사이 틈(Silero VAD) 안의 화면 전환(TransNet V2)에서 자르기 | `playlist_gold/understand_cut.py run`, `playlist_gold/boundary_tools.py` |
| ④ 필러 영상 등록 | 자주 나오는 예고·로고 화면 알려 주기 | `playlist_gold/understand_cut.py filler-add` |

클립에서 앞뒤 규칙을 재던 단계(`clip_rules.py`)는 2026-12-14에 화면에서 뺐습니다. 기사 경계는 규칙 대신 실제 화면이 바뀌는 프레임에 맞춥니다.

## 폴더

- `gui/` 버튼 화면. 새 버튼은 `gui/tools/*.json` 하나로 추가.
- `playlist_gold/` 자르기 코드 전부. 설명: [playlist_gold/README.md](playlist_gold/README.md)
- `remote_llm/` 다른 컴퓨터의 llama.cpp 서버에 묻는 코드.
- `records/2026-10-28/` 사람이 검수한 정답 방송 한 편 (검증용).
- `archive/` 2026년 11월에 쓰던 옛 검수·추론 도구와 옛 설명서. 지금 흐름에서는 안 씁니다. 옮기기만 했고 그대로는 안 돌 수 있습니다.

## 시험

```powershell
cd playlist_gold; python -m pytest -q
cd ..\gui; python -m pytest -q
cd ..\remote_llm; python -m pytest -q
```
