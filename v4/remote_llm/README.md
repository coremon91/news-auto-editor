# 다른 컴퓨터의 LLM으로 컷편집하기 (원격 llama.cpp)

## 한 줄 요약

**내 PC에 LLM이 없어도, LLM이 켜진 컴퓨터의 IP 주소만 알면 컷편집이 됩니다.**
내 PC는 "이 기사 어디서 시작하고 어디서 끝나?" 하고 **질문만 보내고**, 판단은 LLM 컴퓨터가 해서 답을 돌려줍니다.

비유: 내 PC는 **손님**, LLM 컴퓨터는 **주방**입니다. 손님은 주문서(자막·화면)를 보내고, 주방이 요리(판단)를 해서 돌려줍니다.

| 일 | 어디서 |
|---|---|
| 영상 받기, 자막 만들기(STT), 앵커 얼굴 찾기, 장면 전환 찾기, MP4 자르기 | **내 PC** |
| "기사 경계는 여기" 판단 (Qwen / Nemotron) | **LLM 컴퓨터** (llama.cpp 서버) |
| LoRA 학습 | **LLM 컴퓨터** (GPU가 있는 곳에서 직접) |

> **학습은 왜 LLM 컴퓨터에서 해야 하나요?** 학습은 그래픽카드(GPU)로 모델을 직접 고치는 일이라서, 모델과 GPU가 있는 컴퓨터에서만 할 수 있습니다. 내 PC는 학습 재료(정답 데이터)만 만들어서 넘겨주면 됩니다. 자세한 건 맨 아래 "학습은 어떻게?"를 보세요.

---

## A. LLM 컴퓨터(서버)에서 할 일 — 한 번만

### A-1. 서버 켜기

LLM 컴퓨터에서 명령창을 열고 아래를 붙여넣습니다. (모델 파일 이름은 실제 이름으로 바꾸세요.)

```
llama-server -m D:\models\qwen.gguf --host 0.0.0.0 --port 8080 --api-key 내가정한비밀번호 -ngl 99 -c 32768
```

- `--host 0.0.0.0` : **다른 컴퓨터도 접속 가능**하게 문을 엽니다. 이게 없으면 내 PC에서 못 들어옵니다.
- `--port 8080` : 문 번호입니다.
- `--api-key 내가정한비밀번호` : 문에 거는 **자물쇠**입니다. 이 비밀번호(KEY)를 아는 컴퓨터만 들어올 수 있어요. 길고 아무도 못 맞힐 글자로 정하고, 따로 적어 두세요.
- 그림(영상 프레임)도 보내려면 모델의 그림용 파일을 함께 넣습니다: `--mmproj D:\models\mmproj.gguf`

**성공하면 보이는 것:** 마지막에 `server is listening on http://0.0.0.0:8080` 같은 줄이 나옵니다. 이 창은 **닫지 마세요**.

Nemotron도 같이 비교하려면 **다른 창**에서 포트만 바꿔 하나 더 켭니다: `--port 8081`

### A-2. 방화벽 열기 (Windows 서버일 때)

LLM 컴퓨터에서 **관리자 권한 PowerShell**을 열고 붙여넣습니다.

```powershell
New-NetFirewallRule -DisplayName "llama-server 8080" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow
```

**성공하면 보이는 것:** `Enabled : True` 가 들어간 여러 줄이 나옵니다.
(리눅스 서버라면: `sudo ufw allow 8080/tcp`)

### A-3. LLM 컴퓨터 IP 알아내기

```powershell
ipconfig
```

**성공하면 보이는 것:** `IPv4 주소 . . . : 192.168.0.50` 같은 줄. 이 숫자를 적어 두세요. 아래 예시의 `192.168.0.50`을 이 숫자로 바꿔 쓰면 됩니다.

---

## B. 내 PC에서 할 일

먼저 늘 하던 대로 PowerShell에서 가상환경을 켭니다.

```powershell
cd D:\src\news-auto-editor\v4
Set-ExecutionPolicy -Scope Process Bypass
.\.venv-test\Scripts\Activate.ps1
cd remote_llm
```

**성공하면 보이는 것:** 줄 앞에 `(.venv-test)` 가 붙습니다. 추가로 설치할 것은 **없습니다**.

### B-0. 비밀 설정 파일(.env) 만들기 — 한 번만

IP 주소, 포트 번호, KEY는 `.env` 라는 **비밀 메모장 파일**에 적습니다. 이 파일은 GitHub에 **절대 올라가지 않게** 막아 두었습니다 (`.gitignore`가 지켜 줍니다). 그래서 비밀번호가 밖으로 새지 않아요.

```powershell
copy .env.example .env
notepad .env
```

> `.env`는 **`v4\remote_llm` 폴더 안**에 있어야 합니다 (`v4` 폴더에 둬도 찾아 줍니다). 위 `copy` 명령은 `cd remote_llm` 한 다음에 치세요.

메모장이 열리면 세 줄을 실제 값으로 바꾸고 저장(Ctrl+S)합니다. 메모장이 이름을 `.env.txt`로 바꿔 저장하면 안 됩니다. 확인: `dir -Force .env*` 를 쳐서 `.env` 가 보이면 맞습니다.

```
LLM_HOST=192.168.0.50
LLM_PORT=8080
LLM_API_KEY=내가정한비밀번호
```

- `LLM_HOST` : A-3에서 적어 둔 LLM 컴퓨터 IP
- `LLM_PORT` : 서버를 켤 때 쓴 `--port` 숫자
- `LLM_API_KEY` : 서버를 켤 때 쓴 `--api-key` 비밀번호 (**똑같이** 적어야 함)

**잘 숨겨졌는지 확인:**

```powershell
git status
```

**성공하면 보이는 것:** 목록에 `.env`가 **안 보이면** 성공입니다. (`.env.example`은 보여도 괜찮아요. 그건 빈칸 예시라서 비밀이 없어요.)

> 주의: `.env.example`에는 진짜 비밀번호를 쓰지 마세요. 진짜 값은 `.env`에만 씁니다.

### B-1. 길이 뚫렸는지 확인

```powershell
Test-NetConnection 192.168.0.50 -Port 8080
```

**성공하면 보이는 것:** `TcpTestSucceeded : True`
`False`가 나오면: 서버가 꺼져 있거나, `--host 0.0.0.0`을 빠뜨렸거나, 방화벽(A-2)이 막고 있는 것입니다.

### B-2. LLM이 대답하는지 확인

```powershell
python check_llm.py
```

(`.env`에 적은 주소와 KEY를 알아서 읽습니다. 첫 줄에 `[설정] .env 파일을 읽었습니다: ...`가 나와야 합니다. `[주의] .env 파일을 찾지 못했습니다`가 나오면 그 줄에 적힌 위치에 `.env`를 만드세요.)

**성공하면 보이는 것:**
```
[1/3] 서버 주소: http://192.168.0.50:8080  (... KEY: 설정됨)
      [성공] 서버가 응답했습니다: {'status': 'ok'}
[2/3] 서버에 올라간 모델: qwen.gguf
[3/3] 시험 질문 답변: {"ok": true, "answer": "2"}
      [성공] JSON 형식으로 답했습니다. 컷편집에 쓸 수 있습니다.
모두 통과했습니다.
```

그림 입력도 되는지 보려면 (서버를 `--mmproj`로 켠 경우만): 끝에 `--image 아무사진.jpg` 를 붙입니다.

### B-3. Qwen 말고 Nemotron 서버도 쓸 때 (선택)

Nemotron 서버를 `--port 8081`로 따로 켰다면, `.env`에 한 줄을 더 적습니다.

```
LLM_NEMOTRON_PORT=8081
```

그리고 명령 끝에 `--profile nemotron` 을 붙이면 그 서버로 갑니다. 모델별 세부 설정(생각 과정 끄기 등)이 필요하면 `llm_config.example.json`을 `llm_config.json`으로 복사해서 씁니다. 이 파일에는 **비밀을 적지 않습니다**.

### B-4. (옛 방식, 지금은 안 씀) 1개 구간만 시험으로 컷편집 판단 받기

> 2026-12-14 정리: `infer_remote.py` 는 11월 검수 도구와 함께 `v4\archive\` 로 옮겼습니다. 지금 자르기는 화면의 ④ 버튼(`playlist_gold\understand_cut.py`)이 합니다. 아래 B-4, B-5는 기록용입니다.

자막(STT) 입력 파일이 이미 있어야 합니다 (`runs\baseline_20261103\inputs\l8kl_k2YpoY.json`).

```powershell
python infer_remote.py --asset l8kl_k2YpoY --methods B --max-clips 1
```

**성공하면 보이는 것:** `"stage": "clip_complete" ... "parse_error": null` 줄과 마지막 `"stage": "done"`.
결과 파일은 `v4\runs\remote_qwen\predictions\B\l8kl_k2YpoY.json` 에 생깁니다.

### B-5. (옛 방식) 방송 전체 돌리기

```powershell
python infer_remote.py --asset l8kl_k2YpoY --methods B
```

- `B` = 자막 글자만 보냄 (어떤 서버든 됨, 가장 빠름)
- `C` = 자막 + 화면 그림 (서버를 `--mmproj`로 켜야 함)
- 중간에 끊겨도 다시 같은 명령을 치면 **이미 끝난 부분은 건너뛰고** 이어서 합니다.
- Nemotron 비교: `python infer_remote.py --profile nemotron --asset l8kl_k2YpoY --methods B` → 결과는 `runs\remote_nemotron\` 에 따로 쌓여서 섞이지 않습니다.

결과 파일 모양은 기존 Qwen 결과와 똑같아서, 그다음 단계(정답 비교, MP4 자르기)를 그대로 쓸 수 있습니다.

---

## 자주 나오는 문제

| 화면에 나온 말 | 뜻과 해결 |
|---|---|
| `KEY(비밀번호)를 거절했습니다` (HTTP 401) | `.env`의 `LLM_API_KEY`와 서버의 `--api-key` 값이 다름. 띄어쓰기·대소문자까지 똑같이 |
| `서버에 연결하지 못했습니다` | B-1부터 다시. 서버 창이 켜져 있는지, IP가 바뀌지 않았는지 확인 |
| `HTTP 400` + `image` 관련 글 | 서버가 그림을 못 받음 → `--methods B`로 하거나 서버를 `--mmproj`로 다시 켜기 |
| `HTTP 400` + `context` 관련 글 | 질문이 너무 김 → 서버를 `-c 32768`처럼 더 크게 켜거나 `--max-images 10`으로 줄이기 |
| `timed out` | 답이 오래 걸림 → `--timeout 1200` 붙이기 |
| `parse_error`가 null이 아님 | 모델이 정해진 형식으로 답을 안 함. 결과 파일의 `raw_text`에 실제 답이 저장돼 있음 |

## 학습은 어떻게? (참고)

1. **내 PC**: 정답 데이터(학습 재료)를 만듭니다 → `v4\DATASET.md`의 도구.
2. 만든 파일을 **LLM 컴퓨터로 복사**합니다.
3. **LLM 컴퓨터**에서 GPU로 LoRA 학습을 합니다 (예: Unsloth, PEFT). llama.cpp 자체는 학습 도구가 아닙니다.
4. 학습 결과(LoRA)를 llama.cpp용 파일(`.gguf`)로 바꾸고, 서버를 켤 때 `--lora D:\models\my-lora.gguf` 를 붙입니다.
5. 내 PC는 **아무것도 바꿀 필요 없이** 같은 명령으로 새 모델의 판단을 받습니다.

## 보안 메모

- `.env`는 내 PC에만 있고 GitHub에 올라가지 않습니다. 다른 사람에게 파일째 보내지 마세요.
- 프로그램은 화면이나 결과 파일에 KEY를 **적지 않습니다** (`KEY: 설정됨`이라고만 보여 줍니다).
- 같은 사무실/집 네트워크 안에서만 쓰세요. 인터넷 공유기 밖으로 8080 포트를 열지 마세요.
- KEY가 새 나간 것 같으면: 서버를 새 `--api-key`로 다시 켜고, `.env`도 같은 값으로 바꾸면 끝입니다.
