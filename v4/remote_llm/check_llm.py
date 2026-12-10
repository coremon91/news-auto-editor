# -*- coding: utf-8 -*-
"""Connection check: can this PC reach the llama.cpp server and get a JSON answer?

  python check_llm.py --base-url http://192.168.0.50:8080
  python check_llm.py --profile nemotron
  python check_llm.py --image some_frame.jpg     (also tests picture input)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_client import LLMError, RemoteLLM, extract_json, env_file_hints, load_settings, masked_key, DEFAULT_ENV_FILE  # noqa: E402

TEST_PROMPT = '다음 JSON 하나만 답하세요. 설명은 쓰지 마세요: {"ok": true, "answer": "1+1의 답(숫자)"}'


def main(argv=None):
    ap = argparse.ArgumentParser(description='원격 LLM 서버 연결 확인')
    ap.add_argument('--config')
    ap.add_argument('--profile')
    ap.add_argument('--base-url')
    ap.add_argument('--model')
    ap.add_argument('--timeout', type=float)
    ap.add_argument('--image', help='그림 입력도 시험할 JPG 파일 (서버를 --mmproj로 켠 경우)')
    a = ap.parse_args(argv)
    try:
        s = load_settings(a.config, a.profile, {'base_url': a.base_url, 'model': a.model, 'timeout_sec': a.timeout})
    except LLMError as e:
        print('[실패] ' + str(e))
        return 2
    llm = RemoteLLM(s)
    if s.get('env_file'):
        print(f'[설정] .env 파일을 읽었습니다: {s["env_file"]}')
    else:
        print(f'[주의] .env 파일을 찾지 못했습니다. 이 위치에 만드세요: {DEFAULT_ENV_FILE}')
        for h in env_file_hints():
            print(f'       이름이 잘못된 파일이 있습니다: {h}  →  이름을 .env 로 바꾸세요 (끝에 .txt 없이)')
    print(f'[1/3] 서버 주소: {s["base_url"]}  (프로필: {s.get("profile", "-")}, 모델: {s.get("model") or "서버 기본"}, KEY: {masked_key(s.get("api_key"))})')
    try:
        h = llm.health()
        print(f'      [성공] 서버가 응답했습니다: {h}')
        m = llm.models()
        names = [x.get('id') for x in (m or {}).get('data', [])]
        print(f'[2/3] 서버에 올라간 모델: {", ".join(n for n in names if n) or "(이름 없음)"}')
        answer, resp = llm.chat(TEST_PROMPT, max_tokens=200)
        print(f'[3/3] 시험 질문 답변: {answer}')
        try:
            ok = extract_json(answer)
            print('      [성공] JSON 형식으로 답했습니다. 컷편집에 쓸 수 있습니다.' if isinstance(ok, dict) else '      [주의] JSON이 아닙니다.')
        except ValueError:
            print('      [주의] 답이 JSON 형식이 아닙니다. 모델이 지시를 잘 안 따를 수 있습니다.')
        usage = resp.get('usage') or {}
        if usage:
            print(f'      토큰 사용: 질문 {usage.get("prompt_tokens")} / 답 {usage.get("completion_tokens")}')
        if a.image:
            ans, _ = llm.chat('이 그림에 무엇이 보이는지 한 문장으로 말하세요.', images=[a.image], max_tokens=100)
            print(f'[그림] 답변: {ans}\n      [성공] 그림 입력도 됩니다 (방식 C 사용 가능).')
    except LLMError as e:
        print('[실패] ' + str(e))
        return 1
    print('모두 통과했습니다.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
