# -*- coding: utf-8 -*-
"""Talk to an LLM server over the network (llama.cpp `llama-server`, OpenAI-compatible API).

The PC that runs this file needs no GPU and no model. It only needs to know the
server address, e.g. http://192.168.0.50:8080. Standard library only (Python 3.8+).

Settings, strongest first:
  1. command-line options (--base-url, --model, --timeout, --profile)
  2. environment variables LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT, LLM_API_KEY, LLM_PROFILE
  3. llm_config.json next to this file (copy llm_config.example.json)
  4. built-in defaults (http://127.0.0.1:8080)

A config file can hold several "profiles" (e.g. qwen, nemotron) so the same
pipeline can be pointed at different models for a fair comparison.
"""
import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / 'llm_config.json'
DEFAULTS = {
    'base_url': 'http://127.0.0.1:8080',
    'model': '',            # llama-server serves one model; empty = whatever it loaded
    'timeout_sec': 600,
    'api_key': '',
    'temperature': 0,
    'max_tokens': 1000,
    'extra_body': {},       # sent as-is, e.g. {"chat_template_kwargs": {"enable_thinking": false}}
}


class LLMError(RuntimeError):
    """Raised with a plain-language Korean hint for the owner."""


def load_settings(config_path=None, profile=None, overrides=None, environ=None):
    env = os.environ if environ is None else environ
    settings = dict(DEFAULTS)
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if path.exists():
        cfg = json.loads(path.read_text(encoding='utf-8-sig'))
        profiles = cfg.get('profiles', {})
        name = profile or env.get('LLM_PROFILE') or cfg.get('default_profile')
        base = {k: v for k, v in cfg.items() if k not in ('profiles', 'default_profile')}
        settings.update(base)
        if name:
            if name not in profiles:
                raise LLMError(f"설정 파일에 '{name}' 프로필이 없습니다. 있는 프로필: {', '.join(profiles) or '없음'}")
            settings.update(profiles[name])
            settings['profile'] = name
    elif config_path:
        raise LLMError(f'설정 파일을 찾을 수 없습니다: {path}')
    for key, var in (('base_url', 'LLM_BASE_URL'), ('model', 'LLM_MODEL'),
                     ('timeout_sec', 'LLM_TIMEOUT'), ('api_key', 'LLM_API_KEY')):
        if env.get(var):
            settings[key] = env[var]
    for key, val in (overrides or {}).items():
        if val is not None:
            settings[key] = val
    settings['base_url'] = normalize_base_url(settings['base_url'])
    settings['timeout_sec'] = float(settings['timeout_sec'])
    return settings


def normalize_base_url(url):
    url = str(url).strip().rstrip('/')
    if not re.match(r'^https?://', url):
        url = 'http://' + url
    if url.endswith('/v1'):
        url = url[:-3]
    return url


def image_data_url(path):
    p = Path(path)
    mime = 'image/png' if p.suffix.lower() == '.png' else 'image/jpeg'
    return f'data:{mime};base64,' + base64.b64encode(p.read_bytes()).decode('ascii')


def strip_thinking(text):
    """Qwen-style models may wrap reasoning in <think>...</think>; keep only the answer."""
    return re.sub(r'<think>.*?</think>', '', text or '', flags=re.S).strip()


def extract_json(text):
    """Return the first JSON object in a model answer (tolerates ```json fences)."""
    raw = strip_thinking(text)
    raw = re.sub(r'^```(?:json)?\s*', '', raw.strip())
    raw = re.sub(r'\s*```$', '', raw)
    try:
        return json.loads(raw)
    except ValueError:
        m = re.search(r'\{.*\}', raw, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


class RemoteLLM:
    def __init__(self, settings):
        self.s = settings

    @property
    def label(self):
        return self.s.get('profile') or self.s.get('model') or 'remote'

    def _request(self, method, path, body=None, timeout=None):
        url = self.s['base_url'] + path
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header('Content-Type', 'application/json')
        if self.s.get('api_key'):
            req.add_header('Authorization', 'Bearer ' + self.s['api_key'])
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.s['timeout_sec']) as r:
                return r.status, json.loads(r.read().decode('utf-8') or 'null')
        except urllib.error.HTTPError as e:
            detail = e.read().decode('utf-8', 'replace')[:500]
            raise LLMError(f'서버가 오류를 돌려줬습니다 (HTTP {e.code}) {url}\n{detail}') from e
        except (urllib.error.URLError, OSError) as e:
            raise LLMError(
                f'서버에 연결하지 못했습니다: {url}\n'
                f'원인: {getattr(e, "reason", e)}\n'
                '확인할 것: ① 서버 PC가 켜져 있고 llama-server가 실행 중인가 '
                '② IP와 포트가 맞는가 ③ 서버를 --host 0.0.0.0 으로 켰는가 ④ 서버 PC 방화벽이 포트를 막지 않는가') from e

    def health(self):
        return self._request('GET', '/health', timeout=15)[1]

    def models(self):
        return self._request('GET', '/v1/models', timeout=15)[1]

    def chat(self, text, images=(), max_tokens=None, system=None):
        """Send one user message (text + optional image files). Returns (answer_text, raw_response)."""
        if images:
            content = [{'type': 'image_url', 'image_url': {'url': image_data_url(p)}} for p in images]
            content.append({'type': 'text', 'text': text})
        else:
            content = text
        messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': content}]
        body = {'messages': messages, 'temperature': self.s['temperature'],
                'max_tokens': max_tokens or self.s['max_tokens'], 'stream': False}
        if self.s.get('model'):
            body['model'] = self.s['model']
        body.update(self.s.get('extra_body') or {})
        _, resp = self._request('POST', '/v1/chat/completions', body)
        try:
            answer = resp['choices'][0]['message']['content']
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f'서버 답변 형식이 예상과 다릅니다: {str(resp)[:300]}') from e
        return strip_thinking(answer), resp
