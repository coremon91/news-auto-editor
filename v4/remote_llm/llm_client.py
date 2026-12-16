# -*- coding: utf-8 -*-
"""Talk to an LLM server over the network (llama.cpp `llama-server`, OpenAI-compatible API).

The PC that runs this file needs no GPU and no model. It only needs to know the
server address, e.g. http://192.168.0.50:8080. Standard library only (Python 3.8+).

Settings, strongest first:
  1. command-line options (--base-url, --model, --timeout, --profile)
  2. environment variables already set in the shell
  3. the .env file next to this file (copy .env.example; git-ignored, never committed)
       LLM_HOST, LLM_PORT, LLM_API_KEY  (or LLM_BASE_URL), LLM_MODEL, LLM_TIMEOUT, LLM_PROFILE
       per-profile overrides: LLM_<PROFILE>_HOST / _PORT / _API_KEY / _MODEL, e.g. LLM_NEMOTRON_PORT=8081
  4. llm_config.json next to this file (optional, no secrets); falls back to llm_config.example.json
  5. built-in defaults (http://127.0.0.1:8080)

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
DEFAULT_ENV_FILE = HERE / '.env'
# also accepted, in this order, so it works no matter which folder the owner put it in
ENV_SEARCH = (HERE / '.env', HERE.parent / '.env', HERE.parent.parent / '.env')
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


def read_env_file(path):
    """Minimal .env reader: KEY=VALUE lines, # comments, optional quotes. No variable expansion."""
    values = {}
    p = Path(path)
    if not p.exists():
        return values
    raw = p.read_bytes()
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):          # Notepad "Unicode" (UTF-16)
        text = raw.decode('utf-16')
    else:
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeDecodeError:                      # Notepad "ANSI" (Korean Windows = cp949)
            text = raw.decode('cp949', 'replace')
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, val = line.split('=', 1)
        key = key.strip()
        if key.startswith('export '):
            key = key[7:].strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in '"\'':
            val = val[1:-1]
        elif ' #' in val:
            val = val.split(' #', 1)[0].rstrip()
        values[key] = val
    return values


def find_env_file(cwd=None):
    """Return the .env to use, or None. Looks next to this file, in v4/, the repo root, then the current folder."""
    for p in ENV_SEARCH + (Path(cwd or Path.cwd()) / '.env',):
        if p.is_file():
            return p
    return None


def env_file_hints(cwd=None):
    """Common mistakes: Notepad saved '.env.txt', or the file is named 'env' without the dot."""
    hints = []
    for folder in {p.parent for p in ENV_SEARCH} | {Path(cwd or Path.cwd())}:
        for wrong in ('.env.txt', 'env', 'env.txt', '.env.example.txt'):
            if (folder / wrong).is_file():
                hints.append(folder / wrong)
    return sorted(hints)


def _apply_env(settings, env, prefix):
    host, port = env.get(prefix + 'HOST'), env.get(prefix + 'PORT')
    if env.get(prefix + 'BASE_URL'):
        settings['base_url'] = env[prefix + 'BASE_URL']
    if host or port:
        cur = normalize_base_url(settings['base_url'])
        m = re.match(r'^(https?)://([^:/]+)(?::(\d+))?', cur)
        scheme, chost, cport = m.groups() if m else ('http', '127.0.0.1', '8080')
        settings['base_url'] = f"{scheme}://{host or chost}:{port or cport or '8080'}"
    for key, var in (('model', 'MODEL'), ('timeout_sec', 'TIMEOUT'), ('api_key', 'API_KEY')):
        if env.get(prefix + var):
            settings[key] = env[prefix + var]


def load_settings(config_path=None, profile=None, overrides=None, environ=None, env_file=None):
    shell = dict(os.environ if environ is None else environ)
    used = Path(env_file) if env_file else find_env_file()
    env = read_env_file(used) if used else {}
    env.update({k: v for k, v in shell.items() if v})   # shell wins over .env
    settings = dict(DEFAULTS)
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not config_path and not path.exists():
        path = HERE / 'llm_config.example.json'   # no secrets inside; gives the qwen/nemotron profiles
    name = profile or env.get('LLM_PROFILE')
    if path.exists():
        cfg = json.loads(path.read_text(encoding='utf-8-sig'))
        profiles = cfg.get('profiles', {})
        name = name or cfg.get('default_profile')
        settings.update({k: v for k, v in cfg.items() if k not in ('profiles', 'default_profile')})
        if name:
            if name not in profiles:
                raise LLMError(f"설정 파일에 '{name}' 프로필이 없습니다. 있는 프로필: {', '.join(profiles) or '없음'}")
            settings.update(profiles[name])
    elif config_path:
        raise LLMError(f'설정 파일을 찾을 수 없습니다: {path}')
    if name:
        settings['profile'] = name
    _apply_env(settings, env, 'LLM_')
    if name:
        _apply_env(settings, env, 'LLM_' + re.sub(r'[^A-Za-z0-9]', '_', name).upper() + '_')
    for key, val in (overrides or {}).items():
        if val is not None:
            settings[key] = val
    settings['base_url'] = normalize_base_url(settings['base_url'])
    settings['timeout_sec'] = float(settings['timeout_sec'])
    settings['env_file'] = str(used) if used and used.is_file() else None
    return settings


def masked_key(key):
    """Never print the key itself."""
    return '설정됨' if key else '(없음)'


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


PLACEHOLDER_MODEL = 'default'   # llama-server with one model ignores the name; some servers just need *a* name


def model_ids(resp):
    """Model names from a /v1/models answer (OpenAI 'data' list, or llama.cpp's extra 'models' list)."""
    out = []
    if not isinstance(resp, dict):
        return out
    for key in ('data', 'models'):
        for x in resp.get(key) or []:
            name = (x.get('id') or x.get('model') or x.get('name')) if isinstance(x, dict) else x
            if name and str(name) not in out:
                out.append(str(name))
    return out


class RemoteLLM:
    def __init__(self, settings):
        self.s = settings
        self._auto_model = None

    def model_name(self, refresh=False):
        """The model name to send. A configured name (LLM_MODEL / --model / profile) always wins.
        Otherwise ask the server which model it has loaded and use the first one;
        if the server can't tell us, send a placeholder name."""
        if self.s.get('model'):
            return self.s['model']
        if self._auto_model is None or refresh:
            try:
                names = model_ids(self.models())
            except LLMError:
                names = []
            # 서버에 모델이 여러 개면 프로필 이름(qwen / nemotron)이 들어간 것을 고름
            prof = str(self.s.get('profile') or '').lower()
            match = [n for n in names if prof and prof in n.lower()]
            self._auto_model = (match or names or [PLACEHOLDER_MODEL])[0]
        return self._auto_model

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
            if e.code == 401:
                raise LLMError('서버가 KEY(비밀번호)를 거절했습니다 (HTTP 401). '
                               '.env 의 LLM_API_KEY 가 서버를 켤 때 쓴 --api-key 값과 똑같은지 확인하세요.') from e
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
                'max_tokens': max_tokens or self.s['max_tokens'], 'stream': False,
                'model': self.model_name()}
        body.update(self.s.get('extra_body') or {})
        try:
            _, resp = self._request('POST', '/v1/chat/completions', body)
        except LLMError as e:
            # The server rejected the model name (e.g. it was swapped for another model since we asked).
            # Ask again once and retry with whatever it has loaded now.
            if self.s.get('model') or 'model' not in str(e).lower() or 'HTTP 4' not in str(e):
                raise
            new = self.model_name(refresh=True)
            if new == body['model']:
                raise
            body['model'] = new
            _, resp = self._request('POST', '/v1/chat/completions', body)
        try:
            answer = resp['choices'][0]['message']['content']
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f'서버 답변 형식이 예상과 다릅니다: {str(resp)[:300]}') from e
        return strip_thinking(answer), resp
