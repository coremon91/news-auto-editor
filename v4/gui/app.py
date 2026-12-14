# -*- coding: utf-8 -*-
# ruff: noqa: E501  (한글 안내 문장이 길어서)
r"""AUTO_CUT 버튼 화면 (명령어 대신 버튼으로).

    start_gui.bat 을 더블클릭하면 이 파일이 켜지고, 브라우저에 화면이 열립니다.
    python gui\app.py [--port 8765] [--no-browser]

- 이 컴퓨터 안에서만 열립니다 (127.0.0.1). 다른 컴퓨터에서는 접속할 수 없습니다.
- 표준 라이브러리만 씁니다. 따로 설치할 것이 없습니다.
- LLM KEY(비밀번호)는 화면에 절대 다시 보내지 않습니다. "설정됨 / 없음" 만 보여 줍니다.

버튼 추가(다른 도구): gui/tools/ 폴더에 JSON 파일 하나를 넣으면 "추가 도구" 칸에 버튼이 생깁니다.
형식은 gui/tools/README.md 를 보세요. 이 파일(app.py)은 고칠 필요가 없습니다.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

GUI = Path(__file__).resolve().parent
V4 = GUI.parent
REMOTE = V4 / 'remote_llm'
PG = V4 / 'playlist_gold'
TOOLS_DIR = GUI / 'tools'
LOG_DIR = GUI / 'logs'          # 작업 기록 (깃에 안 올라감)

sys.path.insert(0, str(REMOTE))
import llm_client as lc  # noqa: E402

TOKEN = secrets.token_urlsafe(24)   # 이 화면에서 보낸 요청만 받기 위한 표 (다른 웹사이트가 몰래 버튼을 누르지 못하게)
ENV_KEYS = ('LLM_HOST', 'LLM_PORT', 'LLM_MODEL', 'LLM_API_KEY')
VIDEO_ID = re.compile(r'^[A-Za-z0-9_-]{6,20}$')


# ================================================================ 기록 파일
_log_lock = threading.Lock()


def server_log(text):
    """gui/logs/gui_server.log 에 한 줄 남깁니다 (화면이 왜 꺼졌는지 나중에 알 수 있게)."""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with _log_lock, open(LOG_DIR / 'gui_server.log', 'a', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + text.rstrip() + '\n')
    except OSError:
        pass


# ================================================================ .env 읽기/쓰기
def env_path():
    """지금 쓰는 .env 파일. 없으면 새로 만들 위치(remote_llm/.env)."""
    return lc.find_env_file(V4) or lc.DEFAULT_ENV_FILE


def read_env_settings():
    p = env_path()
    env = lc.read_env_file(p) if p.is_file() else {}
    host, port = env.get('LLM_HOST', ''), env.get('LLM_PORT', '')
    if not host and env.get('LLM_BASE_URL'):
        m = re.match(r'^(?:https?://)?([^:/]+)(?::(\d+))?', env['LLM_BASE_URL'])
        if m:
            host, port = m.group(1), port or (m.group(2) or '')
    return {
        'env_file': str(p),
        'exists': p.is_file(),
        'host': host,
        'port': port,
        'model': env.get('LLM_MODEL', ''),
        'api_key_set': bool(env.get('LLM_API_KEY')),   # KEY 자체는 절대 보내지 않음
    }


def update_env_text(text, values):
    """기존 .env 내용(주석·다른 줄)은 그대로 두고 values 에 있는 줄만 바꾸거나 끝에 붙입니다."""
    lines = text.splitlines()
    done = set()
    out = []
    for line in lines:
        m = re.match(r'^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=', line)
        key = m.group(1) if m else None
        if key in values:
            if key in done:
                continue                     # 같은 이름이 두 번 있으면 뒤의 것은 지움
            out.append(f'{key}={values[key]}')
            done.add(key)
        else:
            out.append(line)
    for key, val in values.items():
        if key not in done:
            out.append(f'{key}={val}')
    return '\n'.join(out) + '\n'


def clean_value(v):
    v = str(v or '').strip()
    if '\n' in v or '\r' in v:
        raise ValueError('줄바꿈은 넣을 수 없습니다.')
    return v


def save_env_settings(form):
    host = clean_value(form.get('host'))
    host = re.sub(r'^https?://', '', host).rstrip('/')
    port = clean_value(form.get('port'))
    if port and not port.isdigit():
        raise ValueError('포트는 숫자만 적어 주세요. 예: 8080')
    if host and not re.fullmatch(r'[A-Za-z0-9._-]+', host):
        raise ValueError('IP 주소 모양이 이상합니다. 예: 192.168.0.50 (http:// 나 포트는 빼고)')
    values = {'LLM_HOST': host, 'LLM_PORT': port, 'LLM_MODEL': clean_value(form.get('model'))}
    new_key = clean_value(form.get('api_key'))
    if new_key:                                   # 빈칸이면 기존 KEY 유지
        values['LLM_API_KEY'] = new_key
    elif form.get('clear_key'):
        values['LLM_API_KEY'] = ''
    p = env_path()
    old = ''
    if p.is_file():
        raw = p.read_bytes()
        if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
            old = raw.decode('utf-16')
        else:
            try:
                old = raw.decode('utf-8-sig')
            except UnicodeDecodeError:
                old = raw.decode('cp949', 'replace')
    else:
        old = '# AUTO_CUT 화면(start_gui.bat)이 만든 LLM 서버 설정입니다. 깃(GitHub)에는 올라가지 않습니다.'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(update_env_text(old, values), encoding='utf-8')   # 항상 UTF-8 로 저장
    return read_env_settings()


def fetch_models(form):
    """화면에 적힌 주소(저장 전이어도)로 서버에 붙어 모델 목록을 가져옵니다."""
    saved = lc.read_env_file(env_path()) if env_path().is_file() else {}
    host = clean_value(form.get('host')) or saved.get('LLM_HOST') or '127.0.0.1'
    host = re.sub(r'^https?://', '', host).rstrip('/')
    port = clean_value(form.get('port')) or saved.get('LLM_PORT') or '8080'
    key = clean_value(form.get('api_key')) or saved.get('LLM_API_KEY', '')
    llm = lc.RemoteLLM({'base_url': lc.normalize_base_url(f'{host}:{port}'), 'api_key': key,
                        'timeout_sec': 15.0})
    try:
        data = llm.models()
    except lc.LLMError as e:
        return {'ok': False, 'error': str(e), 'models': []}
    names = [m.get('id') for m in (data or {}).get('data', []) if m.get('id')]
    return {'ok': True, 'models': names}


# ================================================================ 작업 실행 (한 번에 하나)
class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.title = ''
        self.lines = []          # [text, ...]
        self.partial = False     # 마지막 줄이 \r 진행표시(덮어쓰기)인지
        self.started = None
        self.ended = None
        self.code = None
        self.seq = 0             # 작업 번호 (새 작업이면 화면이 로그를 비움)
        self.log_file = None

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, title, cmd, cwd):
        with self.lock:
            if self.running():
                raise RuntimeError('이미 다른 작업이 돌고 있습니다. 끝나거나 [멈추기]를 누른 뒤 다시 해 주세요.')
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONUNBUFFERED='1')
            flags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            self.seq += 1
            self.title = title
            shown = [Path(str(c)).name if i == 0 else str(c) for i, c in enumerate(cmd[2:])]
            self.lines = ['> ' + ' '.join(shown), '']
            self.partial = False
            self.started, self.ended, self.code = time.time(), None, None
            self.log_file = None
            try:
                LOG_DIR.mkdir(parents=True, exist_ok=True)
                name = re.sub(r'[^0-9A-Za-z가-힣_-]+', '_', title).strip('_')
                self.log_file = LOG_DIR / f'{time.strftime("%Y%m%d_%H%M%S")}_{name}.log'
                self.log_file.write_text(self.lines[0] + '\n', encoding='utf-8')
            except OSError:
                self.log_file = None
            self.proc = subprocess.Popen(
                cmd, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=flags)
            server_log(f'작업 시작 #{self.seq} {title} pid={self.proc.pid} 기록={self.log_file}')
            threading.Thread(target=self._pump, args=(self.proc, self.seq), daemon=True).start()

    def _add(self, text, progress):
        with self.lock:
            if self.partial and self.lines:
                self.lines[-1] = text
            else:
                self.lines.append(text)
            self.partial = progress
            if not progress and self.log_file:
                try:
                    with open(self.log_file, 'a', encoding='utf-8') as f:
                        f.write(text + '\n')
                except OSError:
                    pass
            if len(self.lines) > 20000:
                del self.lines[:5000]

    def _pump(self, proc, seq):
        buf = b''
        try:
            while True:
                chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, 'read1') else proc.stdout.read(1)
                if not chunk:
                    break
                buf += chunk
                while True:
                    m = re.search(rb'\r\n|\n|\r', buf)
                    if not m:
                        break
                    line, sep, buf = buf[:m.start()], m.group(0), buf[m.end():]
                    self._add(decode(line), sep == b'\r')
            if buf:
                self._add(decode(buf), False)
        except Exception as e:  # noqa: BLE001  (기록만 하고 화면은 계속 살림)
            server_log(f'작업 #{seq} 출력 읽기 오류: {e!r}')
        code = proc.wait()
        server_log(f'작업 끝 #{seq} 종료 코드 {code}')
        with self.lock:
            if seq == self.seq:
                self.code, self.ended = code, time.time()
                self.partial = False
        if seq == self.seq:
            self._add('', False)
            self._add('[끝] 잘 끝났습니다.' if code == 0 else f'[끝] 문제가 있었습니다 (종료 코드 {code}). 위의 빨간 줄을 보세요.', False)
            if self.log_file:
                self._add(f'(이 작업 기록은 파일로도 저장했습니다: {self.log_file})', False)

    def stop(self):
        with self.lock:
            proc = self.proc
        if proc is None or proc.poll() is not None:
            return False
        if os.name == 'nt':     # yt-dlp, ffmpeg 같은 자식 프로그램까지 함께 끄기
            subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                           capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        else:
            proc.terminate()
        self._add('[멈춤] 사용자가 멈췄습니다. 같은 버튼을 다시 누르면 끝난 단계는 건너뛰고 이어서 합니다.', False)
        return True

    def snapshot(self, since):
        with self.lock:
            since = max(0, min(since, len(self.lines)))
            # 진행표시 줄은 계속 바뀌므로 마지막 줄은 늘 다시 보냄
            start = min(since, max(0, len(self.lines) - 1))
            return {'seq': self.seq, 'title': self.title, 'running': self.running(),
                    'code': self.code, 'from': start, 'lines': self.lines[start:],
                    'total': len(self.lines),
                    'elapsed': round((self.ended or time.time()) - self.started) if self.started else 0}


def decode(b):
    try:
        return b.decode('utf-8')
    except UnicodeDecodeError:
        return b.decode('cp949', 'replace')


JOB = Job()


# ================================================================ 설정·결과 폴더
def pg_config():
    """playlist_gold/config.json (없으면 예시) 을 읽어 자료 폴더를 알아냅니다."""
    cfg = PG / 'config.json'
    info = {'config_file': str(cfg), 'config_exists': cfg.is_file(), 'data_root': None, 'error': None}
    try:
        src = cfg if cfg.is_file() else PG / 'config.example.json'
        raw = json.loads(src.read_text(encoding='utf-8-sig'))
        root = Path(raw.get('data_root') or 'playlist_data').expanduser()
        info['data_root'] = str(root if root.is_absolute() else (src.parent / root).resolve())
    except (OSError, ValueError) as e:
        info['error'] = f'config.json 을 읽지 못했습니다: {e}'
    return info


def one_test_root():
    root = pg_config()['data_root']
    return Path(root) / 'one_test' if root else None


def list_results():
    base = one_test_root()
    runs = []
    if base and base.is_dir():
        for d in base.iterdir():
            if not d.is_dir() or not VIDEO_ID.match(d.name):
                continue
            mp4 = d / 'mp4'
            runs.append({
                'id': d.name,
                'modified': max((p.stat().st_mtime for p in d.iterdir()), default=d.stat().st_mtime),
                'report': (d / 'report.md').is_file(),
                'mp4_count': len(list(mp4.glob('*.mp4'))) if mp4.is_dir() else 0,
                'anchors': [n for n in ('anchor_A.jpg', 'anchor_B.jpg') if (d / n).is_file()],
                'understand': (d / 'understand' / 'report.md').is_file(),
                'understand_mp4': len(list((d / 'understand' / 'mp4').glob('*.mp4'))),
            })
    runs.sort(key=lambda r: r['modified'], reverse=True)
    rules = base.parent / 'rules' / 'clip_rules.md' if base else None
    return {'folder': str(base) if base else None, 'runs': runs,
            'rules': bool(rules and rules.is_file())}


def result_path(run_id, name):
    """결과 폴더 안의 정해진 파일만 허용 (아무 파일이나 열지 못하게)."""
    base = one_test_root()
    if base and run_id == 'rules':          # 머리·꼬리 규칙 결과 (clip_rules.py)
        rules = base.parent / 'rules'
        return {'folder': rules, 'clip_rules.md': rules / 'clip_rules.md'}.get(name)
    if not base or not VIDEO_ID.match(run_id or ''):
        return None
    d = base / run_id
    allowed = {'folder': d, 'mp4': d / 'mp4', 'report.md': d / 'report.md', 'report.csv': d / 'report.csv',
               'anchor_A.jpg': d / 'anchor_A.jpg', 'anchor_B.jpg': d / 'anchor_B.jpg',
               # 2단계 (understand_cut.py)
               'understand/report.md': d / 'understand' / 'report.md',
               'understand/review.csv': d / 'understand' / 'review.csv',
               'understand/timeline.txt': d / 'understand' / 'timeline.txt',
               'understand/mp4': d / 'understand' / 'mp4'}
    return allowed.get(name)


def open_on_pc(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'아직 없습니다: {path}')
    if os.name == 'nt':
        os.startfile(str(path))  # noqa: S606  (윈도우 기본 프로그램으로 열기)
    elif sys.platform == 'darwin':
        subprocess.Popen(['open', str(path)])
    else:
        subprocess.Popen(['xdg-open', str(path)])


# ================================================================ 추가 도구 (gui/tools/*.json)
def load_tools():
    tools = []
    for f in sorted(TOOLS_DIR.glob('*.json')):
        try:
            t = json.loads(f.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as e:
            tools.append({'id': f.stem, 'title': f.name, 'error': f'JSON 오류: {e}'})
            continue
        t.setdefault('id', f.stem)
        script = (V4 / str(t.get('script', ''))).resolve()
        if not t.get('script') or not script.is_relative_to(V4) or script.suffix != '.py':
            t['error'] = 'script 는 v4 안의 .py 파일이어야 합니다.'
        elif not script.is_file():
            t['error'] = f'아직 파일이 없습니다: {t["script"]}'
        tools.append(t)
    # 버튼 순서: JSON 의 "order" (작은 것이 위), 없으면 파일 이름 순
    tools.sort(key=lambda t: (t.get('order', 999) if isinstance(t.get('order'), int) else 999, t['id']))
    return tools


def tool_command(tool, values):
    cmd = [sys.executable, '-u', str((V4 / tool['script']).resolve())] + [str(a) for a in tool.get('args', [])]
    for f in tool.get('fields', []):
        v = values.get(f['name'])
        kind = f.get('type', 'text')
        if kind == 'checkbox':
            if v:
                cmd.append(f['flag'])
            continue
        v = clean_value(v)
        if not v:
            continue
        if kind == 'select' and v not in [str(o) for o in f.get('options', [])]:
            raise ValueError(f'{f.get("label", f["name"])}: 고를 수 없는 값입니다.')
        if v.startswith('-'):
            raise ValueError(f'{f.get("label", f["name"])}: - 로 시작할 수 없습니다.')
        cmd += ([f['flag']] if f.get('flag') else []) + [v]
    return cmd


# ================================================================ 버튼 → 명령
def py(script, *args):
    return [sys.executable, '-u', str(script), *args]


def start_action(name, form):
    if name == 'check_llm':
        cmd = py(REMOTE / 'check_llm.py')
        JOB.start('LLM 서버 연결 확인', cmd, REMOTE)
    elif name == 'playlist_list':
        JOB.start('재생목록 목록 만들기', py(PG / 'collect_playlists.py', 'list'), PG)
    elif name == 'playlist_download':
        args = ['download']
        limit = clean_value(form.get('limit'))
        if limit:
            if not limit.isdigit():
                raise ValueError('개수는 숫자로 적어 주세요.')
            args += ['--limit', limit]
        JOB.start('재생목록 영상 내려받기', py(PG / 'collect_playlists.py', *args), PG)
    elif name == 'cut_one':
        args = []
        video = clean_value(form.get('video'))
        if video:
            m = re.search(r'(?:v=|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})', video)
            video = m.group(1) if m else video
            if not VIDEO_ID.match(video):
                raise ValueError('영상 ID 모양이 이상합니다. 예: l8kl_k2YpoY 또는 유튜브 주소 전체')
            args += ['--video', video]
        program = form.get('program') or '8news'
        if program not in ('8news', 'morningwide'):
            raise ValueError('방송 종류가 이상합니다.')
        args += ['--program', program]
        stt = form.get('stt') or 'auto'
        if stt not in ('auto', 'subtitle', 'whisper'):
            raise ValueError('자막 방식이 이상합니다.')
        args += ['--stt', stt]
        if form.get('mp4'):
            args.append('--mp4')
        if form.get('no_llm'):
            args.append('--no-llm')
        if form.get('no_rules'):
            args.append('--no-rules')
        JOB.start('방송 한 편 자르기', py(PG / 'cut_one_broadcast.py', *args), PG)
    elif name.startswith('tool:'):
        tool = next((t for t in load_tools() if t['id'] == name[5:]), None)
        if tool is None or tool.get('error'):
            raise ValueError((tool or {}).get('error') or '없는 도구입니다.')
        JOB.start(tool.get('title', tool['id']), tool_command(tool, form), V4)
    else:
        raise ValueError('모르는 버튼입니다.')


def make_pg_config():
    cfg = PG / 'config.json'
    if cfg.exists():
        return 'config.json 이 이미 있습니다. 그대로 둡니다.'
    shutil.copyfile(PG / 'config.example.json', cfg)
    return 'config.json 을 만들었습니다.'


# ================================================================ 브라우저 열기
def browser_candidates():
    """윈도우에 깔린 크롬·엣지 실행 파일 (있는 것만, 크롬 먼저)."""
    env = os.environ
    roots = [env.get('PROGRAMFILES'), env.get('PROGRAMFILES(X86)'), env.get('LOCALAPPDATA')]
    rel = [r'Google\Chrome\Application\chrome.exe', r'Microsoft\Edge\Application\msedge.exe']
    found = []
    for r in rel:
        for root in roots:
            if root and (Path(root) / r).is_file():
                found.append(Path(root) / r)
                break
    return found


def open_browser(url, choice='auto'):
    """진짜 브라우저(크롬 → 엣지)로 엽니다.

    webbrowser.open 은 컴퓨터 설정에 따라 Cursor 같은 다른 프로그램을 열 수 있고, 그 프로그램이
    이 검은 창에 붙어서 같이 꺼지면 화면 서버도 끊길 수 있습니다. 그래서 브라우저를 이 창과
    완전히 떼어 놓고(DETACHED) 직접 실행합니다.
    """
    if os.name == 'nt' and choice != 'default':
        cands = browser_candidates()
        if choice in ('chrome', 'edge'):
            cands = [c for c in cands if (choice == 'chrome') == (c.name == 'chrome.exe')]
        for exe in cands:
            try:
                flags = (getattr(subprocess, 'DETACHED_PROCESS', 0x8)
                         | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x200))
                subprocess.Popen([str(exe), '--new-window', url], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=flags, close_fds=True)
                server_log(f'브라우저 열기: {exe}')
                return str(exe)
            except OSError as e:
                server_log(f'브라우저 열기 실패: {exe} {e!r}')
    if os.name == 'nt':
        try:
            os.startfile(url)  # noqa: S606
            server_log('브라우저 열기: 윈도우 기본 프로그램')
            return 'default'
        except OSError as e:
            server_log(f'기본 프로그램 열기 실패: {e!r}')
            return None
    webbrowser.open(url)
    return 'default'


# ================================================================ 웹 서버
class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # 요청 하나에서 난 오류는 기록만 하고 서버는 계속 돕니다 (검은 창에 쓰지 않음)
        import traceback
        if isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        server_log('요청 처리 오류:\n' + traceback.format_exc())


class Handler(BaseHTTPRequestHandler):
    server_version = 'AutoCutGUI'

    def log_message(self, fmt, *args):
        pass

    def _host_ok(self):
        host = (self.headers.get('Host') or '').split(':')[0]
        return host in ('127.0.0.1', 'localhost')

    def _send(self, code, body, ctype='application/json; charset=utf-8', extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode('utf-8')
        elif isinstance(body, str):
            body = body.encode('utf-8')
        try:
            self._write(code, body, ctype, extra)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass    # 브라우저가 먼저 끊은 것 (탭 닫기·새로고침). 문제 아님

    def _write(self, code, body, ctype, extra):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, {'error': 'forbidden'})
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path in ('/', '/index.html'):
            html = (GUI / 'index.html').read_text(encoding='utf-8').replace('__TOKEN__', TOKEN)
            return self._send(200, html, 'text/html; charset=utf-8',
                              {'Content-Security-Policy': "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                          "script-src 'self' 'unsafe-inline'; img-src 'self'"})
        if url.path == '/api/state':
            return self._send(200, {'llm': read_env_settings(), 'pg': pg_config(), 'tools': load_tools(),
                                    'python': sys.executable})
        if url.path == '/api/job':
            return self._send(200, JOB.snapshot(int(q.get('since', '0') or 0)))
        if url.path == '/api/results':
            return self._send(200, list_results())
        if url.path == '/api/file':
            p = result_path(q.get('run'), q.get('name'))
            if p is None or not p.is_file():
                return self._send(404, {'error': 'not found'})
            ctype = mimetypes.guess_type(p.name)[0] or 'application/octet-stream'
            if p.suffix == '.md':
                ctype = 'text/plain'
            return self._send(200, p.read_bytes(), ctype + ('; charset=utf-8' if ctype.startswith('text') else ''))
        return self._send(404, {'error': 'not found'})

    def do_POST(self):
        if not self._host_ok() or self.headers.get('X-Token') != TOKEN:
            return self._send(403, {'error': '화면을 새로고침(F5) 해 주세요.'})
        url = urlsplit(self.path)
        try:
            n = int(self.headers.get('Content-Length') or 0)
            form = json.loads(self.rfile.read(n).decode('utf-8') or '{}') if n else {}
            if url.path == '/api/llm/save':
                return self._send(200, {'ok': True, 'llm': save_env_settings(form)})
            if url.path == '/api/llm/models':
                return self._send(200, fetch_models(form))
            if url.path.startswith('/api/run/'):
                start_action(url.path[len('/api/run/'):], form)
                return self._send(200, {'ok': True})
            if url.path == '/api/stop':
                return self._send(200, {'ok': JOB.stop()})
            if url.path == '/api/open':
                if form.get('what') == 'pg_config':
                    target = PG / 'config.json'
                elif form.get('what') == 'logs':
                    LOG_DIR.mkdir(parents=True, exist_ok=True)
                    target = LOG_DIR
                elif form.get('what') == 'results_folder':
                    target = one_test_root()
                else:
                    target = result_path(form.get('run'), form.get('name'))
                if target is None:
                    raise ValueError('열 수 없는 파일입니다.')
                open_on_pc(target)
                return self._send(200, {'ok': True})
            if url.path == '/api/pg/make_config':
                return self._send(200, {'ok': True, 'message': make_pg_config()})
        except (ValueError, RuntimeError, OSError) as e:
            return self._send(200, {'ok': False, 'error': str(e)})
        return self._send(404, {'error': 'not found'})


def main(argv=None):
    ap = argparse.ArgumentParser(description='AUTO_CUT 버튼 화면')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--browser', choices=['auto', 'chrome', 'edge', 'default'], default='auto',
                    help='auto = 크롬, 없으면 엣지, 없으면 윈도우 기본')
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors='replace')   # 윈도우 검은 창에서 한글 때문에 멈추지 않게
        except (AttributeError, ValueError):
            pass
    server = None
    for port in [a.port] + list(range(a.port + 1, a.port + 20)):
        try:
            server = Server(('127.0.0.1', port), Handler)
            break
        except OSError:
            continue
    if server is None:
        print('[실패] 빈 포트를 찾지 못했습니다.')
        return 1
    url = f'http://127.0.0.1:{server.server_address[1]}/'
    print('=' * 60)
    print(' AUTO_CUT 화면이 켜졌습니다.')
    print(f' 브라우저가 안 열리면 이 주소를 브라우저에 붙여 넣으세요: {url}')
    print(' 다 쓰면 이 검은 창을 닫으면 됩니다.')
    print('=' * 60, flush=True)
    print(f' 작업 기록: {LOG_DIR}', flush=True)
    server_log(f'화면 켜짐 {url} (python {sys.version.split()[0]})')
    threading.excepthook = lambda h: server_log(f'스레드 오류 {h.thread}: {h.exc_value!r}')
    if not a.no_browser:
        threading.Timer(0.8, lambda: open_browser(url, a.browser)).start()
    reason = '정상 종료'
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        reason = 'Ctrl+C 또는 창 닫기 신호'
    except BaseException as e:
        reason = f'오류: {e!r}'
        raise
    finally:
        server_log(f'화면 꺼짐 ({reason})')
        print(f'\n[알림] 화면 서버가 꺼졌습니다 ({reason}). start_gui.bat 을 다시 더블클릭하면 됩니다.', flush=True)
        JOB.stop()
        server.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
