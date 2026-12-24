# -*- coding: utf-8 -*-
# ruff: noqa: E501  (한글 안내 문장이 길어서)
r"""AUTO_CUT 웹 페이지 (같은 회사 망의 어느 컴퓨터에서나 브라우저로 접속).

    start_web.bat 을 더블클릭하면 켜집니다.
    python web\server.py [--port 8800] [--host 0.0.0.0]
    python web\server.py --set-password       (비밀번호 정하기/바꾸기)

- 다른 컴퓨터에서 http://<이 PC의 IP>:8800 으로 들어와 비밀번호를 넣고 씁니다.
- 방송 파일을 올리거나 유튜브 주소를 넣으면 줄을 서서 한 번에 하나씩 자르고,
  끝나면 기사별 MP4 묶음(zip)을 내려받을 수 있습니다.
- 표준 라이브러리만 씁니다. 실제 자르기는 web/cut_file.py → understand_cut.py 가 합니다.
- 관리용 버튼 화면(gui/app.py, 127.0.0.1:8765)과는 따로 돕니다. 이 페이지에서는 설정을 바꿀 수 없습니다.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

WEB = Path(__file__).resolve().parent
V4 = WEB.parent
PG = V4 / 'playlist_gold'
SETTINGS_FILE = WEB / 'web_settings.json'   # 비밀번호(암호화된 값) — 깃에 안 올라감
LOG_DIR = WEB / 'logs'

VIDEO_EXT = {'.mp4', '.mkv', '.mov', '.ts', '.m2ts', '.mts', '.mxf', '.avi', '.webm', '.mpg', '.mpeg',
             '.m4v', '.wmv', '.flv'}
WHISPER_MODELS = ['small', 'medium', 'large-v3-turbo']
PROGRAMS = ['8news', 'morningwide']
SECTIONS = ['auto', 'local', 'all']   # 자를 범위: 자동 / 광주뉴스만 / 전부
STEP = re.compile(r'^\s*\[(\d+)/(\d+)\]\s*(.*)')
WHISPER_PROGRESS = re.compile(r'\d+:\d\d\s*/\s*\d+:\d\d.*\(\d+%\)')
SESSION_HOURS = 24 * 14
MAX_LOG = 400
MAX_SCRIPT = 2_000_000                                # 앵커 원고 .txt 크기 한도
SCRIPT_NAME = re.compile(r'script_\d{8}_\d{6}_[0-9a-f]{6}\.txt')


def server_log(text):
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / 'web_server.log', 'a', encoding='utf-8') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + text.rstrip() + '\n')
    except OSError:
        pass


# ================================================================ 설정·비밀번호
def load_settings():
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def save_settings(data):
    SETTINGS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), bytes.fromhex(salt), 200_000).hex()
    return {'salt': salt, 'hash': digest}


def set_password(password):
    if len(password) < 4:
        raise ValueError('비밀번호는 4글자 이상으로 해 주세요.')
    s = load_settings()
    s['password'] = hash_password(password)
    save_settings(s)


def check_password(password):
    saved = load_settings().get('password')
    if not saved:
        return False
    return hmac.compare_digest(hash_password(password, saved['salt'])['hash'], saved['hash'])


def data_root():
    """playlist_gold/config.json 의 data_root (관리 화면과 같은 자료 폴더)."""
    sys.path.insert(0, str(PG))
    import pg_common as pg
    cfg = PG / 'config.json'
    config = pg.load_config(cfg if cfg.is_file() else None)
    return Path(pg.data_root(config))


# ================================================================ 작업 줄 (한 번에 하나)
class Queue:
    """작업 목록은 <자료 폴더>/web/jobs.json 에 저장 → 서버를 껐다 켜도 남습니다."""

    def __init__(self, base, runner=None):
        self.base = Path(base)
        self.uploads = self.base / 'uploads'
        self.results = self.base / 'results'
        self.file = self.base / 'jobs.json'
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.jobs = []
        self.proc = None
        self.runner = runner or self.default_runner
        self.base.mkdir(parents=True, exist_ok=True)
        self.uploads.mkdir(exist_ok=True)
        self.results.mkdir(exist_ok=True)
        try:
            self.jobs = json.loads(self.file.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            self.jobs = []
        for j in self.jobs:                       # 서버가 꺼질 때 돌던 작업은 다시 줄 세움 (끝난 단계는 건너뜀)
            if j['state'] == 'running':
                j['state'] = 'queued'
                j['log'] = (j.get('log') or [])[-50:] + ['[알림] 서버가 다시 켜져서 이어서 합니다.']
        self.save()

    # ---- 저장
    def save(self):
        tmp = self.file.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.jobs, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, self.file)

    def get(self, job_id):
        return next((j for j in self.jobs if j['id'] == job_id), None)

    # ---- 추가·취소·삭제
    def add(self, source, options, title, upload=None, url=None, script=None):
        with self.lock:
            job = {'id': time.strftime('%Y%m%d_%H%M%S_') + secrets.token_hex(3), 'title': title,
                   'source': source, 'upload': str(upload) if upload else None, 'url': url,
                   'script': str(script) if script else None,
                   'options': options, 'state': 'queued', 'created': time.time(), 'started': None,
                   'ended': None, 'step': 0, 'total': 12, 'step_text': '차례를 기다리는 중', 'log': [],
                   'zip': None, 'zip_size': 0, 'items': 0, 'error': None}
            self.jobs.append(job)
            self.save()
        self.wake.set()
        return job

    def script_path(self, name):
        """/api/script 가 돌려준 이름 -> 앵커 원고 파일. 안 골랐으면 None."""
        if not name:
            return None
        path = self.uploads / str(name)
        if not SCRIPT_NAME.fullmatch(str(name)) or not path.is_file():
            raise ValueError('앵커 원고 파일을 다시 골라 주세요.')
        return path

    def cancel(self, job_id):
        with self.lock:
            j = self.get(job_id)
            if not j:
                raise ValueError('없는 작업입니다.')
            if j['state'] == 'queued':
                j['state'], j['ended'], j['error'] = 'cancelled', time.time(), '취소함'
                self.save()
                return True
            if j['state'] != 'running':
                return False
            j['cancel'] = True
            proc = self.proc
        if proc is not None and proc.poll() is None:
            kill_tree(proc)
        return True

    def delete(self, job_id):
        with self.lock:
            j = self.get(job_id)
            if not j:
                raise ValueError('없는 작업입니다.')
            if j['state'] in ('running', 'queued'):
                raise ValueError('돌고 있거나 기다리는 작업은 먼저 [취소]해 주세요.')
            for key in ('upload', 'zip', 'script'):
                if j.get(key):
                    p = Path(j[key])
                    if p.is_file() and (p.parent == self.uploads or p.parent == self.results):
                        p.unlink()
            self.jobs.remove(j)
            self.save()

    # ---- 화면에 보낼 모양
    def public(self):
        with self.lock:
            waiting = [j['id'] for j in self.jobs if j['state'] == 'queued']
            out = []
            for j in reversed(self.jobs):
                d = {k: j.get(k) for k in ('id', 'title', 'source', 'state', 'created', 'started', 'ended',
                                           'step', 'total', 'step_text', 'zip_size', 'items', 'error', 'options')}
                d['has_zip'] = bool(j.get('zip')) and Path(j['zip']).is_file()
                d['ahead'] = waiting.index(j['id']) if j['id'] in waiting else None
                d['percent'] = percent(j)
                d['log_tail'] = (j.get('log') or [])[-8:]
                out.append(d)
            return out

    def log_of(self, job_id):
        with self.lock:
            j = self.get(job_id)
            return list(j.get('log') or []) if j else None

    # ---- 일꾼 (뒤에서 계속 돎)
    def next_job(self):
        with self.lock:
            j = next((j for j in self.jobs if j['state'] == 'queued'), None)
            if j:
                j['state'], j['started'], j['error'] = 'running', time.time(), None
                j['step'], j['step_text'] = 0, '시작'
                self.save()
            return j

    def worker(self):
        while True:
            j = self.next_job()
            if j is None:
                self.wake.wait(5)
                self.wake.clear()
                continue
            server_log(f'작업 시작 {j["id"]} {j["title"]}')
            try:
                code, result_dir = self.runner(self, j)
                if j.get('cancel'):
                    raise RuntimeError('취소함')
                if code != 0:
                    raise RuntimeError(last_error(j.get('log') or []) or f'문제가 있었습니다 (종료 코드 {code})')
                self.step(j, j['total'], '결과 묶는 중 (zip)')
                zpath, count = make_zip(result_dir, self.results / f'{j["id"]}.zip', j['title'])
                with self.lock:
                    j['zip'], j['zip_size'], j['items'] = str(zpath), zpath.stat().st_size, count
                    j['state'], j['step_text'] = 'done', f'끝 — 기사 {count}개'
            except Exception as e:  # noqa: BLE001  (작업 하나가 실패해도 서버는 계속)
                with self.lock:
                    j['state'] = 'cancelled' if j.get('cancel') else 'failed'
                    j['error'] = str(e)[:500]
                server_log(f'작업 실패 {j["id"]}: {e!r}')
            with self.lock:
                j['ended'] = time.time()
                j.pop('cancel', None)
                self.save()
            server_log(f'작업 끝 {j["id"]} {j["state"]}')

    def step(self, j, k, text):
        with self.lock:
            j['step'], j['step_text'] = k, text

    def add_line(self, j, line):
        with self.lock:
            log = j.setdefault('log', [])
            if log and WHISPER_PROGRESS.search(line) and WHISPER_PROGRESS.search(log[-1]):
                log[-1] = line                    # 진행 표시 줄은 덮어쓰기
            else:
                log.append(line)
            if len(log) > MAX_LOG:
                del log[:len(log) - MAX_LOG]
            m = STEP.match(line)
            if m:
                j['step'], j['total'], j['step_text'] = int(m.group(1)), int(m.group(2)), m.group(3).strip()
            elif line.startswith('[+]'):
                j['step_text'] = line[3:].strip()
            elif WHISPER_PROGRESS.search(line):
                j['step_text'] = '음성을 글자로 바꾸는 중: ' + line.strip()
            elif line.strip().startswith('MP4:'):
                j['step_text'] = '기사별 MP4 만드는 중: ' + line.strip()[4:].strip()

    def default_runner(self, q, j):
        """web/cut_file.py 를 따로 실행하고, 한 줄씩 읽어 진행 상황을 갱신합니다."""
        o = j['options']
        cmd = [sys.executable, '-u', str(WEB / 'cut_file.py')]
        cmd += ['--file', j['upload']] if j['source'] == 'upload' else ['--url', j['url']]
        cmd += ['--title', j['title'], '--program', o['program'], '--stt', o['stt'],
                '--whisper-model', o['whisper_model']]
        if o.get('date'):
            cmd += ['--date', o['date']]
        if o.get('vision'):
            cmd.append('--vision')
        cmd += ['--section', o.get('section') or 'auto']
        if not o.get('ocr', True):
            cmd.append('--no-ocr')
        if j.get('script'):
            cmd += ['--script', j['script']]
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONUNBUFFERED='1')
        flags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        proc = subprocess.Popen(cmd, cwd=str(V4), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, creationflags=flags)
        with self.lock:
            self.proc = proc
        result_dir = None
        logf = None
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            logf = open(LOG_DIR / f'job_{j["id"]}.log', 'a', encoding='utf-8')
        except OSError:
            pass
        buf = b''
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, 'read1') else proc.stdout.read(1)
            if not chunk:
                break
            buf += chunk
            while True:
                m = re.search(rb'\r\n|\n|\r', buf)
                if not m:
                    break
                line, buf = decode(buf[:m.start()]), buf[m.end():]
                if not line.strip():
                    continue
                if line.startswith('RESULT_DIR='):
                    result_dir = Path(line[len('RESULT_DIR='):].strip())
                    continue
                self.add_line(j, line)
                if logf:
                    logf.write(line + '\n')
                    logf.flush()
        if buf.strip():
            self.add_line(j, decode(buf))
        code = proc.wait()
        if logf:
            logf.close()
        with self.lock:
            self.proc = None
        return code, result_dir


def percent(j):
    if j['state'] == 'done':
        return 100
    if j['state'] != 'running':
        return 0
    total = max(1, int(j.get('total') or 12))
    return max(1, min(99, round(int(j.get('step') or 0) / (total + 1) * 100)))


def last_error(log):
    for line in reversed(log):
        if '[실패]' in line or 'Error' in line or '오류' in line:
            return line.strip()[:300]
    return None


def decode(b):
    try:
        return b.decode('utf-8')
    except UnicodeDecodeError:
        return b.decode('cp949', 'replace')


def kill_tree(proc):
    if os.name == 'nt':     # ffmpeg, yt-dlp 같은 자식 프로그램까지
        subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], capture_output=True,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    else:
        proc.terminate()


def make_zip(result_dir, dest, title):
    """기사별 MP4 + 표(report.md) + 확인 목록(review.csv) 을 zip 하나로."""
    if not result_dir or not Path(result_dir).is_dir():
        raise RuntimeError('결과 폴더를 찾지 못했습니다.')
    result_dir = Path(result_dir)
    mp4s = sorted((result_dir / 'mp4').glob('*.mp4'))
    if not mp4s:
        raise RuntimeError('잘린 MP4가 하나도 없습니다. 기록(로그)을 확인해 주세요.')
    folder = safe_name(title) or 'clips'
    tmp = dest.with_suffix('.part')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in mp4s:
            z.write(p, f'{folder}/{p.name}')
        for name in ('report.md', 'review.csv', 'captions.csv', 'script.csv', 'items.json'):
            if (result_dir / name).is_file():
                z.write(result_dir / name, f'{folder}/{name}')
    os.replace(tmp, dest)
    return dest, len(mp4s)


def safe_name(text):
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]+', '', str(text or '')).strip(' .')[:60]


def youtube_ok(url):
    return bool(re.search(r'(?:v=|youtu\.be/|/live/|/shorts/|/embed/)[A-Za-z0-9_-]{11}', url or '')) \
        or bool(re.fullmatch(r'[A-Za-z0-9_-]{11}', (url or '').strip()))


def clean_options(q):
    stt = q.get('stt') or 'whisper'
    model = q.get('whisper_model') or load_settings().get('whisper_model') or 'small'
    program = q.get('program') or '8news'
    date = (q.get('date') or '').strip()
    if stt not in ('whisper', 'youtube'):
        raise ValueError('자막 방식이 이상합니다.')
    if model not in WHISPER_MODELS:
        raise ValueError('whisper 크기가 이상합니다.')
    if program not in PROGRAMS:
        raise ValueError('방송 종류가 이상합니다.')
    section = q.get('section') or 'auto'
    if section not in SECTIONS:
        raise ValueError('자를 범위가 이상합니다.')
    if date and not re.fullmatch(r'20\d\d-[01]\d-[0-3]\d', date):
        raise ValueError('날짜는 2026-12-14 모양으로 적어 주세요.')
    return {'stt': stt, 'whisper_model': model, 'program': program, 'date': date, 'section': section,
            'vision': q.get('vision') in ('1', 'true', 'on', True),
            'ocr': q.get('ocr', '1') in ('1', 'true', 'on', True)}


def lan_addresses():
    ips = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('10.255.255.255', 1))        # 실제로 보내지는 않음, 이 PC의 망 주소만 알아냄
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith('127.'))


# ================================================================ 웹 서버
class Server(ThreadingHTTPServer):
    daemon_threads = True
    queue: Queue = None
    sessions: dict = None
    fails: dict = None

    def handle_error(self, request, client_address):
        import traceback
        if isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        server_log('요청 처리 오류:\n' + traceback.format_exc())


class Handler(BaseHTTPRequestHandler):
    server_version = 'AutoCutWeb'
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        pass

    # ---- 보내기
    def _send(self, code, body, ctype='application/json; charset=utf-8', extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode('utf-8')
        elif isinstance(body, str):
            body = body.encode('utf-8')
        try:
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def _drain(self):
        n = int(self.headers.get('Content-Length') or 0)
        while n > 0:
            got = self.rfile.read(min(n, 1 << 20))
            if not got:
                break
            n -= len(got)

    # ---- 로그인
    def _session(self):
        m = re.search(r'(?:^|;\s*)autocut=([A-Za-z0-9_-]+)', self.headers.get('Cookie') or '')
        if not m:
            return None
        exp = self.server.sessions.get(m.group(1))
        if not exp or exp < time.time():
            return None
        return m.group(1)

    def _authed(self, post=False):
        if not self._session():
            return False
        # 다른 웹사이트가 몰래 버튼을 누르지 못하게: 이 페이지의 스크립트만 붙이는 표시
        return not post or self.headers.get('X-AutoCut') == '1'

    def _login(self, form):
        ip = self.client_address[0]
        fails = self.server.fails
        count, until = fails.get(ip, (0, 0))
        if until > time.time():
            return self._send(429, {'ok': False, 'error': '비밀번호를 여러 번 틀려서 5분 동안 막혔습니다.'})
        if not check_password(str(form.get('password') or '')):
            time.sleep(1)
            count += 1
            fails[ip] = (0, time.time() + 300) if count >= 8 else (count, 0)
            server_log(f'로그인 실패 {ip}')
            return self._send(200, {'ok': False, 'error': '비밀번호가 틀렸습니다.'})
        fails.pop(ip, None)
        token = secrets.token_urlsafe(32)
        self.server.sessions[token] = time.time() + SESSION_HOURS * 3600
        server_log(f'로그인 {ip}')
        return self._send(200, {'ok': True}, extra={
            'Set-Cookie': f'autocut={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_HOURS * 3600}'})

    # ---- GET
    def do_GET(self):
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path in ('/', '/index.html'):
            html = (WEB / 'index.html').read_text(encoding='utf-8')
            return self._send(200, html, 'text/html; charset=utf-8', {
                'Content-Security-Policy': "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                           "script-src 'self' 'unsafe-inline'; img-src 'self' data:"})
        if url.path == '/api/me':
            return self._send(200, {'login': bool(self._session()),
                                    'password_set': bool(load_settings().get('password'))})
        if not self._authed():
            return self._send(401, {'error': 'login'})
        queue = self.server.queue
        if url.path == '/api/jobs':
            disk = shutil.disk_usage(queue.base)
            return self._send(200, {'jobs': queue.public(), 'free_gb': round(disk.free / 1e9, 1),
                                    'whisper_models': WHISPER_MODELS,
                                    'whisper_default': load_settings().get('whisper_model') or 'small'})
        if url.path == '/api/log':
            log = queue.log_of(q.get('id', ''))
            if log is None:
                return self._send(404, {'error': 'not found'})
            return self._send(200, '\n'.join(log), 'text/plain; charset=utf-8')
        if url.path == '/api/download':
            j = queue.get(q.get('id', ''))
            if not j or not j.get('zip') or not Path(j['zip']).is_file():
                return self._send(404, {'error': '아직 결과가 없습니다.'})
            return self._send_file(Path(j['zip']), (safe_name(j['title']) or j['id']) + '_기사클립.zip')
        return self._send(404, {'error': 'not found'})

    def _send_file(self, path, name):
        size = path.stat().st_size
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'application/zip')
            self.send_header('Content-Length', str(size))
            self.send_header('Content-Disposition',
                             f"attachment; filename=\"clips.zip\"; filename*=UTF-8''{quote(name)}")
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            with path.open('rb') as f:
                shutil.copyfileobj(f, self.wfile, 1 << 20)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    # ---- POST
    def do_POST(self):
        url = urlsplit(self.path)
        if url.path == '/api/upload':
            return self._upload(url)
        if url.path == '/api/script':
            return self._script()
        n = int(self.headers.get('Content-Length') or 0)
        if n > 100_000:
            self._drain()
            return self._send(413, {'ok': False, 'error': '너무 큽니다.'})
        try:
            form = json.loads(self.rfile.read(n).decode('utf-8') or '{}') if n else {}
        except ValueError:
            return self._send(400, {'ok': False, 'error': '요청 모양이 이상합니다.'})
        if url.path == '/api/login':
            return self._login(form)
        if url.path == '/api/logout':
            tok = self._session()
            if tok:
                self.server.sessions.pop(tok, None)
            return self._send(200, {'ok': True}, extra={'Set-Cookie': 'autocut=; Path=/; Max-Age=0'})
        if not self._authed(post=True):
            return self._send(401, {'ok': False, 'error': '다시 로그인해 주세요.'})
        queue = self.server.queue
        try:
            if url.path == '/api/youtube':
                link = str(form.get('url') or '').strip()
                if not youtube_ok(link):
                    raise ValueError('유튜브 주소가 아닌 것 같습니다. 예: https://www.youtube.com/watch?v=XXXXXXXXXXX')
                opts = clean_options(form)
                title = safe_name(form.get('title')) or link
                job = queue.add('youtube', opts, title, url=link, script=queue.script_path(form.get('script')))
                return self._send(200, {'ok': True, 'id': job['id']})
            if url.path == '/api/cancel':
                return self._send(200, {'ok': queue.cancel(str(form.get('id')))})
            if url.path == '/api/delete':
                queue.delete(str(form.get('id')))
                return self._send(200, {'ok': True})
        except (ValueError, OSError) as e:
            return self._send(200, {'ok': False, 'error': str(e)})
        return self._send(404, {'error': 'not found'})

    def _script(self):
        """앵커 원고(.txt) 내용을 받아 저장하고, 기사가 몇 개인지 알려 줍니다."""
        n = int(self.headers.get('Content-Length') or 0)
        if not self._authed(post=True) or n > MAX_SCRIPT:
            self._drain()
            if n > MAX_SCRIPT:
                return self._send(200, {'ok': False, 'error': '원고 파일이 너무 큽니다. 글자만 있는 .txt 인지 봐 주세요.'})
            return self._send(401, {'ok': False, 'error': '다시 로그인해 주세요.'})
        sys.path.insert(0, str(PG))
        import anchor_script
        path = self.server.queue.uploads / f'script_{time.strftime("%Y%m%d_%H%M%S")}_{secrets.token_hex(3)}.txt'
        try:
            path.write_bytes(self.rfile.read(n))
            count = len(anchor_script.stories(anchor_script.read_text(path)))
            if not count:
                raise ValueError('원고에서 기사를 찾지 못했습니다. 기사 사이에 @@@@@@ 가 있는 .txt 파일인지 봐 주세요.')
        except (OSError, ValueError) as e:
            path.unlink(missing_ok=True)
            return self._send(200, {'ok': False, 'error': str(e)})
        return self._send(200, {'ok': True, 'script': path.name, 'count': count})

    def _upload(self, url):
        """브라우저가 파일 내용을 그대로 보냅니다 (옵션은 주소 뒤 ?에). 조금씩 디스크에 씁니다."""
        if not self._authed(post=True):
            self._drain()
            return self._send(401, {'ok': False, 'error': '다시 로그인해 주세요.'})
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        queue = self.server.queue
        try:
            n = int(self.headers.get('Content-Length') or 0)
            name = unquote(q.get('name') or '')
            ext = Path(name).suffix.lower()
            if ext not in VIDEO_EXT:
                raise ValueError('영상 파일만 올릴 수 있습니다 (mp4, mkv, mov, ts, mxf ...).')
            if n <= 0:
                raise ValueError('빈 파일입니다.')
            free = shutil.disk_usage(queue.base).free
            if n * 2 + 5e9 > free:   # 원본 + 잘린 MP4 + 여유
                raise ValueError(f'자료 폴더 디스크 공간이 모자랍니다 (남은 공간 {free / 1e9:.0f}GB). 오래된 작업을 지워 주세요.')
            opts = clean_options(q)
            script = queue.script_path(q.get('script'))
            if opts['stt'] == 'youtube':
                opts['stt'] = 'whisper'
        except ValueError as e:
            self._drain()
            return self._send(200, {'ok': False, 'error': str(e)})
        dest = queue.uploads / f'{time.strftime("%Y%m%d_%H%M%S")}_{secrets.token_hex(3)}{ext}'
        part = dest.with_suffix(ext + '.part')
        left = n
        try:
            with part.open('wb') as f:
                while left > 0:
                    chunk = self.rfile.read(min(left, 4 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            if left:
                raise ConnectionError('올리는 중에 끊겼습니다.')
            os.replace(part, dest)
        except (OSError, ConnectionError) as e:
            part.unlink(missing_ok=True)
            server_log(f'올리기 실패 {name}: {e!r}')
            return self._send(200, {'ok': False, 'error': f'올리기 실패: {e}'})
        title = safe_name(q.get('title')) or safe_name(Path(name).stem) or dest.stem
        if not opts['date']:
            m = re.search(r'(20\d\d)[-._]?([01]\d)[-._]?([0-3]\d)', name)
            opts['date'] = f'{m.group(1)}-{m.group(2)}-{m.group(3)}' if m else ''
        job = queue.add('upload', opts, title, upload=dest, script=script)
        server_log(f'올림 {self.client_address[0]} {name} {n / 1e9:.2f}GB → {job["id"]}')
        return self._send(200, {'ok': True, 'id': job['id']})


def make_server(host, port, queue):
    server = Server((host, port), Handler)
    server.queue, server.sessions, server.fails = queue, {}, {}
    return server


def main(argv=None):
    ap = argparse.ArgumentParser(description='AUTO_CUT 웹 페이지')
    ap.add_argument('--host', default='0.0.0.0', help='0.0.0.0 = 같은 망의 다른 컴퓨터에서도 접속')
    ap.add_argument('--port', type=int, default=8800)
    ap.add_argument('--set-password', action='store_true', help='비밀번호 정하기/바꾸기')
    ap.add_argument('--has-password', action='store_true', help='비밀번호가 있으면 0, 없으면 1 (bat 파일용)')
    ap.add_argument('--whisper-model', choices=WHISPER_MODELS, help='기본 whisper 크기 저장')
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass
    if a.has_password:
        return 0 if load_settings().get('password') else 1
    if a.whisper_model:
        s = load_settings()
        s['whisper_model'] = a.whisper_model
        save_settings(s)
        print(f'기본 whisper 크기를 {a.whisper_model} 로 저장했습니다.')
        if not a.set_password:
            return 0
    if a.set_password:
        while True:
            p1 = getpass.getpass('새 비밀번호 (화면에 안 보여요, 4글자 이상): ')
            p2 = getpass.getpass('한 번 더: ')
            if p1 != p2:
                print('두 번 적은 것이 다릅니다. 다시 해 주세요.')
                continue
            try:
                set_password(p1)
            except ValueError as e:
                print(e)
                continue
            print('[완료] 비밀번호를 저장했습니다.')
            return 0
    if not load_settings().get('password'):
        print('[실패] 아직 비밀번호가 없습니다. web_setup.bat 을 먼저 더블클릭해 주세요.')
        return 2
    try:
        root = data_root()
    except Exception as e:  # noqa: BLE001
        print(f'[실패] playlist_gold/config.json 을 읽지 못했습니다: {e}')
        return 2
    queue = Queue(root / 'web')
    threading.Thread(target=queue.worker, daemon=True).start()
    try:
        server = make_server(a.host, a.port, queue)
    except OSError as e:
        print(f'[실패] {a.port}번 포트를 쓸 수 없습니다 ({e}). 이미 켜져 있는지 확인해 주세요.')
        return 2
    print('=' * 64)
    print(' AUTO_CUT 웹 페이지가 켜졌습니다.')
    print(f' 이 PC에서:        http://127.0.0.1:{a.port}/')
    for ip in lan_addresses():
        print(f' 다른 컴퓨터에서:  http://{ip}:{a.port}/')
    print(f' 자료 폴더: {queue.base}')
    print(' 이 검은 창을 닫으면 웹 페이지도 꺼집니다.')
    print('=' * 64, flush=True)
    server_log(f'웹 켜짐 {a.host}:{a.port}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server_log('웹 꺼짐')
        with queue.lock:
            proc = queue.proc
        if proc is not None and proc.poll() is None:
            kill_tree(proc)
        server.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
