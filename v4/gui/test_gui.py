# -*- coding: utf-8 -*-
# ruff: noqa: E501  (한글 안내 문장이 길어서)
"""GUI 서버 시험 (네트워크·GPU 필요 없음).

  python -m unittest gui.test_gui -v      (v4 폴더에서)
"""
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import app  # noqa: E402


class FakeLLM(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.headers.get('Authorization') != 'Bearer secret-1':
            self.send_response(401)
            self.end_headers()
            return
        body = json.dumps({'data': [{'id': 'qwen3-32b'}, {'id': 'nemotron'}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class EnvTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = Path(self.tmp.name) / '.env'
        self.p = mock.patch.object(app, 'env_path', lambda: self.env)
        self.p.start()

    def tearDown(self):
        self.p.stop()
        self.tmp.cleanup()

    def test_update_keeps_comments_and_other_keys(self):
        old = '# 주석\nLLM_HOST=1.2.3.4\nLLM_NEMOTRON_PORT=8081\nLLM_HOST=dup\n'
        new = app.update_env_text(old, {'LLM_HOST': '10.0.0.5', 'LLM_PORT': '9000'})
        self.assertEqual(new, '# 주석\nLLM_HOST=10.0.0.5\nLLM_NEMOTRON_PORT=8081\nLLM_PORT=9000\n')

    def test_save_never_returns_key_and_blank_keeps_it(self):
        s = app.save_env_settings({'host': 'http://192.168.0.50/', 'port': '8080', 'api_key': 'secret-1', 'model': 'm1'})
        self.assertNotIn('secret-1', json.dumps(s))
        self.assertTrue(s['api_key_set'])
        self.assertEqual((s['host'], s['port'], s['model']), ('192.168.0.50', '8080', 'm1'))
        app.save_env_settings({'host': '192.168.0.51', 'port': '8080', 'api_key': '', 'model': ''})
        self.assertIn('LLM_API_KEY=secret-1', self.env.read_text(encoding='utf-8'))
        self.assertIn('LLM_HOST=192.168.0.51', self.env.read_text(encoding='utf-8'))

    def test_save_reads_cp949_file(self):
        self.env.write_bytes('# 한글 주석\nLLM_API_KEY=k\n'.encode('cp949'))
        app.save_env_settings({'host': 'h', 'port': '1'})
        text = self.env.read_text(encoding='utf-8')
        self.assertIn('# 한글 주석', text)
        self.assertIn('LLM_API_KEY=k', text)

    def test_bad_values_rejected(self):
        for form in ({'port': 'abc'}, {'host': 'a b'}, {'host': 'x', 'api_key': 'a\nLLM_HOST=evil'}):
            with self.assertRaises(ValueError):
                app.save_env_settings(form)

    def test_fetch_models_uses_saved_key(self):
        srv = HTTPServer(('127.0.0.1', 0), FakeLLM)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            port = str(srv.server_address[1])
            app.save_env_settings({'host': '127.0.0.1', 'port': port, 'api_key': 'secret-1'})
            r = app.fetch_models({'host': '', 'port': '', 'api_key': ''})
            self.assertEqual(r, {'ok': True, 'models': ['qwen3-32b', 'nemotron']})
            r = app.fetch_models({'api_key': 'wrong'})
            self.assertFalse(r['ok'])
            self.assertIn('401', r['error'])
        finally:
            srv.shutdown()


class ToolTests(unittest.TestCase):
    def test_tool_command(self):
        tool = {'script': 'x.py', 'args': ['run'], 'fields': [
            {'name': 'limit', 'type': 'text', 'flag': '--limit'},
            {'name': 'program', 'type': 'select', 'flag': '--program', 'options': ['8news', 'morningwide']},
            {'name': 'force', 'type': 'checkbox', 'flag': '--force'},
            {'name': 'empty', 'type': 'text', 'flag': '--empty'}]}
        cmd = app.tool_command(tool, {'limit': '5', 'program': '8news', 'force': True, 'empty': ''})
        self.assertEqual(cmd[3:], ['run', '--limit', '5', '--program', '8news', '--force'])
        with self.assertRaises(ValueError):
            app.tool_command(tool, {'program': 'rm'})
        with self.assertRaises(ValueError):
            app.tool_command(tool, {'limit': '--config=evil'})


class RealToolFilesTests(unittest.TestCase):
    def test_shipped_tool_buttons_point_to_real_scripts(self):
        tools = {t['id']: t for t in app.load_tools()}
        self.assertEqual(set(tools), {'clip_download', 'head_tail', 'understand_cut', 'filler_add', 'learn_cases'})
        for t in tools.values():
            self.assertNotIn('error', t)
        cmd = app.tool_command(tools['head_tail'], {'limit': '50', 'force': True})
        self.assertTrue(cmd[2].endswith('clip_rules.py'))
        self.assertEqual(cmd[3:], ['all', '--limit', '50', '--force'])
        cmd = app.tool_command(tools['clip_download'], {'limit': '100'})
        self.assertEqual(cmd[3:], ['download', '--roles', 'clip', '--limit', '100'])
        cmd = app.tool_command(tools['understand_cut'], {'video': 'SpML_ALR200', 'no_vision': True})
        self.assertTrue(cmd[2].endswith('understand_cut.py'))
        self.assertEqual(cmd[3:], ['run', '--video', 'SpML_ALR200', '--no-vision'])


class BrowserTests(unittest.TestCase):
    def test_opens_chrome_detached_not_default_handler(self):
        chrome, edge = Path('C:/PF/chrome.exe'), Path('C:/PF/msedge.exe')
        with mock.patch.object(app.os, 'name', 'nt'), \
                mock.patch.object(app, 'browser_candidates', lambda: [chrome, edge]), \
                mock.patch.object(app.subprocess, 'Popen') as popen, \
                mock.patch.object(app, 'webbrowser') as wb, mock.patch.object(app, 'server_log'):
            self.assertEqual(app.open_browser('http://127.0.0.1:1/'), str(chrome))
            self.assertEqual(app.open_browser('http://127.0.0.1:1/', 'edge'), str(edge))
        self.assertFalse(wb.open.called)
        args, kw = popen.call_args
        self.assertEqual(args[0], [str(edge), '--new-window', 'http://127.0.0.1:1/'])
        self.assertTrue(kw['creationflags'] & 0x8)     # DETACHED_PROCESS: 검은 창과 떨어짐


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tools = Path(cls.tmp.name) / 'tools'
        tools.mkdir()
        script = Path(cls.tmp.name) / 'hello_tool.py'
        script.write_text('import sys,time\nprint("[1/2] 안녕", flush=True)\nfor i in range(3):\n'
                          '    print(f"{i}%", end="\\r", flush=True)\nprint("[성공] " + " ".join(sys.argv[1:]))\n',
                          encoding='utf-8')
        (tools / 'hello.json').write_text(json.dumps({
            'title': '시험 도구', 'script': 'hello_tool.py', 'args': ['a'],
            'fields': [{'name': 'n', 'type': 'text', 'flag': '--n'}]}), encoding='utf-8')
        (tools / 'head_tail.json').write_text(json.dumps({'title': 'ht', 'script': 'missing.py'}), encoding='utf-8')
        cls.patches = [mock.patch.object(app, 'TOOLS_DIR', tools), mock.patch.object(app, 'V4', Path(cls.tmp.name)),
                       mock.patch.object(app, 'LOG_DIR', Path(cls.tmp.name) / 'logs'),
                       mock.patch.object(app, 'env_path', lambda: Path(cls.tmp.name) / '.env')]
        for p in cls.patches:
            p.start()
        cls.srv = app.Server(('127.0.0.1', 0), app.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f'http://127.0.0.1:{cls.srv.server_address[1]}'

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        for p in cls.patches:
            p.stop()
        cls.tmp.cleanup()

    def req(self, path, body=None, token=True):
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(self.base + path, data=data, method='POST' if data is not None else 'GET')
        if token:
            r.add_header('X-Token', app.TOKEN)
        with urllib.request.urlopen(r, timeout=10) as resp:
            return json.loads(resp.read().decode())

    def test_page_has_token(self):
        with urllib.request.urlopen(self.base + '/', timeout=10) as r:
            self.assertIn(app.TOKEN, r.read().decode())

    def test_post_without_token_refused(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.req('/api/stop', {}, token=False)
        self.assertEqual(e.exception.code, 403)

    def test_state_and_tools(self):
        s = self.req('/api/state')
        tools = {t['id']: t for t in s['tools']}
        self.assertNotIn('error', tools['hello'])
        self.assertIn('error', tools['head_tail'])
        self.assertNotIn('api_key', json.dumps(s['llm']).replace('api_key_set', ''))

    def test_run_tool_and_read_log(self):
        r = self.req('/api/run/tool:hello', {'n': '7'})
        self.assertTrue(r['ok'], r)
        for _ in range(100):
            j = self.req('/api/job?since=0')
            if not j['running'] and j['code'] is not None:
                break
            time.sleep(0.1)
        text = '\n'.join(j['lines'])
        self.assertEqual(j['code'], 0, text)
        self.assertIn('[1/2] 안녕', text)
        self.assertIn('[성공] a --n 7', text)
        self.assertNotIn('0%', text)      # \r 진행표시는 덮어써짐
        self.assertIn('잘 끝났습니다', text)
        logs = Path(self.tmp.name) / 'logs'
        job_logs = [f for f in logs.glob('*.log') if f.name != 'gui_server.log']
        self.assertTrue(job_logs)
        saved = max(job_logs).read_text(encoding='utf-8')
        self.assertIn('[성공] a --n 7', saved)
        self.assertIn('작업 끝', (logs / 'gui_server.log').read_text(encoding='utf-8'))

    def test_browser_hangup_is_quiet(self):
        h = app.Handler.__new__(app.Handler)
        with mock.patch.object(app.Handler, '_write', side_effect=ConnectionAbortedError(10053, 'aborted')):
            h._send(200, {'ok': True})      # 예외가 밖으로 나오지 않아야 함

    def test_unknown_action(self):
        self.assertFalse(self.req('/api/run/rm', {})['ok'])
        self.assertFalse(self.req('/api/open', {'run': '../x', 'name': 'folder'})['ok'])


if __name__ == '__main__':
    unittest.main()
