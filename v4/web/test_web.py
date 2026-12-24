# -*- coding: utf-8 -*-
# ruff: noqa: E501
"""웹 페이지 시험 (네트워크·GPU·LLM 필요 없음. 진짜 자르기 대신 가짜 일꾼을 씁니다).

  python -m unittest web.test_web -v      (v4 폴더에서)
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'playlist_gold'))
import cut_file  # noqa: E402
import server  # noqa: E402


def fake_runner(q, j):
    """진짜 자르기 대신: 단계 줄을 몇 개 찍고 mp4 2개짜리 결과 폴더를 만듭니다."""
    out = q.base / 'fake_out' / j['id']
    (out / 'mp4').mkdir(parents=True, exist_ok=True)
    for k in range(1, 13):
        q.add_line(j, f'[{k}/12] 단계 {k}')
        if j.get('cancel'):
            return 1, None
        time.sleep(0.01)
    q.add_line(j, '3:30 / 40:12 (9%) · 남은 시간 약 11:20')
    q.add_line(j, '3:40 / 40:12 (10%) · 남은 시간 약 11:00')
    (out / 'mp4' / '01_00010_첫기사.mp4').write_bytes(b'a' * 100)
    (out / 'mp4' / '02_00200_둘째.mp4').write_bytes(b'b' * 100)
    (out / 'report.md').write_text('# 표', encoding='utf-8')
    if 'fail' in j['title']:
        q.add_line(j, '[실패] 일부러 실패')
        return 1, None
    return 0, out


class WebTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.settings = mock.patch.object(server, 'SETTINGS_FILE', self.tmp / 'web_settings.json')
        self.logs = mock.patch.object(server, 'LOG_DIR', self.tmp / 'logs')
        self.settings.start()
        self.logs.start()
        server.set_password('pass1234')
        self.q = server.Queue(self.tmp / 'web', runner=fake_runner)
        threading.Thread(target=self.q.worker, daemon=True).start()
        self.srv = server.make_server('127.0.0.1', 0, self.q)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f'http://127.0.0.1:{self.srv.server_address[1]}'
        self.cookie = None

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.settings.stop()
        self.logs.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def req(self, path, body=None, raw=None, marker=True, method=None):
        headers = {}
        if self.cookie:
            headers['Cookie'] = self.cookie
        if marker:
            headers['X-AutoCut'] = '1'
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers['Content-Type'] = 'application/json'
        if raw is not None:
            data = raw
            headers['Content-Type'] = 'application/octet-stream'
        r = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, resp.read(), resp.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers

    def login(self):
        code, body, headers = self.req('/api/login', {'password': 'pass1234'})
        self.assertTrue(json.loads(body)['ok'])
        self.cookie = headers['Set-Cookie'].split(';')[0]

    def wait_state(self, job_id, states, timeout=10):
        end = time.time() + timeout
        while time.time() < end:
            j = next(j for j in json.loads(self.req('/api/jobs')[1])['jobs'] if j['id'] == job_id)
            if j['state'] in states:
                return j
            time.sleep(0.05)
        self.fail(f'{job_id} did not reach {states}: {j}')

    def test_page_and_login(self):
        code, body, _ = self.req('/')
        self.assertEqual(code, 200)
        self.assertIn('AUTO_CUT', body.decode())
        self.assertEqual(self.req('/api/jobs')[0], 401)
        me = json.loads(self.req('/api/me')[1])
        self.assertEqual(me, {'login': False, 'password_set': True})
        with mock.patch.object(server.time, 'sleep'):
            code, body, _ = self.req('/api/login', {'password': 'wrong'})
        self.assertFalse(json.loads(body)['ok'])
        self.login()
        self.assertTrue(json.loads(self.req('/api/me')[1])['login'])
        self.assertEqual(self.req('/api/jobs')[0], 200)

    def test_lockout_after_many_failures(self):
        with mock.patch.object(server.time, 'sleep'):
            for _ in range(8):
                self.req('/api/login', {'password': 'wrong'})
            code, _, _ = self.req('/api/login', {'password': 'pass1234'})
        self.assertEqual(code, 429)

    def test_post_needs_marker_header(self):
        self.login()
        code, _, _ = self.req('/api/youtube', {'url': 'https://youtu.be/abcdefghijk'}, marker=False)
        self.assertEqual(code, 401)

    def test_upload_runs_and_zip_downloads(self):
        code, _, _ = self.req('/api/upload?name=a.mp4', raw=b'x' * 10)
        self.assertEqual(code, 401)
        self.login()
        code, body, _ = self.req('/api/upload?name=notes.txt', raw=b'x' * 10)
        self.assertIn('영상 파일만', json.loads(body)['error'])
        code, body, _ = self.req('/api/upload?name=' + urllib.request.quote('8뉴스_20261213.mp4') + '&whisper_model=medium&program=8news',
                                 raw=b'v' * 5000)
        d = json.loads(body)
        self.assertTrue(d['ok'], d)
        j = self.wait_state(d['id'], ('done', 'failed'))
        self.assertEqual(j['state'], 'done', j)
        self.assertEqual(j['items'], 2)
        self.assertEqual(j['title'], '8뉴스_20261213')
        self.assertEqual(j['options']['date'], '2026-12-13')
        self.assertEqual(j['options']['whisper_model'], 'medium')
        self.assertEqual(j['options']['section'], 'auto')
        code, body, _ = self.req('/api/upload?name=a.mp4&section=everything', raw=b'v' * 10)
        self.assertIn('자를 범위', json.loads(body)['error'])
        job = self.q.get(d['id'])
        self.assertEqual(Path(job['upload']).stat().st_size, 5000)
        log = self.req('/api/log?id=' + d['id'])[1].decode()
        self.assertEqual(log.count('(9%)') + log.count('(10%)'), 1)   # 진행 줄은 덮어씀
        code, body, headers = self.req('/api/download?id=' + d['id'])
        self.assertEqual(code, 200)
        self.assertIn("filename*=UTF-8''", headers['Content-Disposition'])
        zpath = self.tmp / 'got.zip'
        zpath.write_bytes(body)
        with zipfile.ZipFile(zpath) as z:
            names = sorted(z.namelist())
        self.assertEqual(names, ['8뉴스_20261213/01_00010_첫기사.mp4', '8뉴스_20261213/02_00200_둘째.mp4',
                                 '8뉴스_20261213/report.md'])
        # 지우기: 원본과 zip 이 없어짐
        self.assertTrue(json.loads(self.req('/api/delete', {'id': d['id']})[1])['ok'])
        self.assertFalse(Path(job['upload']).exists())
        self.assertFalse(Path(job['zip']).exists())

    def test_script_upload_goes_with_the_job(self):
        self.assertEqual(self.req('/api/script', raw=b'x')[0], 401)
        self.login()
        d = json.loads(self.req('/api/script', raw='원고가 비슷하지만 나눔 표시도 없고 짧음'.encode('cp949')[:10])[1])
        self.assertFalse(d['ok'])
        text = '@@@@@@\n첫 번째 기사의 앵커 원고 문장입니다.\n@@@@@@\n두 번째 기사의 앵커 원고 문장입니다.'
        d = json.loads(self.req('/api/script', raw=text.encode('cp949'))[1])
        self.assertEqual((d['ok'], d['count']), (True, 2))
        bad = json.loads(self.req('/api/upload?name=a.mp4&script=../jobs.json', raw=b'v' * 10)[1])
        self.assertIn('원고', bad['error'])
        up = json.loads(self.req('/api/upload?name=a.mp4&ocr=0&script=' + d['script'], raw=b'v' * 10)[1])
        j = self.wait_state(up['id'], ('done', 'failed'))
        self.assertFalse(j['options']['ocr'])
        script = Path(self.q.get(up['id'])['script'])
        self.assertEqual(script.read_bytes(), text.encode('cp949'))
        self.req('/api/delete', {'id': up['id']})
        self.assertFalse(script.exists())

    def test_failure_shows_error(self):
        self.login()
        d = json.loads(self.req('/api/upload?name=a.mp4&title=fail_me', raw=b'v' * 10)[1])
        j = self.wait_state(d['id'], ('done', 'failed'))
        self.assertEqual(j['state'], 'failed')
        self.assertIn('일부러 실패', j['error'])

    def test_youtube_queue_and_cancel(self):
        self.login()
        d = json.loads(self.req('/api/youtube', {'url': 'notaurl'})[1])
        self.assertFalse(d['ok'])
        block = threading.Event()
        started = threading.Event()

        def slow(q, j):
            started.set()
            block.wait(5)
            return fake_runner(q, j)
        self.q.runner = slow
        a = json.loads(self.req('/api/youtube', {'url': 'https://www.youtube.com/watch?v=abcdefghijk', 'stt': 'youtube'})[1])
        started.wait(5)
        b = json.loads(self.req('/api/youtube', {'url': 'https://youtu.be/abcdefghij2'})[1])
        jobs = {j['id']: j for j in json.loads(self.req('/api/jobs')[1])['jobs']}
        self.assertEqual(jobs[a['id']]['state'], 'running')
        self.assertEqual(jobs[a['id']]['options']['stt'], 'youtube')
        self.assertEqual(jobs[b['id']]['state'], 'queued')
        self.assertEqual(jobs[b['id']]['ahead'], 0)
        self.assertFalse(json.loads(self.req('/api/delete', {'id': b['id']})[1])['ok'])
        self.assertTrue(json.loads(self.req('/api/cancel', {'id': b['id']})[1])['ok'])
        block.set()
        self.assertEqual(self.wait_state(a['id'], ('done', 'failed'))['state'], 'done')
        self.assertEqual(self.wait_state(b['id'], ('cancelled',))['error'], '취소함')

    def test_restart_requeues_running_job(self):
        self.q.jobs.append({'id': 'x1', 'state': 'running', 'log': [], 'title': 't'})
        self.q.save()
        q2 = server.Queue(self.tmp / 'web', runner=fake_runner)
        self.assertEqual(q2.get('x1')['state'], 'queued')


class CutFileTest(unittest.TestCase):
    def test_helpers(self):
        self.assertEqual(cut_file.youtube_id('https://www.youtube.com/watch?v=SpML_ALR200&t=3'), 'SpML_ALR200')
        self.assertEqual(cut_file.youtube_id('https://youtu.be/SpML_ALR200'), 'SpML_ALR200')
        self.assertEqual(cut_file.youtube_id('https://www.youtube.com/live/SpML_ALR200?si=x'), 'SpML_ALR200')
        self.assertIsNone(cut_file.youtube_id('https://example.com'))
        self.assertEqual(cut_file.guess_date('KBC8뉴스_20261213_final.mp4'), '2026-12-13')
        self.assertEqual(cut_file.guess_date('2026-12-01 방송'), '2026-12-01')
        a = argparse.Namespace(program='8news', stt='youtube', whisper_model='small', vision=False)
        args = cut_file.build_run_args('up_x', a, None)
        self.assertEqual(args[:3], ['run', '--video', 'up_x'])
        self.assertIn('--no-vision', args)
        self.assertEqual(args[args.index('--stt') + 1], 'subtitle')
        for flag in ('--mp4', '--no-compare', '--no-learn'):
            self.assertIn(flag, args)
        self.assertEqual(args[args.index('--section') + 1], 'auto')          # 기본: 온에어면 광주뉴스만
        a.section = 'local'
        args = cut_file.build_run_args('up_x', a, None)
        self.assertEqual(args[args.index('--section') + 1], 'local')

    def test_file_id_is_stable_and_valid(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'a.mp4'
            p.write_bytes(b'z' * 1000)
            vid = cut_file.file_video_id(p)
            self.assertEqual(vid, cut_file.file_video_id(p))
            import re
            self.assertRegex(vid, r'^[A-Za-z0-9_-]{6,20}$')   # 관리 화면 결과 목록에도 보이게
            self.assertTrue(re.match(r'^up_[0-9a-f]{12}$', vid))

    def test_prepare_broadcast_uses_uploaded_file(self):
        """understand_cut 이 쓰는 prepare_broadcast 가 재생목록 없이 올린 파일로 앵커 얼굴 단계까지 가는지."""
        import cut_one_broadcast as co
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / 'config.json'
            cfg.write_text(json.dumps({'data_root': str(Path(d) / 'data')}), encoding='utf-8')
            media = Path(d) / 'b.mp4'
            media.write_bytes(b'1')
            video = cut_file.video_entry('up_abc123abc123', media, '방송', '8news', '2026-12-13')
            seen = {}

            def stop_at_faces(config, root, v, out, window=None):
                seen['video'], seen['out'] = v, out
                raise RuntimeError('stop')
            with mock.patch.object(co, 'step_catalog', co.step_catalog), \
                    mock.patch.object(co, 'step_download', co.step_download), \
                    mock.patch.object(co, 'step_transcript', return_value={'source': 'none', 'segments': []}), \
                    mock.patch.object(co, 'step_faces', stop_at_faces):
                cut_file.install_single_video(co, video)
                args = argparse.Namespace(config=str(cfg), program='8news', video='up_abc123abc123',
                                          stt='whisper', whisper_model='small')
                with self.assertRaises(RuntimeError):
                    co.prepare_broadcast(args, total=12)
            self.assertEqual(seen['video']['local_media'], str(media))
            self.assertEqual(seen['out'], Path(d) / 'data' / 'one_test' / 'up_abc123abc123')

    @unittest.skipUnless(shutil.which('ffprobe') and shutil.which('ffmpeg'), 'needs ffmpeg')
    def test_main_passes_flags_to_understand_cut(self):
        import cut_one_broadcast as co
        import understand_cut as uc
        with tempfile.TemporaryDirectory() as d:
            media = Path(d) / '8뉴스 2026-12-10.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=64x36:d=2',
                            '-f', 'lavfi', '-i', 'anullsrc', '-t', '2', '-shortest', str(media)], check=True)
            cfg = Path(d) / 'config.json'
            cfg.write_text(json.dumps({'data_root': str(Path(d) / 'data')}), encoding='utf-8')
            got = {}

            def fake_main(argv):
                got['argv'] = argv
                got['catalog'] = co.step_catalog(None, None, '8news')
            with mock.patch.object(uc, 'main', fake_main), \
                    mock.patch.object(co, 'step_catalog', co.step_catalog), \
                    mock.patch.object(co, 'step_download', co.step_download):
                cut_file.main(['--file', str(media), '--config', str(cfg), '--stt', 'youtube', '--vision'])
            v = got['catalog']['videos'][0]
            self.assertEqual(v['broadcast_date'], '2026-12-10')
            self.assertAlmostEqual(v['duration_sec'], 2.0, delta=0.2)
            self.assertIn('--no-compare', got['argv'])
            self.assertNotIn('--no-vision', got['argv'])
            self.assertEqual(got['argv'][got['argv'].index('--stt') + 1], 'whisper')   # 파일엔 유튜브 자막 없음
            self.assertEqual(got['argv'][:2], ['--config', str(cfg)])


if __name__ == '__main__':
    unittest.main()
