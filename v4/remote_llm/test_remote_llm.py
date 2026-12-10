# -*- coding: utf-8 -*-
"""Tests with a fake llama.cpp server on localhost. No GPU, model or network needed.

  python -m unittest test_remote_llm -v
"""
import io
import json
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_llm  # noqa: E402
import infer_remote  # noqa: E402
from llm_client import LLMError, RemoteLLM, extract_json, load_settings, normalize_base_url  # noqa: E402

SEG = {'article_start_sec': 0, 'article_end_sec': 50, 'anchor_intro_end_sec': None, 'reporter_start_sec': None,
       'reporter_end_sec': None, 'title': '기사', 'type': 'news_item', 'continues_from_previous': False,
       'continues_to_next': False, 'boundary_confidence': 'high', 'evidence': 'test'}


class Fake(BaseHTTPRequestHandler):
    requests = []
    answer = json.dumps({'segments': [SEG]}, ensure_ascii=False)

    def log_message(self, *a):
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({'status': 'ok'} if self.path == '/health' else {'data': [{'id': 'fake-qwen'}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        Fake.requests.append(body)
        text = body['messages'][-1]['content']
        text = text if isinstance(text, str) else text[-1]['text']
        ans = '{"same_article": true, "reason": "x"}' if 'same_article' in text else Fake.answer
        self._send({'choices': [{'message': {'content': '<think>hmm</think>' + ans}}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 5}})


class RemoteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(('127.0.0.1', 0), Fake)
        cls.url = f'http://127.0.0.1:{cls.srv.server_port}'
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        Fake.requests.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def settings(self, **kw):
        return load_settings(None, None, {'base_url': self.url, **kw}, environ={})

    def test_normalize(self):
        self.assertEqual(normalize_base_url('192.168.0.5:8080/v1/'), 'http://192.168.0.5:8080')

    def test_profiles_and_env(self):
        cfg = self.dir / 'c.json'
        cfg.write_text(json.dumps({'base_url': 'http://a:1', 'default_profile': 'qwen',
                                   'profiles': {'qwen': {'model': 'q'}, 'nemotron': {'base_url': 'b:2', 'model': 'n'}}}))
        s = load_settings(cfg, None, environ={})
        self.assertEqual((s['base_url'], s['model'], s['profile']), ('http://a:1', 'q', 'qwen'))
        s = load_settings(cfg, 'nemotron', environ={})
        self.assertEqual((s['base_url'], s['model']), ('http://b:2', 'n'))
        s = load_settings(cfg, None, environ={'LLM_BASE_URL': 'c:3'})
        self.assertEqual(s['base_url'], 'http://c:3')
        with self.assertRaises(LLMError):
            load_settings(cfg, 'missing', environ={})

    def test_chat_strips_thinking(self):
        ans, _ = RemoteLLM(self.settings()).chat('hi')
        self.assertTrue(ans.startswith('{"segments"'))

    def test_extract_json_fenced(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {'a': 1})
        self.assertEqual(extract_json('답: {"a": 2} 끝'), {'a': 2})

    def test_unreachable_gives_hint(self):
        with self.assertRaises(LLMError) as cm:
            RemoteLLM(self.settings(base_url='http://127.0.0.1:1', timeout_sec=2)).health()
        self.assertIn('방화벽', str(cm.exception))

    def test_check_command(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = check_llm.main(['--base-url', self.url])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn('fake-qwen', out.getvalue())

    def test_shared_prompt_matches_qwen(self):
        self.assertIn('뉴스 기사 구간', infer_remote.Q['PROMPT'])
        self.assertIn('news_item', infer_remote.Q['KINDS'])

    def test_images_sent_with_times(self):
        img = self.dir / 'f.jpg'
        img.write_bytes(b'\xff\xd8fake')
        clip = {'duration_sec': 120, 'original_start_sec': 100,
                'frames': [{'path': str(img), 'time_sec': 100 + 2 * i} for i in range(10)],
                'stt_segments': [{'start_sec': 0, 'end_sec': 3, 'text': '안녕하십니까'}]}
        text, images = infer_remote.build_request(clip, 'C', max_images=5)
        self.assertEqual(len(images), 5)
        self.assertIn('0.0, 4.0', text)
        self.assertIn('안녕하십니까', text)
        RemoteLLM(self.settings()).chat(text, images)
        content = Fake.requests[-1]['messages'][-1]['content']
        self.assertTrue(content[0]['image_url']['url'].startswith('data:image/jpeg;base64,'))

    def test_end_to_end_two_clips(self):
        src = self.dir / 'runs' / 'baseline'
        clips = [{'clip_id': f'vid_{s:04d}', 'asset_id': 'vid', 'original_start_sec': s, 'original_end_sec': s + 120,
                  'duration_sec': 120, 'frames': [], 'stt_segments': [{'start_sec': 1, 'end_sec': 2, 'text': '뉴스'}]}
                 for s in (0, 120)]
        (src / 'inputs').mkdir(parents=True)
        (src / 'inputs' / 'vid.json').write_text(json.dumps({'asset_id': 'vid', 'split': 'val', 'source_sha256': 'x',
                                                             'duration_sec': 240, 'clips': clips}), encoding='utf-8')
        run = self.dir / 'runs' / 'remote_test'
        with redirect_stdout(io.StringIO()):
            infer_remote.main(['--asset', 'vid', '--source-run', str(src), '--run-dir', str(run), '--base-url', self.url])
        pred = json.loads((run / 'predictions' / 'B' / 'vid.json').read_text(encoding='utf-8'))
        self.assertEqual(len(pred['segments']), 2)
        self.assertEqual(pred['segments'][1]['article_start_sec'], 120)
        self.assertIn('remote:', pred['model'])
        self.assertEqual(len(Fake.requests), 2)
        # second run reuses cached answers: no new requests
        with redirect_stdout(io.StringIO()):
            infer_remote.main(['--asset', 'vid', '--source-run', str(src), '--run-dir', str(run), '--base-url', self.url])
        self.assertEqual(len(Fake.requests), 2)


if __name__ == '__main__':
    unittest.main()
