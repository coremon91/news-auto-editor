"""Localhost review server that saves every human edit to disk.

    python serve_feedback.py --run-dir RUN [--feedback-dir feedback] [--port 8765]

Serves RUN/review_simple.html (built by refine_review_simple.py), its review clips and the
original source video, and accepts:
  POST /api/feedback/events  {"events":[kbc.review-event/1 ...]} -> {"acked":[event_id...]}
  POST /api/feedback/final   kbc.human_annotations.v1          -> {"label": path}
  GET  /api/feedback/status                                     -> {"events": n}
Events are appended (never overwritten) under feedback/<source_sha256>/; a human final
export is also written as a kbc.boundary-labels/1 label for kbc_dataset.build.
Binds 127.0.0.1 only. The older read-only serve_review.py is left unchanged.
"""
import argparse
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from kbc_dataset.common import read_json
from kbc_dataset.feedback import FeedbackStore

ROOT = Path(__file__).resolve().parent
STATIC = {'.html', '.mp4', '.jpg', '.json', '.csv'}
MAX_BODY = 8 * 1024 * 1024


def make_handler(run_dir, store, asset):
    run_dir = Path(run_dir).resolve()
    source = Path(asset['source_path']) if asset.get('source_path') else None
    sha = asset['source_sha256'].lower()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def reply_json(self, code, value):
            body = json.dumps(value, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            path = urlsplit(self.path).path
            if self.headers.get('Content-Type', '').split(';')[0].strip() != 'application/json':
                return self.reply_json(415, {'error': 'application/json required'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY:
                return self.reply_json(413, {'error': 'bad body size'})
            try:
                body = json.loads(self.rfile.read(length).decode('utf-8'))
                if path == '/api/feedback/events':
                    events = body.get('events') if isinstance(body, dict) else None
                    if not isinstance(events, list) or not events or len(events) > 500:
                        raise ValueError('events: 1..500 items required')
                    acked, new = store.append_events(events, expected_sha=sha)
                    return self.reply_json(200, {'acked': acked, 'written': new})
                if path == '/api/feedback/final':
                    final_path, label_path = store.save_final(body, asset)
                    return self.reply_json(200, {'final': final_path.name, 'label': label_path.name})
            except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
                return self.reply_json(400, {'error': str(exc)})
            except FileExistsError as exc:
                return self.reply_json(409, {'error': str(exc)})
            except OSError as exc:
                return self.reply_json(507, {'error': 'disk write failed: ' + str(exc)})
            return self.reply_json(404, {'error': 'unknown endpoint'})

        def do_HEAD(self):
            self.send_file(True)

        def do_GET(self):
            if urlsplit(self.path).path == '/api/feedback/status':
                return self.reply_json(200, {'source_sha256': sha, 'events': len(store.events(sha))})
            self.send_file(False)

        def resolve(self):
            rel = unquote(urlsplit(self.path).path).lstrip('/') or 'review_simple.html'
            if '\\' in rel or ':' in rel or '..' in rel.split('/') or '\x00' in rel:
                return None
            if rel == 'source' and source is not None:
                return source
            try:
                target = (run_dir / rel).resolve()
            except (OSError, ValueError):
                return None
            if target.is_relative_to(run_dir) and target.suffix.lower() in STATIC:
                return target
            return None

        def send_file(self, head):
            target = self.resolve()
            if target is None or not target.is_file():
                return self.send_error(404)
            size = target.stat().st_size
            start, end, partial = 0, size - 1, False
            requested = self.headers.get('Range')
            if requested:
                m = re.fullmatch(r'bytes=(\d*)-(\d*)', requested.strip())
                if not m or not any(m.groups()):
                    return self.send_error(416)
                x, y = m.groups()
                if x:
                    start, end = int(x), (min(int(y), end) if y else end)
                else:
                    start = max(0, size - int(y))
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.end_headers()
                    return
                partial = True
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type', mimetypes.guess_type(str(target))[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'no-cache')
            if partial:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            if head:
                return
            try:
                with target.open('rb') as f:
                    f.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        block = f.read(min(1 << 20, remaining))
                        if not block:
                            break
                        self.wfile.write(block)
                        remaining -= len(block)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return Handler


def make_server(run_dir, feedback_dir, port=0):
    asset = read_json(Path(run_dir) / 'signals.json')['asset']
    store = FeedbackStore(feedback_dir)
    return ThreadingHTTPServer(('127.0.0.1', port), make_handler(run_dir, store, asset))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', required=True, type=Path)
    ap.add_argument('--feedback-dir', type=Path, default=ROOT / 'feedback')
    ap.add_argument('--port', type=int, default=8765)
    a = ap.parse_args(argv)
    server = make_server(a.run_dir, a.feedback_dir, a.port)
    print(json.dumps({'url': f'http://127.0.0.1:{server.server_address[1]}/review_simple.html',
                      'feedback_dir': str(a.feedback_dir.resolve())}, ensure_ascii=False), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
