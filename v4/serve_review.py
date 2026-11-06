"""Manual, read-only localhost review server. No upload, scheduler, login, model, or training."""
import argparse,json,mimetypes,re
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import unquote,urlsplit
ROOT=Path(__file__).resolve().parent;RUN=ROOT/'runs'/'baseline_20261103';REVIEW=(RUN/'review').resolve()
SOURCE_ROOT=ROOT.parent.resolve();IDS={'l8kl_k2YpoY','a3MZn5k1evw','uVU5M3Y6IkY'}
SOURCES={(SOURCE_ROOT/(v+'.webm')).resolve() for v in IDS}
class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args):pass
    def do_HEAD(self):self.send_file(True)
    def do_GET(self):self.send_file(False)
    def send_file(self,head):
        rel=unquote(urlsplit(self.path).path).lstrip('/')
        # Reject Windows drive/UNC/ADS and traversal syntax before any filesystem resolution.
        if '\\' in rel or ':' in rel or '..' in rel.split('/') or '\x00' in rel:
            self.send_error(404);return
        try:target=(SOURCE_ROOT/rel).resolve()
        except (OSError,ValueError):self.send_error(404);return
        allowed=(target in SOURCES or (target.is_relative_to(REVIEW) and target.suffix.lower() in {'.html','.mp4','.csv','.json'}))
        if not allowed or not target.is_file():self.send_error(404);return
        size=target.stat().st_size;start=0;end=size-1;partial=False
        requested=self.headers.get('Range')
        if requested:
            match=re.fullmatch(r'bytes=(\d*)-(\d*)',requested.strip())
            if not match or not any(match.groups()):self.send_error(416);return
            x,y=match.groups()
            if x:start=int(x);end=min(int(y),end) if y else end
            else:start=max(0,size-int(y))
            if start>end or start>=size:
                self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.end_headers();return
            partial=True
        self.send_response(206 if partial else 200)
        self.send_header('Content-Type',mimetypes.guess_type(str(target))[0] or 'application/octet-stream')
        self.send_header('Content-Length',str(end-start+1));self.send_header('Accept-Ranges','bytes')
        self.send_header('Cache-Control','no-cache' if target.suffix in {'.html','.json'} else 'private, max-age=3600')
        if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers()
        if head:return
        try:
            with target.open('rb') as f:
                f.seek(start);remaining=end-start+1
                while remaining:
                    b=f.read(min(1024*1024,remaining))
                    if not b:break
                    self.wfile.write(b);remaining-=len(b)
        except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):pass
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=0);a=ap.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    url=f'http://127.0.0.1:{server.server_address[1]}/v4/runs/baseline_20261103/review/index.html'
    state={'url':url,'bind':'127.0.0.1','read_only':True,'scheduled':False,'source_paths':[str(s) for s in sorted(SOURCES)]}
    (RUN/'review_server.json').write_text(json.dumps(state,indent=2),encoding='utf-8');print(json.dumps(state),flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
