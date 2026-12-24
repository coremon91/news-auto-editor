# -*- coding: utf-8 -*-
# ruff: noqa: E501  (한글 안내 문장이 길어서)
r"""웹 페이지에서 올린 방송 파일(또는 유튜브 주소) 한 편을 기사별로 자릅니다.

웹 서버(web/server.py)가 작업 하나마다 이 파일을 따로 실행합니다. 손으로 실행할 수도 있습니다.

    python web\cut_file.py --file D:\방송.mp4 [--stt whisper] [--whisper-model small] [--vision] [--section auto|local|all]
    python web\cut_file.py --url https://www.youtube.com/watch?v=XXXXXXXXXXX [--stt youtube]

하는 일
- 실제 자르기는 playlist_gold/understand_cut.py 의 `run` 을 그대로 씁니다 (같은 결과, 같은 단계).
- understand_cut 은 원래 "재생목록 목록(catalog.json)에 있는 영상"만 자를 수 있어서,
  1~2단계(방송 고르기·내려받기)만 '올린 파일 한 편짜리 목록'으로 바꿔 끼웁니다.
  그래서 understand_cut.py / cut_one_broadcast.py 는 고치지 않습니다.
- 유튜브 클립과 비교(학습용)와 사례 모으기는 하지 않습니다 (--no-compare --no-learn).
- 결과: <자료 폴더>/one_test/<영상ID>/understand/ (mp4/, report.md, review.csv)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
import subprocess
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent
V4 = WEB.parent
PG = V4 / 'playlist_gold'
sys.path.insert(0, str(PG))

YOUTUBE_ID = re.compile(r'(?:v=|youtu\.be/|/live/|/shorts/|/embed/)([A-Za-z0-9_-]{11})')
STT_MAP = {'whisper': 'whisper', 'youtube': 'subtitle', 'auto': 'auto'}


def say(text):
    print(text, flush=True)


def file_video_id(path):
    """같은 파일을 다시 올리면 같은 ID → 이미 끝난 단계(얼굴 찾기, 자막)는 건너뜁니다."""
    p = Path(path)
    h = hashlib.sha1(str(p.stat().st_size).encode())
    with p.open('rb') as f:
        h.update(f.read(4 * 1024 * 1024))
    return 'up_' + h.hexdigest()[:12]


def youtube_id(url):
    m = YOUTUBE_ID.search(url or '')
    if m:
        return m.group(1)
    if re.fullmatch(r'[A-Za-z0-9_-]{11}', (url or '').strip()):
        return url.strip()
    return None


def guess_date(text):
    """파일 이름에 20261214 / 2026-12-14 같은 날짜가 있으면 그것, 없으면 오늘."""
    m = re.search(r'(20\d\d)[-._]?([01]\d)[-._]?([0-3]\d)', text or '')
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            pass
    return dt.date.today().isoformat()


def video_entry(video_id, media, title, program, date, url=None, subtitles=()):
    """catalog.json 의 영상 한 줄과 같은 모양."""
    return {'video_id': video_id, 'role': 'broadcast', 'program': program, 'title': title,
            'url': url or f'file:{Path(media).name}', 'playlist_id': 'web_upload',
            'broadcast_date': date, 'duration_sec': None, 'local_media': str(media),
            'local_subtitles': [str(s) for s in subtitles]}


def download_youtube(config, url, vid, folder):
    """유튜브 영상을 받습니다 (자막 파일도 같이). 이미 있으면 다시 받지 않습니다."""
    import collect_playlists as cp
    folder.mkdir(parents=True, exist_ok=True)
    have = [p for p in folder.glob(f'{vid}.*') if p.suffix.lower() in ('.mp4', '.mkv', '.webm')]
    if not have:
        dl = config['download']
        cmd = cp.yt_dlp_base(config) + [
            '-f', dl['format']['broadcast'], '--merge-output-format', dl['merge_output_format'],
            '-o', str(folder / '%(id)s.%(ext)s'), '--write-info-json',
            '--write-subs', '--write-auto-subs', '--sub-langs', dl['sub_langs'], '--sub-format', 'vtt',
            '--no-overwrites', '--newline', f'https://www.youtube.com/watch?v={vid}']
        say(f'  유튜브에서 받는 중: {vid}')
        code = subprocess.run(cmd).returncode
        have = [p for p in folder.glob(f'{vid}.*') if p.suffix.lower() in ('.mp4', '.mkv', '.webm')]
        if code or not have:
            raise SystemExit(f'[실패] 유튜브 영상을 받지 못했습니다 (yt-dlp 종료 코드 {code}). 주소를 확인해 주세요.')
    title = vid
    info = folder / f'{vid}.info.json'
    if info.is_file():
        import json
        try:
            title = json.loads(info.read_text(encoding='utf-8')).get('title') or vid
        except ValueError:
            pass
    subs = sorted(folder.glob(f'{vid}*.vtt'))
    return have[0], title, subs


def probe_duration(path, ffprobe='ffprobe'):
    """영상 길이(초). 못 알아내면 None."""
    import pg_common as pg
    try:
        out = subprocess.run([pg.find_tool(ffprobe), '-v', 'error', '-show_entries', 'format=duration',
                              '-of', 'default=nw=1:nk=1', str(path)], capture_output=True, text=True, check=True)
        return round(float(out.stdout.strip()), 3)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def install_single_video(co, video):
    """understand_cut 의 1~2단계(재생목록 목록·내려받기)를 '이 영상 하나'로 바꿔 끼웁니다."""
    catalog = {'videos': [video]}
    co.step_catalog = lambda config, root, program: catalog
    co.step_download = lambda config, root, cat, v, clips: catalog
    return catalog


def build_run_args(video_id, a, config_path):
    args = ['run', '--video', video_id, '--program', a.program, '--stt', STT_MAP[a.stt],
            '--whisper-model', a.whisper_model, '--mp4', '--no-compare', '--no-learn',
            '--section', getattr(a, 'section', 'auto')]
    if config_path:
        args = ['--config', str(config_path)] + args
    if not a.vision:
        args.append('--no-vision')
    if getattr(a, 'no_ocr', False):
        args.append('--no-ocr')
    if getattr(a, 'script', None):
        args += ['--script', a.script]
    return args


def main(argv=None):
    ap = argparse.ArgumentParser(description='웹에서 올린 방송 한 편 자르기')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--file', help='방송 영상 파일')
    src.add_argument('--url', help='유튜브 주소')
    ap.add_argument('--title', help='보여 줄 이름 (안 쓰면 파일 이름)')
    ap.add_argument('--date', help='방송 날짜 YYYY-MM-DD (안 쓰면 파일 이름에서, 없으면 오늘)')
    ap.add_argument('--program', default='8news', choices=['8news', 'morningwide'])
    ap.add_argument('--stt', default='whisper', choices=sorted(STT_MAP))
    ap.add_argument('--whisper-model', default='small')
    ap.add_argument('--vision', action='store_true', help='화면 설명(VL 모델)도 쓰기 (느림)')
    ap.add_argument('--section', default='auto', choices=['auto', 'local', 'all'],
                    help='auto: 온에어 전체 파일(서울+광주+스포츠)이면 광주뉴스만 / local: 광주뉴스만 / all: 전부')
    ap.add_argument('--no-ocr', action='store_true', help='화면 자막 읽기(OCR) 비교 안 하기')
    ap.add_argument('--script', help='앵커 원고 .txt (기사 사이는 @@@@@@)')
    ap.add_argument('--config', default=str(PG / 'config.json'))
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors='replace')
        except (AttributeError, ValueError):
            pass

    import cut_one_broadcast as co
    import pg_common as pg
    import understand_cut as uc

    config_path = Path(a.config) if Path(a.config).exists() else None
    config = pg.load_config(config_path)
    root = pg.data_root(config)
    say('[0/12] 영상 준비')
    if a.file:
        media = Path(a.file)
        if not media.is_file():
            raise SystemExit(f'[실패] 파일이 없습니다: {media}')
        vid = file_video_id(media)
        title = a.title or media.stem
        video = video_entry(vid, media, title, a.program, a.date or guess_date(media.name))
        if a.stt == 'youtube':
            say('  올린 파일에는 유튜브 자막이 없어서 whisper 로 글자를 만듭니다.')
            a.stt = 'whisper'
    else:
        vid = youtube_id(a.url)
        if not vid:
            raise SystemExit('[실패] 유튜브 주소에서 영상 ID를 찾지 못했습니다. 예: https://www.youtube.com/watch?v=XXXXXXXXXXX')
        media, title, subs = download_youtube(config, a.url, vid, root / 'web' / 'youtube')
        video = video_entry(vid, media, a.title or title, a.program, a.date or guess_date(title),
                            url=f'https://www.youtube.com/watch?v={vid}', subtitles=subs)
        if a.stt == 'youtube' and not subs:
            say('  이 영상에는 유튜브 자막이 없어서 whisper 로 글자를 만듭니다.')
            a.stt = 'whisper'
    video['duration_sec'] = probe_duration(media, config['tools']['ffprobe'])
    if not video['duration_sec']:
        raise SystemExit('[실패] 영상 길이를 읽지 못했습니다. 영상 파일이 맞는지, FFmpeg 가 설치돼 있는지 확인해 주세요.')
    say(f'  영상 ID: {vid}  길이: {video["duration_sec"] / 60:.0f}분  이름: {video["title"]}  날짜: {video["broadcast_date"]}')
    install_single_video(co, video)
    uc.main(build_run_args(vid, a, config_path))
    out = root / 'one_test' / vid / 'understand'
    say(f'RESULT_DIR={out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
