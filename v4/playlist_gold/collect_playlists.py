# -*- coding: utf-8 -*-
r"""List and download the broadcast/clip playlists with yt-dlp (run on the Windows PC).

    python collect_playlists.py list     --config config.json   # metadata + subtitles list only
    python collect_playlists.py download --config config.json   # videos + ko subtitles
    python collect_playlists.py scan     --config config.json   # re-link already downloaded files

Outputs under data_root:
    raw/<playlist_id>.jsonl        raw yt-dlp metadata (one JSON per video)
    catalog.json / catalog.csv     id, role, playlist, date, title, subtitles, local files
    media/<role>/<id>.<ext>        downloaded videos, subtitles (.vtt) and .info.json

Playlist roles (broadcast / clip) come from the config, so a wrong assumption is fixed by
editing the config and re-running `scan`; nothing is re-downloaded. There are two broadcast
playlists (morningwide, 8news); each video keeps its playlist's `program`.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import pg_common as pg

MEDIA_EXT = ('.mp4', '.mkv', '.webm', '.m4a', '.opus', '.mp3', '.wav')


def playlist_url(playlist_id):
    return f'https://www.youtube.com/playlist?list={playlist_id}'


PYTHON_NAMES = {'python', 'python3', 'python.exe', 'python3.exe', 'py', 'py.exe'}


def yt_dlp_base(config):
    tool = config['tools']['yt_dlp']
    cmd = list(tool) if isinstance(tool, list) else [tool]
    if cmd and cmd[0].lower() in PYTHON_NAMES:
        # Use the interpreter running this script (the activated venv), not whatever
        # `python` resolves to on PATH, so `-m yt_dlp` finds the venv's yt-dlp.
        cmd[0] = sys.executable
    dl = config['download']
    if dl.get('js_runtimes'):
        cmd += ['--js-runtimes', dl['js_runtimes']]
    if dl.get('cookies_file'):
        cmd += ['--cookies', str(pg.resolve(config, dl['cookies_file']))]
    elif dl.get('cookies_from_browser'):
        cmd += ['--cookies-from-browser', dl['cookies_from_browser']]
    return cmd


def dump_playlist(config, playlist, raw_dir):
    """Write raw/<id>.jsonl with full per-video metadata (no media download)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"{playlist['id']}.jsonl"
    cmd = yt_dlp_base(config) + ['--skip-download', '--dump-json', '--ignore-errors',
                                 '--no-warnings', playlist_url(playlist['id'])]
    print('>', ' '.join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True)
    lines = [line for line in proc.stdout.decode('utf-8', 'replace').splitlines()
             if line.strip().startswith('{')]
    if not lines:
        detail = proc.stderr.decode('utf-8', 'replace').strip()[-1500:]
        raise RuntimeError(f"yt-dlp returned no entries for {playlist['id']} "
                           f'(exit {proc.returncode}):\n{detail}')
    target.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if proc.returncode:
        print(f"  warning: yt-dlp exit {proc.returncode}; {len(lines)} entries kept "
              '(private/deleted videos are skipped)', flush=True)
    return target


def load_overrides(config):
    path = pg.resolve(config, config['date'].get('overrides_csv'))
    if not path or not path.exists():
        return {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return {row['video_id'].strip(): row['broadcast_date'].strip()
                for row in csv.DictReader(stream) if row.get('video_id')}


def broadcast_date(info, sources, overrides):
    vid = info.get('id')
    if vid in overrides:
        return overrides[vid], 'override'
    upload = pg.yyyymmdd(info.get('upload_date'))
    for source in sources:
        if source == 'title':
            year = (upload or '')[:4] or None
            value = pg.date_from_title(info.get('title'), year)
        else:
            value = pg.yyyymmdd(info.get(source))
        if value:
            return value, source
    return None, None


def entry_from_info(info, playlist, config, overrides):
    date, source = broadcast_date(info, config['date']['sources'], overrides)
    subs = sorted((info.get('subtitles') or {}).keys())
    autos = sorted(k for k in (info.get('automatic_captions') or {}) if k.startswith('ko'))
    return {
        'video_id': info['id'],
        'role': playlist['role'],
        'program': playlist.get('program'),
        'playlist_id': playlist['id'],
        'playlist_label': playlist.get('label'),
        'playlist_index': info.get('playlist_index'),
        'title': info.get('title'),
        'broadcast_date': date,
        'date_source': source,
        'upload_date': pg.yyyymmdd(info.get('upload_date')),
        'duration_sec': info.get('duration'),
        'url': info.get('webpage_url') or f"https://www.youtube.com/watch?v={info['id']}",
        'channel': info.get('channel'),
        'subtitle_langs': subs,
        'auto_caption_langs_ko': autos,
        'local_media': None,
        'local_subtitles': [],
        'local_sha256': None,
    }


def link_local(entry, media_dir, hash_files=False):
    folder = media_dir / entry['role']
    media = [p for p in sorted(folder.glob(f"{entry['video_id']}.*")) if p.suffix in MEDIA_EXT]
    entry['local_media'] = str(media[0]) if media else None
    entry['local_subtitles'] = [str(p) for p in sorted(folder.glob(f"{entry['video_id']}*.vtt"))]
    if media and hash_files:
        entry['local_sha256'] = pg.sha256(media[0])
    return entry


def build_catalog(config, hash_files=False):
    root = pg.data_root(config)
    raw_dir, media_dir = root / 'raw', root / 'media'
    overrides = load_overrides(config)
    previous = {}
    if (root / 'catalog.json').exists():
        previous = {v['video_id']: v for v in pg.read_json(root / 'catalog.json')['videos']}
    videos, missing_raw, seen = [], [], {}
    for playlist in config['playlists']:
        raw = raw_dir / f"{playlist['id']}.jsonl"
        if not raw.exists():
            missing_raw.append(playlist['id'])
            continue
        for line in raw.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            entry = entry_from_info(json.loads(line), playlist, config, overrides)
            if entry['video_id'] in seen:  # same video in two playlists: keep the first
                seen[entry['video_id']].setdefault('also_in_playlists', []).append(playlist['id'])
                continue
            seen[entry['video_id']] = entry
            old = previous.get(entry['video_id'])
            link_local(entry, media_dir, hash_files=False)
            if hash_files and entry['local_media']:
                path = entry['local_media']
                same = old and old.get('local_media') == path and old.get('local_sha256')
                entry['local_sha256'] = old['local_sha256'] if same else pg.sha256(path)
            videos.append(entry)
    if missing_raw:
        raise FileNotFoundError(f'Run `list` first; no raw metadata for {missing_raw}')
    catalog = {
        'schema_version': 'kbc.playlist-catalog/1',
        'generated_at': pg.now(),
        'playlists': [{**p, 'url': playlist_url(p['id']),
                       'count': sum(v['playlist_id'] == p['id'] for v in videos)}
                      for p in config['playlists']],
        'role_note': 'Roles come from config playlists[].role. Broadcast playlists are full '
                     'programs (morningwide, 8news); clip playlist videos are per-article '
                     'references and may exist in several anchor versions.',
        'videos': videos,
        'undated': [v['video_id'] for v in videos if not v['broadcast_date']],
    }
    pg.write_json(root / 'catalog.json', catalog)
    write_csv(root / 'catalog.csv', videos)
    return catalog


def write_csv(path, videos):
    fields = ['video_id', 'role', 'program', 'playlist_label', 'broadcast_date', 'date_source',
              'title', 'duration_sec', 'url', 'subtitle_langs', 'auto_caption_langs_ko',
              'local_media']
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for video in videos:
            row = dict(video)
            row['subtitle_langs'] = ' '.join(video['subtitle_langs'])
            row['auto_caption_langs_ko'] = ' '.join(video['auto_caption_langs_ko'])
            writer.writerow(row)


def download(config, roles, limit=None):
    root = pg.data_root(config)
    dl = config['download']
    for playlist in config['playlists']:
        if playlist['role'] not in roles:
            continue
        out = root / 'media' / playlist['role']
        out.mkdir(parents=True, exist_ok=True)
        cmd = yt_dlp_base(config) + [
            '-f', dl['format'][playlist['role']],
            '--merge-output-format', dl['merge_output_format'],
            '-o', str(out / '%(id)s.%(ext)s'),
            '--write-info-json', '--write-subs', '--write-auto-subs',
            '--sub-langs', dl['sub_langs'], '--sub-format', 'vtt',
            '--download-archive', str(root / f"archive_{playlist['id']}.txt"),
            '--ignore-errors', '--no-overwrites',
        ]
        if dl.get('sleep_interval_sec'):
            cmd += ['--sleep-interval', str(dl['sleep_interval_sec'])]
        if limit:
            cmd += ['--playlist-items', f'1:{limit}']
        cmd.append(playlist_url(playlist['id']))
        print('>', ' '.join(cmd), flush=True)
        code = subprocess.run(cmd).returncode
        if code:
            print(f'  warning: yt-dlp exit {code} (some videos may be unavailable)', flush=True)


def summarize(catalog):
    for playlist in catalog['playlists']:
        print(f"{playlist.get('label') or ''} {playlist['id']} role={playlist['role']} "
              f"program={playlist.get('program')} videos={playlist['count']}")
    clip_dates, by_program = set(), {}
    for video in catalog['videos']:
        if not video['broadcast_date']:
            continue
        if video['role'] == 'clip':
            clip_dates.add(video['broadcast_date'])
        else:
            by_program.setdefault(video.get('program') or 'broadcast', set()).add(
                video['broadcast_date'])
    for program, dates in sorted(by_program.items()):
        print(f"dates with both {program} and clips: {len(dates & clip_dates)}")
    both = set().union(*by_program.values()) & clip_dates if by_program else set()
    print(f"dates with both broadcast and clips: {len(both)}")
    if len(by_program) < 2:
        print('  note: only one broadcast program found. The default config has two '
              '(morningwide, 8news); copy config.example.json again if config.json is old.')
    print(f"undated videos: {len(catalog['undated'])} (add them to date.overrides_csv)")
    linked = sum(bool(v['local_media']) for v in catalog['videos'])
    print(f"downloaded: {linked}/{len(catalog['videos'])}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['list', 'download', 'scan'])
    parser.add_argument('--config', default=str(pg.HERE / 'config.json'))
    parser.add_argument('--roles', default='broadcast,clip', help='download only these roles')
    parser.add_argument('--limit', type=int, help='download only the first N per playlist (trial)')
    parser.add_argument('--hash', action='store_true', help='record sha256 of local media')
    args = parser.parse_args(argv)
    config = pg.load_config(args.config if Path(args.config).exists() else None)
    root = pg.data_root(config)
    raw_missing = not all((root / 'raw' / f"{p['id']}.jsonl").exists()
                          for p in config['playlists'])
    if args.command == 'list' or (args.command == 'download' and raw_missing):
        for playlist in config['playlists']:
            dump_playlist(config, playlist, root / 'raw')
    if args.command == 'download':
        download(config, set(args.roles.split(',')), args.limit)
    catalog = build_catalog(config, hash_files=args.hash)
    summarize(catalog)
    print(f"catalog: {root / 'catalog.json'}")


if __name__ == '__main__':
    main()
