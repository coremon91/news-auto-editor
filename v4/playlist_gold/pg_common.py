# -*- coding: utf-8 -*-
"""Shared helpers for the playlist gold-boundary tools (config, JSON, FFmpeg audio)."""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROLES = ('broadcast', 'clip')

# Two full-broadcast playlists (morning and evening) and one article-clip playlist.
# Clips are a reference for where to cut; the same article can appear as several clips
# (e.g. female-anchor and male-anchor versions).
DEFAULT_PLAYLISTS = [
    {'id': 'PLksVplp0JSVp7F-n9fBIw6vesQUHETP86', 'role': 'broadcast', 'program': 'morningwide',
     'label': 'KBC 모닝와이드'},
    {'id': 'PLksVplp0JSVqQmizef1xDz6lp6gLtmdDb', 'role': 'broadcast', 'program': '8news',
     'label': 'KBC 8뉴스'},
    {'id': 'PLksVplp0JSVrcbk1MesDsZoa8RiAIdo3i', 'role': 'clip', 'program': 'clip',
     'label': 'KBC뉴스 기사 클립'},
]

DEFAULT_CONFIG = {
    'data_root': 'playlist_data',
    'playlists': DEFAULT_PLAYLISTS,
    'tools': {'ffmpeg': 'ffmpeg', 'ffprobe': 'ffprobe', 'yt_dlp': ['python', '-m', 'yt_dlp']},
    'download': {
        'format': {
            'broadcast': 'bv*[height<=720]+ba/b[height<=720]/b',
            'clip': 'bv*[height<=720]+ba/b[height<=720]/b',
        },
        'merge_output_format': 'mp4',
        'sub_langs': 'ko.*,ko',
        'js_runtimes': 'node',
        'cookies_from_browser': None,
        'cookies_file': None,
        'sleep_interval_sec': 2,
    },
    'date': {
        'sources': ['title', 'release_date', 'upload_date'],
        'overrides_csv': None,
    },
    'match': {
        'sample_rate': 16000,
        'hop_sec': 0.02,
        'anchor_sec': 8.0,
        'chunk_sec': 1.0,
        'chunk_threshold': 0.35,
        'date_window_days': 1,
        'review_confidence': 0.6,
        'min_distinctiveness': 0.15,
        'anchor_agreement_sec': 0.12,
        'overlap_tolerance_sec': 0.5,
        'accept_confidence': 0.5,
        'video_fps': 30000 / 1001,
    },
    # Step 1: cut each full broadcast at the shots where a news anchor appears.
    'segment': {
        'min_gap_sec': 3.0,          # non-anchor picture needed before a new anchor shot
        'min_article_sec': 25.0,     # shorter segments are flagged short_segment
        'closing_max_sec': 20.0,     # a last anchor-only segment this short is the sign-off
        'refine_cut': True,          # snap each start to the exact shot change with FFmpeg
        'cut_search_pad_sec': 0.2,
        'min_cut_ratio': 4.0,        # shot change must stand out this much from the frame noise
    },
    # Step 2: compare the cut articles with the YouTube clips matched by audio.
    'verify': {
        'start_tolerance_sec': 0.5,  # clip with the same anchor intro: start must agree this well
        'end_tolerance_sec': 1.0,
        'end_review_sec': 3.0,       # end difference above this needs a human look
        'inner_margin_sec': 2.0,     # a cut deeper than this inside a clip body is removed
        'max_intro_sec': 60.0,       # other-anchor version: body starts at most this after the cut
        'max_greeting_sec': 15.0,    # first article: greeting the clip leaves out
        'review_unverified': False,  # True: articles without any clip always need review
    },
    'faces': {
        'yunet_model': 'models/face_detection_yunet_2023mar.onnx',
        'sface_model': 'models/face_recognition_sface_2021dec.onnx',
        'sample_sec': 1.0,
        'detect_width': 640,
        'score_threshold': 0.8,
        'min_face_width_ratio': 0.06,
        'cluster_similarity': 0.45,
        'assign_similarity': 0.40,
        'anchor_count': 2,
        'anchor_labels': {},
        'merge_gap_sec': 2.5,
    },
    'validation': {
        'broadcast_id': 'l8kl_k2YpoY',
        'gold': '../records/2026-10-28/final/human_review_simple.json',
        'tolerances_sec': [0.034, 0.5, 1.0, 2.0],
    },
}


def now():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


def deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path=None):
    """Load a JSON config over the defaults. Relative paths resolve against the config file."""
    raw = {}
    base_dir = Path.cwd()
    if path:
        path = Path(path)
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        base_dir = path.resolve().parent
    config = deep_merge(DEFAULT_CONFIG, raw)
    config['_base_dir'] = str(base_dir)
    validate_config(config)
    return config


def validate_config(config):
    seen = set()
    for item in config['playlists']:
        if item.get('role') not in ROLES:
            raise ValueError(f"playlist {item.get('id')}: role must be one of {ROLES}")
        if not item.get('id'):
            raise ValueError('every playlist needs an id')
        if item['id'] in seen:
            raise ValueError(f"duplicate playlist id {item['id']}")
        seen.add(item['id'])
        item.setdefault('program', item.get('label') or item['id'])
    roles = {item['role'] for item in config['playlists']}
    if roles != set(ROLES):
        raise ValueError(f'config needs a playlist for each role {ROLES}, got {sorted(roles)}')


def broadcast_programs(config):
    return [p['program'] for p in config['playlists'] if p['role'] == 'broadcast']


def resolve(config, value):
    if value is None:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(config['_base_dir']) / path


def data_root(config):
    return resolve(config, config['data_root'])


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def find_tool(name):
    found = shutil.which(name)
    if not found and not Path(name).exists():
        raise FileNotFoundError(f'{name} was not found. Install it or set tools.* in the config.')
    return found or name


def probe_start_offset(path, ffprobe='ffprobe'):
    """Seconds from the first video frame to the first audio sample (0 when no video)."""
    try:
        out = subprocess.run(
            [find_tool(ffprobe), '-v', 'error', '-show_entries', 'stream=codec_type,start_time',
             '-of', 'json', str(path)],
            check=True, capture_output=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return 0.0
    streams = json.loads(out or b'{}').get('streams', [])

    def first(kind):
        for stream in streams:
            if stream.get('codec_type') == kind and stream.get('start_time') not in (None, 'N/A'):
                return float(stream['start_time'])
        return None

    audio, video = first('audio'), first('video')
    if audio is None or video is None:
        return 0.0
    return audio - video


def load_audio(path, sample_rate=16000, ffmpeg='ffmpeg'):
    """Decode any media file to mono float32 at sample_rate via FFmpeg."""
    cmd = [find_tool(ffmpeg), '-nostdin', '-v', 'error', '-i', str(path), '-vn', '-ac', '1',
           '-ar', str(sample_rate), '-f', 'f32le', '-']
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode:
        message = proc.stderr.decode('utf-8', 'replace').strip()[-500:]
        raise RuntimeError(f'FFmpeg could not decode audio from {path}: {message}')
    audio = np.frombuffer(proc.stdout, dtype='<f4').astype(np.float32)
    if audio.size == 0:
        raise ValueError(f'No audio decoded from {path}')
    return audio


DATE_PATTERNS = [
    re.compile(r'(?<!\d)(20\d{2})\s*[.\-/년]\s*(\d{1,2})\s*[.\-/월]\s*(\d{1,2})(?!\d)'),
    re.compile(r'(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)'),
    re.compile(r'(?<!\d)(\d{2})\s*[.\-/]\s*(\d{1,2})\s*[.\-/]\s*(\d{1,2})(?!\d)'),
]
MONTH_DAY = re.compile(r'(?<!\d)(\d{1,2})\s*월\s*(\d{1,2})\s*일')


def _valid(year, month, day):
    try:
        return dt.date(int(year), int(month), int(day)).isoformat()
    except ValueError:
        return None


def date_from_title(title, fallback_year=None):
    title = title or ''
    for index, pattern in enumerate(DATE_PATTERNS):
        for match in pattern.finditer(title):
            year, month, day = match.groups()
            if index == 2:
                year = 2000 + int(year)
            value = _valid(year, month, day)
            if value:
                return value
    match = MONTH_DAY.search(title)
    if match and fallback_year:
        return _valid(fallback_year, match.group(1), match.group(2))
    return None


def yyyymmdd(value):
    if not value or not re.fullmatch(r'\d{8}', str(value)):
        return None
    value = str(value)
    return _valid(value[:4], value[4:6], value[6:])
