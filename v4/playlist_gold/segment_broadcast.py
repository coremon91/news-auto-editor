# -*- coding: utf-8 -*-
r"""Step 1: cut each full broadcast into articles at the shots where a news anchor appears.

    python segment_broadcast.py run --config config.json                  # every broadcast
    python segment_broadcast.py run --videos l8kl_k2YpoY --config config.json

Needs `anchor_faces.py extract` and `cluster` first (anchor faces sampled every second).
A news article starts with an anchor shot that follows a report (non-anchor) shot, so:

    anchor on-screen intervals -> article starts -> exact shot change (FFmpeg frame difference)
    -> contiguous articles [start_i, start_{i+1}) with flags for the uncertain ones

Output: <data_root>/segments/<broadcast_id>.json (kbc.auto-segments/1). YouTube clips are not
used here; `match_clips.py run` compares these cuts with the clips afterwards (step 2).
Times are seconds on the broadcast's video axis (first decoded video frame = 0).
"""
from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
import pg_common as pg

SCHEMA = 'kbc.auto-segments/1'
# Flags that make an article uncertain until a clip (or a person) confirms it.
REVIEW_FLAGS = {'opening_greeting_possible', 'last_end_unverified', 'short_segment',
                'after_short_segment', 'anchor_switch', 'no_cut_found'}


# ---------------------------------------------------------------- pure logic (tested)
def article_starts(intervals, min_gap_sec):
    """Anchor intervals -> [(start_sec, interval, flags)] for every article start.

    An anchor interval starts an article when at least min_gap_sec of non-anchor picture
    precedes it (the previous report ended). A different anchor right after another anchor
    also starts one but is flagged anchor_switch.
    """
    starts = []
    previous = None
    for iv in sorted(intervals, key=lambda x: x['start_sec']):
        if previous is None:
            starts.append((iv['start_sec'], iv, []))
        else:
            gap = iv['start_sec'] - previous['end_sec']
            if gap >= min_gap_sec:
                starts.append((iv['start_sec'], iv, []))
            elif iv['anchor'] != previous['anchor']:
                starts.append((iv['start_sec'], iv, ['anchor_switch']))
        if previous is None or iv['end_sec'] > previous['end_sec']:
            previous = iv
    return starts


def build_segments(intervals, duration, params, cut_times=None):
    """Return (segments, opening, closing). cut_times maps an approximate start to the exact
    shot change (or None when no change was found)."""
    starts = article_starts(intervals, params['min_gap_sec'])
    if not starts:
        return [], None, None
    segments = []
    for i, (approx, iv, flags) in enumerate(starts):
        flags = list(flags)
        start = approx
        cut = None
        if cut_times is not None:
            cut = cut_times.get(round(approx, 3))
            if cut is None:
                flags.append('no_cut_found')
            else:
                start = cut['time_sec']
        segments.append({'start_sec': round(start, 3), 'anchor': iv['anchor'],
                         'anchor_seen_sec': [iv['start_sec'], iv['end_sec']],
                         'cut_score': None if cut is None else cut['score'], 'flags': flags})
    for a, b in zip(segments, segments[1:]):
        a['end_sec'] = b['start_sec']
    segments[-1]['end_sec'] = round(float(duration), 3)

    closing = None
    last = segments[-1]
    if len(segments) > 1 and last['end_sec'] - last['start_sec'] <= params['closing_max_sec']:
        # a short anchor tail at the very end is the sign-off, not an article
        closing = {'start_sec': last['start_sec'], 'end_sec': last['end_sec']}
        segments.pop()
    else:
        segments[-1]['flags'].append('last_end_unverified')
    segments[0]['flags'].append('opening_greeting_possible')
    opening = {'start_sec': 0.0, 'end_sec': segments[0]['start_sec']}

    for i, seg in enumerate(segments, 1):
        seg['segment_id'] = f'seg_{i:02d}'
        if seg['end_sec'] - seg['start_sec'] < params['min_article_sec']:
            # an anchor shot in the middle of an article also looks like this; either this
            # cut or the next one is wrong, so both are flagged
            seg['flags'].append('short_segment')
            if i < len(segments):
                segments[i]['flags'].append('after_short_segment')
    for seg in segments:
        seg['needs_review'] = bool(set(seg['flags']) & REVIEW_FLAGS)
        seg['confidence'] = 0.3 if seg['needs_review'] else 0.6
    order = ['segment_id', 'start_sec', 'end_sec', 'anchor', 'anchor_seen_sec', 'cut_score',
             'confidence', 'needs_review', 'flags']
    return [{k: s[k] for k in order} for s in segments], opening, closing


def find_cut(gray_frames, first_index, fps, min_ratio):
    """Largest frame-to-frame change in a short window. Returns (time_sec, frame_index, score)
    of the first frame after the change, or None when nothing stands out."""
    frames = np.asarray(gray_frames, dtype=np.float32)
    if len(frames) < 2:
        return None
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    k = int(np.argmax(diffs))
    noise = float(np.median(diffs)) + 0.5
    score = float(diffs[k]) / noise
    if score < min_ratio:
        return None
    index = first_index + k + 1
    return round(index / fps, 3), index, round(score, 2)


# ---------------------------------------------------------------- FFmpeg part
def read_gray_frames(video, start_sec, duration_sec, fps, ffmpeg='ffmpeg', size=(64, 36)):
    """Decode a short window as small grayscale frames. Returns (frames, first_frame_index)."""
    first_index = max(0, math.ceil(start_sec * fps - 1e-6))
    seek = max(0.0, (first_index - 0.5) / fps)  # half a frame early so first_index is kept
    w, h = size
    cmd = [pg.find_tool(ffmpeg), '-nostdin', '-v', 'error', '-ss', f'{seek:.6f}', '-i', str(video),
           '-t', f'{duration_sec:.3f}', '-an', '-vf', f'scale={w}:{h},format=gray']
    # passthrough: 프레임을 그대로 (기본값은 0초를 채우려고 첫 프레임을 한 번 더 넣어서
    # 찾은 화면 전환이 1프레임 늦어졌음 -> 앞 기사 끝에 다음 기사 첫 프레임이 들어감)
    proc = subprocess.run(cmd + ['-fps_mode', 'passthrough', '-f', 'rawvideo', '-'], capture_output=True)
    if proc.returncode and b'fps_mode' in proc.stderr:  # 아주 옛 FFmpeg (5.0 이하)
        proc = subprocess.run(cmd + ['-vsync', 'passthrough', '-f', 'rawvideo', '-'], capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode('utf-8', 'replace')[-400:])
    data = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = data.size // (w * h)
    return data[:n * w * h].reshape(n, h, w), first_index


def refine_starts(video, approx_starts, sample_sec, params, fps, ffmpeg='ffmpeg'):
    """Snap every approximate start (first anchor sample) to the shot change before it."""
    pad = params['cut_search_pad_sec']
    out = {}
    for t in approx_starts:
        lo = max(0.0, t - sample_sec - pad)
        try:
            frames, first = read_gray_frames(video, lo, t + pad - lo, fps, ffmpeg)
        except RuntimeError:
            out[round(t, 3)] = None
            continue
        found = find_cut(frames, first, fps, params['min_cut_ratio'])
        out[round(t, 3)] = None if found is None else {
            'time_sec': found[0], 'frame_index': found[1], 'score': found[2]}
    return out


# ---------------------------------------------------------------- command
def segment_broadcast(config, video, faces, anchors, label_of, refine=True):
    import anchor_faces as af
    params = config['segment']
    fps = config['match']['video_fps']
    _, _, intervals = af.faces_to_intervals(config, faces, anchors, label_of)
    duration = None
    if 'frames_read' in faces and float(faces['frames_read']) > 0:
        duration = float(faces['frames_read']) / float(faces['fps'])
    duration = duration or video.get('duration_sec')
    if not intervals:
        return None, intervals
    cut_times = None
    if refine and params['refine_cut'] and video.get('local_media'):
        approx = [s for s, _, _ in article_starts(intervals, params['min_gap_sec'])]
        cut_times = refine_starts(video['local_media'], approx, float(faces['sample_sec']), params,
                                  fps, config['tools']['ffmpeg'])
    segments, opening, closing = build_segments(intervals, duration, params, cut_times)
    doc = {
        'schema_version': SCHEMA,
        'asset_id': video['video_id'],
        'program': video.get('program'),
        'broadcast_date': video.get('broadcast_date'),
        'title': video.get('title'),
        'source_url': video.get('url'),
        'generated_at': pg.now(),
        'method': 'anchor on-screen intervals (YuNet + SFace clusters) -> shot change',
        'params': params,
        'fps': fps,
        'duration_sec': duration,
        'anchor_names': label_of,
        'anchor_intervals': intervals,
        'opening': opening,
        'closing': closing,
        'needs_review_count': sum(s['needs_review'] for s in segments),
        'segments': segments,
    }
    return doc, intervals


def main(argv=None):
    import anchor_faces as af
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['run'])
    parser.add_argument('--config', default=str(pg.HERE / 'config.json'))
    parser.add_argument('--videos', help='comma-separated broadcast ids')
    parser.add_argument('--dates', help='comma-separated YYYY-MM-DD')
    parser.add_argument('--no-refine', action='store_true', help='skip the FFmpeg shot search')
    parser.add_argument('--female-ref', help='photo of the female anchor')
    parser.add_argument('--male-ref', help='photo of the male anchor')
    args = parser.parse_args(argv)
    config = pg.load_config(args.config if Path(args.config).exists() else None)
    root = pg.data_root(config)
    catalog = pg.read_json(root / 'catalog.json')
    ids = set(args.videos.split(',')) if args.videos else None
    dates = set(args.dates.split(',')) if args.dates else None
    videos = [v for v in catalog['videos'] if v['role'] == 'broadcast'
              and (not ids or v['video_id'] in ids)
              and (not dates or v.get('broadcast_date') in dates)]
    anchors = af.load_anchor_clusters(config)
    label_of = af.anchor_names(config, anchors, args.female_ref, args.male_ref)
    face_dir = root / 'faces'
    done = 0
    for video in videos:
        npz = face_dir / f"{video['video_id']}.npz"
        if not npz.exists():
            print(f"skip {video['video_id']}: no faces file (run anchor_faces.py extract)")
            continue
        with np.load(npz) as z:
            faces = {k: z[k] for k in z.files}
        doc, intervals = segment_broadcast(config, video, faces, anchors, label_of,
                                           refine=not args.no_refine)
        if doc is None:
            print(f"{video['video_id']}: no anchor found on screen. If this program has other "
                  'anchors, raise faces.anchor_count and run anchor_faces.py cluster again.')
            continue
        pg.write_json(root / 'segments' / f"{video['video_id']}.json", doc)
        done += 1
        print(f"{video['video_id']} {video.get('program')} {video.get('broadcast_date')}: "
              f"articles={len(doc['segments'])} needs_review={doc['needs_review_count']} "
              f"anchor_intervals={len(intervals)}")
    print(f'segment files written: {done} -> {root / "segments"}')


if __name__ == '__main__':
    main()
