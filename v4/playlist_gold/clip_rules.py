# -*- coding: utf-8 -*-
# ruff: noqa: E501  (한글 안내 문장은 화면 폭 계산상 길게 잡힘)
r"""유튜브 기사 클립에서 "앞뒤를 어떻게 자르는지" 규칙을 배웁니다.

    python clip_rules.py measure     # 받아 둔 클립마다 앞 무음, 끝 무음, 끝맺음 방식 재기
    python clip_rules.py summarize   # 잰 값으로 규칙 만들기 -> clip_rules.json, clip_rules.md

클립은 정답이 아니라 "편집 습관"의 예시입니다. 최종 프로그램은 자른 클립을 바로 유튜브에
올리므로 그때는 비교할 클립이 없습니다. 그래서 여기서 배운 숫자만으로 앞뒤를 다듬습니다
(cut_one_broadcast.py가 clip_rules.json이 있으면 자동으로 씁니다).

완성된 클립 끝에는 모든 클립에 똑같이 붙는 엔딩 화면이 있습니다(앞에 붙는 화면이 있을 수도 있음).
이 화면은 방송에서 잘라 온 부분이 아니므로, 먼저 클립들의 끝(앞)을 서로 맞대서 공통 화면을 찾고
그 길이만큼 빼고 잽니다. 찾은 화면은 rules/end_card.mp4(head_card.mp4)로 저장해 우리 클립에 붙입니다.

클립마다 재는 것 (공통 화면을 뺀 "본문" 기준, FFmpeg silencedetect + blackdetect, 자막 .vtt):
  head_card_sec / tail_card_sec   앞/끝에 붙은 공통 화면 길이
  head_silence_sec   본문 첫 화면부터 첫 소리까지 (앞 무음 길이)
  tail_silence_sec   마지막 소리부터 본문 끝까지 (끝 무음 길이)
  head_black_sec / tail_black_sec   처음·끝의 검은 화면 길이
  ending             signoff(마지막 20초 안에 "KBC 000입니다") / anchor_or_other
  signoff_to_end_sec 기자 끝인사 자막이 끝난 뒤 클립이 끝나기까지 (자막 시각이라 ±0.5초쯤 흔들림)

결과: <data_root>/rules/clip_measurements.json, <data_root>/rules/clip_rules.json, clip_rules.md
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

import numpy as np
import pg_common as pg

SCHEMA_MEASURE = 'kbc.clip-head-tail/2'
SCHEMA_RULES = 'kbc.clip-rules/1'
DEFAULTS = {
    'silence_db': -45.0,  # 이보다 작은 소리는 무음
    'silence_min_sec': 0.05,  # 이만큼 이어져야 무음
    'black_pix_th': 0.10,
    'black_min_sec': 0.03,
    'signoff_window_sec': 20.0,  # 끝에서 이만큼 안에 기자 끝인사가 있으면 signoff
    'min_samples': 5,  # 규칙을 만들 최소 클립 수
    'edge_sec': 15.0,  # 공통 화면을 찾을 때 볼 앞/끝 길이
    'edge_fps': 10,  # 그 구간을 1초에 몇 장 볼지
    'card_diff': 12.0,  # 화면 차이(0~255 평균)가 이보다 작으면 같은 화면
    'card_min_sec': 0.3,  # 이보다 짧으면 공통 화면이 아님
    'card_floor': 6.0,  # 이 차이보다 작으면 늘 같은 화면으로 봄 (인코딩 잡음 허용)
    'card_stop_frames': 3,  # 다른 화면이 이만큼 연달아 나와야 엔딩이 끝난 것으로 봄
    'card_min_share': 0.6,  # 클립의 이만큼 이상에 있어야 공통 화면
    'max_tail_silence_sec': 2.0,  # 끝 무음 규칙이 이보다 길면 엔딩을 덜 뺀 것으로 보고 이 값으로 줄임
    # 앞쪽 공통 화면은 기본으로 찾지 않습니다: 같은 앵커·같은 스튜디오 화면이 비슷해서
    # 앵커 소개 부분을 공통 화면으로 잘못 볼 수 있습니다. 필요하면 config에서 true로.
    'detect_head_card': False,
}
SIGNOFF = re.compile(
    r'(?:KBC|kbc|케이비씨|케이비시)\s*(?:뉴스\s*)?([가-힣]{2,4})\s*(?:기자\s*)?입니다'
)
SILENCE_START = re.compile(r'silence_start:\s*(-?[\d.]+)')
SILENCE_END = re.compile(r'silence_end:\s*(-?[\d.]+)')
BLACK = re.compile(r'black_start:\s*(-?[\d.]+)\s+black_end:\s*(-?[\d.]+)')


# ================================================================ pure logic (tested)
def parse_intervals(stderr, total_end=None):
    """FFmpeg stderr -> (silences, blacks) as [(start, end)]. A silence still open at EOF ends at total_end."""
    silences, blacks = [], []
    open_start = None
    for line in stderr.splitlines():
        m = SILENCE_START.search(line)
        if m:
            open_start = float(m.group(1))
        m = SILENCE_END.search(line)
        if m and open_start is not None:
            silences.append((max(0.0, open_start), float(m.group(1))))
            open_start = None
        m = BLACK.search(line)
        if m:
            blacks.append((float(m.group(1)), float(m.group(2))))
    if open_start is not None and total_end is not None:
        silences.append((max(0.0, open_start), total_end))
    return silences, blacks


def edge_lengths(intervals, start, end, tol=0.04):
    """Length of the interval touching start (head) and the one touching end (tail)."""
    head = tail = 0.0
    for a, b in intervals:
        if a <= start + tol and b > start:
            head = max(head, b - start)
        if b >= end - tol and a < end:
            tail = max(tail, end - a)
    return round(head, 3), round(tail, 3)


def signoff_end(cues, clip_end, window_sec):
    """End time of the last reporter sign-off cue within window_sec of the end, or None."""
    found = None
    for c in cues:
        if c['end_sec'] >= clip_end - window_sec and SIGNOFF.search(c['text']):
            found = c['end_sec'] if found is None else max(found, c['end_sec'])
    return found


def raw_from(stderr, video_start, video_end, audio_start, cues):
    """Everything measured once per clip (kept so the card length can change later)."""
    silences, blacks = parse_intervals(stderr, video_end)
    if audio_start > video_start + 0.01:  # audio begins after the picture: that gap is silence too
        silences.append((video_start, audio_start))
    return {
        'video_start': video_start,
        'video_end': video_end,
        'silences': [list(x) for x in silences],
        'blacks': [list(x) for x in blacks],
        'signoff_cue_ends': [c['end_sec'] for c in cues if SIGNOFF.search(c['text'])],
    }


def measure_raw(raw, params, head_card=0.0, tail_card=0.0):
    """Head/tail measurements of the clip body, i.e. without the shared head/end screens."""
    start = raw['video_start'] + head_card
    end = raw['video_end'] - tail_card
    silences = [tuple(x) for x in raw['silences']]
    blacks = [tuple(x) for x in raw['blacks']]
    head_sil, tail_sil = edge_lengths(silences, start, end)
    head_black, tail_black = edge_lengths(blacks, start, end)
    near = [t for t in raw['signoff_cue_ends'] if end - params['signoff_window_sec'] <= t <= end + 0.5]
    so = max(near) if near else None
    return {
        'duration_sec': round(end - start, 3),
        'head_card_sec': round(head_card, 3),
        'tail_card_sec': round(tail_card, 3),
        'head_silence_sec': head_sil,
        'tail_silence_sec': tail_sil,
        'head_black_sec': head_black,
        'tail_black_sec': tail_black,
        'ending': 'signoff' if so is not None else 'anchor_or_other',
        'signoff_to_end_sec': None if so is None else round(end - so, 3),
    }


def measure_from(stderr, video_start, video_end, audio_start, cues, params):
    return measure_raw(raw_from(stderr, video_start, video_end, audio_start, cues), params)


def card_lengths(seqs, step, params):
    """Find a screen shared by the clips at one edge.

    seqs: per clip, small gray frames ordered from the edge inward (index 0 = first/last frame).
    Template[k] = pixel median of every clip's k-th frame from the edge. A clip has the card for
    as long as its frames stay close to the template. Returns (per-clip seconds, card seconds);
    card seconds is 0 when fewer than card_min_share of the clips have it."""
    seqs = [np.asarray(x, dtype=np.float32) for x in seqs if len(x)]
    if len(seqs) < 3:
        return [0.0] * len(seqs), 0.0
    longest = max(len(x) for x in seqs)
    template = []
    for k in range(longest):
        frames = [x[k] for x in seqs if len(x) > k]
        if len(frames) < 3:
            break
        template.append(np.median(np.stack(frames), axis=0))
    lengths = []
    for x in seqs:
        n = min(len(x), len(template))
        diffs = [float(np.abs(x[k] - template[k]).mean()) for k in range(n)]
        # The card's own frames differ only by encoding noise; the clip body differs a lot.
        # The very last frames are often a still picture (almost no noise), so the limit has a
        # floor (card_floor): without it, ordinary noise later in the card ended the card early
        # and the rest of the card was counted as "end silence" (owner saw +5 s, 2026-12-14).
        # One odd frame does not end the card either: it ends at the first of card_stop_frames
        # frames in a row above the limit.
        noise = float(np.median(diffs[:5] or [0]))
        limit = min(params['card_diff'], max(params['card_floor'], 5 * noise + 0.5))
        run, over = 0, 0
        for k, d in enumerate(diffs):
            if d >= limit:
                over += 1
                if over >= params['card_stop_frames']:
                    break
            else:
                over = 0
                run = k + 1
        sec = run * step
        lengths.append(round(sec, 3) if sec >= params['card_min_sec'] else 0.0)
    have = [v for v in lengths if v > 0]
    if len(have) < params['card_min_share'] * len(lengths):
        return [0.0] * len(lengths), 0.0
    return lengths, round(statistics.median(have), 3)


def describe(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return {'n': 0}
    q = statistics.quantiles(v, n=4) if len(v) >= 2 else [v[0], v[0], v[0]]
    return {
        'n': len(v),
        'median': round(statistics.median(v), 3),
        'p25': round(q[0], 3),
        'p75': round(q[2], 3),
        'min': round(v[0], 3),
        'max': round(v[-1], 3),
    }


def build_rules(rows, min_samples=5, cards=None, max_tail=None):
    """Measurements -> rules. Each number is the median of the clips (p25~p75 = usual range).

    When the clips share an end card, the tail numbers use only clips where that card was found
    (in the others the card would be counted as silence). A tail rule above max_tail means the
    card was not fully removed; it is cut down to max_tail and flagged."""
    cards = cards or {}
    ok = [r for r in rows if r.get('status') == 'ok']
    has_card = ((cards.get('tail') or {}).get('card_sec') or 0) > 0
    tail_rows = [r for r in ok if r.get('tail_card_sec')] if has_card else ok
    so = [r for r in tail_rows if r['ending'] == 'signoff']
    other = [r for r in tail_rows if r['ending'] != 'signoff']
    stats = {
        'head_silence_sec': describe([r['head_silence_sec'] for r in ok]),
        'tail_silence_sec': describe([r['tail_silence_sec'] for r in tail_rows]),
        'tail_silence_signoff_sec': describe([r['tail_silence_sec'] for r in so]),
        'tail_silence_other_sec': describe([r['tail_silence_sec'] for r in other]),
        'signoff_to_end_sec': describe([r['signoff_to_end_sec'] for r in so]),
        'head_black_sec': describe([r['head_black_sec'] for r in ok]),
        'tail_black_sec': describe([r['tail_black_sec'] for r in ok]),
        'head_card_sec': describe([r.get('head_card_sec') or None for r in ok]),
        'tail_card_sec': describe([r.get('tail_card_sec') or None for r in ok]),
    }

    def med(key, fallback=None):
        s = stats[key]
        return s['median'] if s['n'] >= min_samples else fallback

    head = med('head_silence_sec')
    tail_all = med('tail_silence_sec')
    rules = {
        'head_silence_sec': head,
        'tail_silence_signoff_sec': med('tail_silence_signoff_sec', tail_all),
        'tail_silence_other_sec': med('tail_silence_other_sec', tail_all),
        'signoff_to_end_sec': med('signoff_to_end_sec'),
        'head_card_sec': (cards.get('head') or {}).get('card_sec') or 0.0,
        'head_card_file': (cards.get('head') or {}).get('file'),
        'end_card_sec': (cards.get('tail') or {}).get('card_sec') or 0.0,
        'end_card_file': (cards.get('tail') or {}).get('file'),
    }
    capped = {}
    if max_tail is not None:
        for key in ('tail_silence_signoff_sec', 'tail_silence_other_sec'):
            if rules[key] is not None and rules[key] > max_tail:
                capped[key] = rules[key]
                rules[key] = max_tail
    return {
        'clips_measured': len(ok),
        'clips_without_end_card': len(ok) - len(tail_rows),
        'tail_capped_from': capped,
        'clips_signoff': len(so),
        'enough_data': head is not None,
        'rules': rules,
        'stats': stats,
    }


def adjust_cut(start, end, speech, rules, fps=30000 / 1001, max_shift_head=3.0, max_shift_tail=8.0):
    """한 기사 [start, end)의 앞뒤를 규칙대로 다듬습니다 (정답 클립 없이).

    speech: 방송에서 소리가 나는 구간 [(a, b)] (짧은 숨 쉬는 틈은 이미 메운 것).
    앞: 컷 근처에서 처음 소리가 시작되는 곳 - head_silence. 뒤: 컷 앞 마지막 소리가 끝나는 곳 + tail_silence.
    컷 위치에서 소리가 끊기지 않고 이어지면(말하는 중) 그쪽은 원래 컷을 둡니다. 프레임에 맞춥니다."""
    out_start, out_end = start, end
    head = rules.get('head_silence_sec')
    talking_at_start = any(a < start - 0.05 and b > start + 0.05 for a, b in speech)
    if head is not None and not talking_at_start:
        onsets = [a for a, b in speech if start - 0.5 <= a <= start + max_shift_head]
        if onsets:
            out_start = max(0.0, min(onsets) - head)
    tail = rules.get('tail_silence_other_sec')
    talking_at_end = any(a < end - 0.05 and b > end + 0.05 for a, b in speech)
    if tail is not None and not talking_at_end:
        offsets = [b for a, b in speech if end - max_shift_tail <= b <= end + 0.5]
        if offsets:
            out_end = max(offsets) + tail
    if out_end - out_start < 3.0:
        return start, end

    def snap(t, original):
        return original if t == original else round(round(t * fps) / fps, 3)

    return snap(out_start, start), snap(out_end, end)


def speech_from_silences(silences, start, end, min_pause=0.15):
    """Sound intervals within [start, end): the complement of silences at least min_pause long
    (shorter gaps are pauses between words, not edit points)."""
    out, t = [], start
    for a, b in sorted(x for x in silences if x[1] - x[0] >= min_pause):
        if b <= t:
            continue
        if a > t:
            out.append((t, min(a, end)))
        t = max(t, b)
        if t >= end:
            break
    if t < end:
        out.append((t, end))
    return [(round(a, 3), round(b, 3)) for a, b in out if b > a]


def render_md(result, params):
    s, r = result['stats'], result['rules']

    def line(label, key, unit='초'):
        x = s[key]
        if not x['n']:
            return f'| {label} | - | - | 0 |'
        return f'| {label} | {x["median"]}{unit} | {x["p25"]} ~ {x["p75"]}{unit} | {x["n"]} |'

    rows = [
        '# 유튜브 클립 앞뒤 자르기 규칙',
        '',
        f'- 만든 시각: {pg.now()}',
        f'- 잰 클립: {result["clips_measured"]}개 (끝에 기자 끝인사가 있는 클립 {result["clips_signoff"]}개)',
        f'- 무음 기준: {params["silence_db"]} dB보다 작은 소리가 {params["silence_min_sec"]}초 넘게 이어지면 무음',
        '- "보통 범위"는 클립 절반이 들어가는 범위(25%~75%)입니다.',
        '',
        '- 클립 끝(앞)에 모든 클립에 똑같이 붙는 화면은 먼저 빼고 쟀습니다. 아래 값은 그 화면을 뺀 본문 기준입니다.',
        '',
        '| 무엇 | 가운데 값 | 보통 범위 | 클립 수 |',
        '|---|---|---|---|',
        line('끝에 붙은 공통 화면(엔딩)', 'tail_card_sec'),
        line('앞에 붙은 공통 화면', 'head_card_sec'),
        line('앞 무음 (첫 화면 → 첫 소리)', 'head_silence_sec'),
        line('끝 무음 (마지막 소리 → 끝)', 'tail_silence_sec'),
        line('끝 무음 - 기자 끝인사로 끝나는 클립', 'tail_silence_signoff_sec'),
        line('끝 무음 - 그 밖의 클립', 'tail_silence_other_sec'),
        line('기자 끝인사 자막 끝 → 클립 끝', 'signoff_to_end_sec'),
        line('앞 검은 화면', 'head_black_sec'),
        line('끝 검은 화면', 'tail_black_sec'),
        '',
        '## 자동 컷에 쓰는 규칙',
        '',
    ]
    if not result['enough_data']:
        rows.append(
            f'- 클립이 {params["min_samples"]}개보다 적어서 규칙을 만들지 않았습니다. 클립을 더 받아 주세요.'
        )
    else:
        rows += [
            f'- 기사 시작: 첫 소리보다 **{r["head_silence_sec"]}초** 앞에서 자릅니다.',
            f'- 기사 끝: 마지막 소리 뒤 **{r["tail_silence_other_sec"]}초**에서 자릅니다.',
        ]
        for key, value in (result.get('tail_capped_from') or {}).items():
            rows.append(
                f'- 주의: 끝 무음이 {value}초로 너무 길게 나왔습니다. 엔딩 화면을 다 빼지 못한 것 같아 '
                f'{r[key]}초로 줄였습니다. rules\\end_card.mp4가 엔딩 전체인지 확인해 주세요.'
            )
        if result.get('clips_without_end_card'):
            rows.append(
                f'- 엔딩을 찾지 못한 클립 {result["clips_without_end_card"]}개는 끝 무음 계산에서 뺐습니다.'
            )
        if r.get('end_card_file'):
            rows.append(
                f'- 끝에 공통 엔딩 화면 **{r["end_card_sec"]}초**({r["end_card_file"]})를 붙입니다.'
            )
        else:
            rows.append('- 끝에 공통으로 붙은 화면은 찾지 못했습니다.')
        if r.get('head_card_file'):
            rows.append(f'- 앞에 공통 화면 **{r["head_card_sec"]}초**({r["head_card_file"]})를 붙입니다.')
        if r.get('signoff_to_end_sec') is not None:
            rows.append(
                f'- 참고: 기자 끝인사가 있으면 그 자막이 끝나고 약 {r["signoff_to_end_sec"]}초 뒤에 클립이 끝납니다.'
            )
    return '\n'.join(rows) + '\n'


# ================================================================ PC part
def probe(path, ffprobe):
    out = subprocess.run(
        [
            pg.find_tool(ffprobe),
            '-v',
            'error',
            '-show_entries',
            'stream=codec_type,start_time,duration:format=duration',
            '-of',
            'json',
            str(path),
        ],
        check=True,
        capture_output=True,
    ).stdout
    info = json.loads(out or b'{}')

    def first(kind, key):
        for s in info.get('streams', []):
            if s.get('codec_type') == kind and s.get(key) not in (None, 'N/A'):
                return float(s[key])
        return None

    v0 = first('video', 'start_time') or 0.0
    vd = first('video', 'duration') or float(info.get('format', {}).get('duration') or 0)
    a0 = first('audio', 'start_time')
    return v0, v0 + vd, (v0 if a0 is None else a0)


def run_detect(path, params, ffmpeg, video=True):
    cmd = [pg.find_tool(ffmpeg), '-nostdin', '-hide_banner', '-i', str(path)]
    if video:
        cmd += ['-vf', f'blackdetect=d={params["black_min_sec"]}:pix_th={params["black_pix_th"]}']
    else:
        cmd += ['-vn']
    cmd += [
        '-af',
        f'silencedetect=n={params["silence_db"]}dB:d={params["silence_min_sec"]}',
        '-f',
        'null',
        '-',
    ]
    proc = subprocess.run(cmd, capture_output=True)
    return proc.stderr.decode('utf-8', 'replace')


def clip_cues(video):
    import cut_one_broadcast as co

    subs = [Path(p) for p in video.get('local_subtitles') or []]
    subs.sort(key=lambda p: (0 if re.search(r'\.ko\.vtt$', p.name) else 1, p.name))
    if not subs:
        return []
    return co.parse_vtt(subs[0].read_text(encoding='utf-8-sig', errors='replace'))


def edge_frames(path, params, ffmpeg, video_start, video_end):
    """Small gray frames of the first and last edge_sec seconds, each ordered from the edge inward."""
    w, h = 64, 36
    fps = params['edge_fps']
    sec = min(params['edge_sec'], (video_end - video_start) / 2)

    def grab(seek):
        cmd = [pg.find_tool(ffmpeg), '-nostdin', '-v', 'error', '-ss', f'{seek:.3f}', '-i', str(path),
               '-t', f'{sec:.3f}', '-an', '-vf', f'fps={fps},scale={w}:{h},format=gray',
               '-f', 'rawvideo', '-']
        data = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.uint8)
        n = data.size // (w * h)
        return data[: n * w * h].reshape(n, h, w)

    head = grab(0.0)
    tail = grab(max(0.0, video_end - video_start - sec))[::-1]
    return head, tail


def save_card(path, src, start, length, ffmpeg):
    cmd = [pg.find_tool(ffmpeg), '-nostdin', '-v', 'error', '-y', '-ss', f'{start:.3f}', '-i', str(src),
           '-t', f'{length:.3f}', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
           '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', str(path)]
    subprocess.run(cmd, check=True)


def cmd_measure(config, params, limit=None, force=False):
    root = pg.data_root(config)
    catalog = pg.read_json(root / 'catalog.json')
    clips = [v for v in catalog['videos'] if v['role'] == 'clip' and v.get('local_media')]
    clips.sort(key=lambda v: v.get('broadcast_date') or '', reverse=True)
    if limit:
        clips = clips[:limit]
    folder = root / 'rules'
    path = folder / 'clip_measurements.json'
    old = {}
    if path.exists() and not force:
        doc = pg.read_json(path)
        if doc.get('schema_version') == SCHEMA_MEASURE:
            old = {r['video_id']: r for r in doc.get('clips', [])}
    rows, edges = [], {}
    say_every = max(1, len(clips) // 20)
    print(f'클립 {len(clips)}개의 소리와 앞·끝 화면을 잽니다.', flush=True)
    for n, v in enumerate(clips, 1):
        row = {'video_id': v['video_id'], 'title': v.get('title'), 'date': v.get('broadcast_date'),
               'local_media': v['local_media']}
        npz = folder / 'edges' / f'{v["video_id"]}.npz'
        try:
            prev = old.get(v['video_id'])
            if prev and prev.get('status') == 'ok' and prev.get('raw') and npz.exists():
                row['raw'] = prev['raw']
            else:
                v0, v1, a0 = probe(v['local_media'], config['tools']['ffprobe'])
                err = run_detect(v['local_media'], params, config['tools']['ffmpeg'])
                row['raw'] = raw_from(err, v0, v1, a0, clip_cues(v))
            if npz.exists():
                with np.load(npz) as z:
                    edges[v['video_id']] = (z['head'], z['tail'])
            else:
                head, tail = edge_frames(v['local_media'], params, config['tools']['ffmpeg'],
                                         row['raw']['video_start'], row['raw']['video_end'])
                npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(npz, head=head, tail=tail)
                edges[v['video_id']] = (head, tail)
            row['status'] = 'ok'
        except (subprocess.CalledProcessError, OSError, ValueError) as e:
            row.update(status='error', error=str(e)[:300])
            print(f'[{n}/{len(clips)}] {v["video_id"]} 실패: {row["error"]}', flush=True)
        rows.append(row)
        if n % say_every == 0 or n == len(clips):
            print(f'  {n}/{len(clips)}', flush=True)

    ok = [r for r in rows if r['status'] == 'ok']
    step = 1.0 / params['edge_fps']
    if params['detect_head_card']:
        head_len, head_card = card_lengths([edges[r['video_id']][0] for r in ok], step, params)
    else:
        head_len, head_card = [0.0] * len(ok), 0.0
    tail_len, tail_card = card_lengths([edges[r['video_id']][1] for r in ok], step, params)
    for r, hl, tl in zip(ok, head_len, tail_len):
        r.update(measure_raw(r['raw'], params, hl, tl))
    cards = {}
    for edge, lengths, card, name in (('head', head_len, head_card, 'head_card.mp4'),
                                      ('tail', tail_len, tail_card, 'end_card.mp4')):
        info = {'card_sec': card, 'clips_with_card': sum(x > 0 for x in lengths), 'file': None}
        if card > 0:
            # the clip whose card length is closest to the typical one gives the picture
            best = min((r for r, x in zip(ok, lengths) if x > 0), key=lambda r: abs(
                (r['head_card_sec'] if edge == 'head' else r['tail_card_sec']) - card))
            raw = best['raw']
            start = raw['video_start'] if edge == 'head' else raw['video_end'] - card
            save_card(folder / name, best['local_media'], start - raw['video_start'], card,
                      config['tools']['ffmpeg'])
            info.update(file=name, source_clip=best['video_id'])
        cards[edge] = info
        label = '끝' if edge == 'tail' else '앞'
        if card > 0:
            print(f'{label}에 붙은 공통 화면: {card}초 (클립 {info["clips_with_card"]}/{len(ok)}개) '
                  f'-> {folder / name}', flush=True)
        else:
            print(f'{label}에 붙은 공통 화면: 없음', flush=True)
    for r in ok:
        print(f'  {r["video_id"]} 앞 화면 {r["head_card_sec"]}초, 끝 화면 {r["tail_card_sec"]}초, '
              f'앞 무음 {r["head_silence_sec"]}초, 끝 무음 {r["tail_silence_sec"]}초, {r["ending"]}')
    pg.write_json(path, {'schema_version': SCHEMA_MEASURE, 'generated_at': pg.now(),
                         'params': params, 'cards': cards, 'clips': rows})
    print(f'잰 클립 {len(ok)}개 -> {path}')
    return rows


def cmd_summarize(config, params):
    root = pg.data_root(config)
    doc = pg.read_json(root / 'rules' / 'clip_measurements.json')
    if doc.get('schema_version') != SCHEMA_MEASURE:
        raise SystemExit('예전 형식의 측정 파일입니다. 먼저 python clip_rules.py measure 를 다시 실행하세요.')
    result = build_rules(doc['clips'], params['min_samples'], doc.get('cards'),
                         params['max_tail_silence_sec'])
    out = {
        'schema_version': SCHEMA_RULES,
        'generated_at': pg.now(),
        'params': params,
        **result,
    }
    pg.write_json(root / 'rules' / 'clip_rules.json', out)
    (root / 'rules' / 'clip_rules.md').write_text(render_md(result, params), encoding='utf-8')
    print(render_md(result, params))
    print(f'규칙 파일: {root / "rules" / "clip_rules.json"}')
    return out


def load_rules(config):
    path = pg.data_root(config) / 'rules' / 'clip_rules.json'
    if not path.exists():
        return None
    doc = pg.read_json(path)
    return doc if doc.get('enough_data') else None


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('command', choices=['measure', 'summarize', 'all'])
    ap.add_argument('--config', default=str(pg.HERE / 'config.json'))
    ap.add_argument('--limit', type=int, help='최근 클립 N개만')
    ap.add_argument('--force', action='store_true', help='이미 잰 클립도 다시 재기')
    ap.add_argument('--silence-db', type=float)
    args = ap.parse_args(argv)
    config = pg.load_config(args.config if Path(args.config).exists() else None)
    params = dict(DEFAULTS, **config.get('clip_rules', {}))
    if args.silence_db is not None:
        params['silence_db'] = args.silence_db
    if args.command in ('measure', 'all'):
        cmd_measure(config, params, args.limit, args.force)
    if args.command in ('summarize', 'all'):
        cmd_summarize(config, params)


if __name__ == '__main__':
    main()
