# -*- coding: utf-8 -*-
# ruff: noqa: E501  (한글 안내 문장은 화면 폭 계산상 길게 잡힘)
r"""유튜브 기사 클립에서 "앞뒤를 어떻게 자르는지" 규칙을 배웁니다.

    python clip_rules.py measure     # 받아 둔 클립마다 앞 무음, 끝 무음, 끝맺음 방식 재기
    python clip_rules.py summarize   # 잰 값으로 규칙 만들기 -> clip_rules.json, clip_rules.md

클립은 정답이 아니라 "편집 습관"의 예시입니다. 최종 프로그램은 자른 클립을 바로 유튜브에
올리므로 그때는 비교할 클립이 없습니다. 그래서 여기서 배운 숫자만으로 앞뒤를 다듬습니다
(cut_one_broadcast.py가 clip_rules.json이 있으면 자동으로 씁니다).

클립마다 재는 것 (FFmpeg silencedetect + blackdetect 한 번, 자막은 받아 둔 .vtt):
  head_silence_sec   첫 화면부터 첫 소리까지 (앞 무음 길이)
  tail_silence_sec   마지막 소리부터 클립 끝까지 (끝 무음 길이)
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

import pg_common as pg

SCHEMA_MEASURE = 'kbc.clip-head-tail/1'
SCHEMA_RULES = 'kbc.clip-rules/1'
DEFAULTS = {
    'silence_db': -45.0,  # 이보다 작은 소리는 무음
    'silence_min_sec': 0.05,  # 이만큼 이어져야 무음
    'black_pix_th': 0.10,
    'black_min_sec': 0.03,
    'signoff_window_sec': 20.0,  # 끝에서 이만큼 안에 기자 끝인사가 있으면 signoff
    'min_samples': 5,  # 규칙을 만들 최소 클립 수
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


def measure_from(stderr, video_start, video_end, audio_start, cues, params):
    silences, blacks = parse_intervals(stderr, video_end)
    if audio_start > video_start + 0.01:  # audio begins after the picture: that gap is silence too
        silences.append((video_start, audio_start))
    head_sil, tail_sil = edge_lengths(silences, video_start, video_end)
    head_black, tail_black = edge_lengths(blacks, video_start, video_end)
    so = signoff_end(cues, video_end, params['signoff_window_sec'])
    return {
        'duration_sec': round(video_end - video_start, 3),
        'head_silence_sec': head_sil,
        'tail_silence_sec': tail_sil,
        'head_black_sec': head_black,
        'tail_black_sec': tail_black,
        'ending': 'signoff' if so is not None else 'anchor_or_other',
        'signoff_to_end_sec': None if so is None else round(video_end - so, 3),
    }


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


def build_rules(rows, min_samples=5):
    """Measurements -> rules. Each number is the median of the clips (p25~p75 = usual range)."""
    ok = [r for r in rows if r.get('status') == 'ok']
    so = [r for r in ok if r['ending'] == 'signoff']
    other = [r for r in ok if r['ending'] != 'signoff']
    stats = {
        'head_silence_sec': describe([r['head_silence_sec'] for r in ok]),
        'tail_silence_sec': describe([r['tail_silence_sec'] for r in ok]),
        'tail_silence_signoff_sec': describe([r['tail_silence_sec'] for r in so]),
        'tail_silence_other_sec': describe([r['tail_silence_sec'] for r in other]),
        'signoff_to_end_sec': describe([r['signoff_to_end_sec'] for r in so]),
        'head_black_sec': describe([r['head_black_sec'] for r in ok]),
        'tail_black_sec': describe([r['tail_black_sec'] for r in ok]),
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
    }
    return {
        'clips_measured': len(ok),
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
        '| 무엇 | 가운데 값 | 보통 범위 | 클립 수 |',
        '|---|---|---|---|',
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


def cmd_measure(config, params, limit=None, force=False):
    root = pg.data_root(config)
    catalog = pg.read_json(root / 'catalog.json')
    clips = [v for v in catalog['videos'] if v['role'] == 'clip' and v.get('local_media')]
    clips.sort(key=lambda v: v.get('broadcast_date') or '', reverse=True)
    if limit:
        clips = clips[:limit]
    path = root / 'rules' / 'clip_measurements.json'
    old = {}
    if path.exists() and not force:
        old = {r['video_id']: r for r in pg.read_json(path).get('clips', [])}
    rows = []
    for n, v in enumerate(clips, 1):
        if v['video_id'] in old and old[v['video_id']].get('status') == 'ok':
            rows.append(old[v['video_id']])
            continue
        row = {'video_id': v['video_id'], 'title': v.get('title'), 'date': v.get('broadcast_date')}
        try:
            v0, v1, a0 = probe(v['local_media'], config['tools']['ffprobe'])
            err = run_detect(v['local_media'], params, config['tools']['ffmpeg'])
            row.update(measure_from(err, v0, v1, a0, clip_cues(v), params), status='ok')
        except (subprocess.CalledProcessError, OSError, ValueError) as e:
            row.update(status='error', error=str(e)[:300])
        rows.append(row)
        if row['status'] == 'ok':
            print(
                f'[{n}/{len(clips)}] {v["video_id"]} 앞 무음 {row["head_silence_sec"]}초, '
                f'끝 무음 {row["tail_silence_sec"]}초, 끝맺음 {row["ending"]}',
                flush=True,
            )
        else:
            print(f'[{n}/{len(clips)}] {v["video_id"]} 실패: {row["error"]}', flush=True)
    pg.write_json(
        path,
        {
            'schema_version': SCHEMA_MEASURE,
            'generated_at': pg.now(),
            'params': params,
            'clips': rows,
        },
    )
    print(f'잰 클립 {sum(r["status"] == "ok" for r in rows)}개 -> {path}')
    return rows


def cmd_summarize(config, params):
    root = pg.data_root(config)
    rows = pg.read_json(root / 'rules' / 'clip_measurements.json')['clips']
    result = build_rules(rows, params['min_samples'])
    doc = {
        'schema_version': SCHEMA_RULES,
        'generated_at': pg.now(),
        'params': params,
        **result,
    }
    pg.write_json(root / 'rules' / 'clip_rules.json', doc)
    (root / 'rules' / 'clip_rules.md').write_text(render_md(result, params), encoding='utf-8')
    print(render_md(result, params))
    print(f'규칙 파일: {root / "rules" / "clip_rules.json"}')
    return doc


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
