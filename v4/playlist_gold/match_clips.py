# -*- coding: utf-8 -*-
r"""Step 2 (audio): find every article clip inside the full broadcasts by audio matching.

    python match_clips.py run  --config config.json            # all catalog clips
    python match_clips.py run  --dates 2026-10-28 --config config.json
    python match_clips.py pair --broadcast FULL.mp4 --clip CLIP.mp4   # one pair, prints JSON

Each clip is searched in every broadcast (morningwide and 8news) within date_window_days of
its date, and every good match is kept: the same report can air in both programs, and the
same article can exist as several clips (female/male anchor versions). A clip whose anchor
intro differs from the broadcast's still matches on the report body (`intro_matched: false`).

Method: log band-energy features (20 ms hop) -> normalized cross-correlation (FFT) of a head,
middle and tail window of the clip against the broadcast -> sample-level refinement -> per-
second coverage check at the found offset. Results:

    <data_root>/matches/matches.json      every clip, all broadcasts tried, offsets, scores
then verify_cuts.py compares them with the step-1 cuts (segment_broadcast.py) and writes
    <data_root>/labels/<broadcast_id>.json   kbc.boundary-labels/1 (one file per broadcast)
    <data_root>/matches/review_queue.csv     articles and clips that need a human look

Times are seconds on the broadcast's video axis (first decoded video frame = 0).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pg_common as pg

# a match with one of these is never used to check a cut
REJECT_FLAGS = {'anchors_disagree', 'out_of_bounds'}


# ---------------------------------------------------------------- features
def band_edges(sample_rate, n_fft, n_bands=32, fmin=100.0, fmax=7000.0):
    fmax = min(fmax, sample_rate / 2 - 1)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    edges = np.geomspace(fmin, fmax, n_bands + 1)
    idx = np.searchsorted(freqs, edges)
    idx = np.maximum.accumulate(np.maximum(idx, 1))
    for i in range(1, len(idx)):  # every band needs at least one bin
        idx[i] = max(idx[i], idx[i - 1] + 1)
    return np.minimum(idx, len(freqs))


def features(audio, sample_rate, hop_sec=0.02, n_bands=32, chunk_frames=20000):
    """Return (T, n_bands) float32 log band energies; frame t starts at sample t*hop."""
    hop = int(round(hop_sec * sample_rate))
    win = 2 * hop
    n_fft = 1 << (win - 1).bit_length()
    if audio.size < win:
        audio = np.pad(audio, (0, win - audio.size))
    n_frames = 1 + (audio.size - win) // hop
    edges = band_edges(sample_rate, n_fft, n_bands)
    window = np.hanning(win).astype(np.float32)
    out = np.empty((n_frames, n_bands), dtype=np.float32)
    for start in range(0, n_frames, chunk_frames):
        stop = min(n_frames, start + chunk_frames)
        frames = np.lib.stride_tricks.sliding_window_view(
            audio[start * hop:(stop - 1) * hop + win], win)[::hop]
        power = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)) ** 2
        csum = np.concatenate([np.zeros((power.shape[0], 1)), np.cumsum(power, axis=1)], axis=1)
        bands = csum[:, edges[1:]] - csum[:, edges[:-1]]
        out[start:stop] = np.log10(bands + 1e-9)
    return out


# ---------------------------------------------------------------- correlation
class Searcher:
    """Normalized cross-correlation of short multi-band templates against one long signal."""

    def __init__(self, signal, max_template):
        self.s = np.asarray(signal, dtype=np.float64)
        n = self.s.shape[0]
        self.nfft = 1 << (n + max_template - 1).bit_length()
        self.fs = np.fft.rfft(self.s, n=self.nfft, axis=0)
        self.cs1 = np.vstack([np.zeros((1, self.s.shape[1])), np.cumsum(self.s, axis=0)])
        self.cs2 = np.concatenate([[0.0], np.cumsum((self.s ** 2).sum(axis=1))])

    def ncc(self, template):
        t = np.asarray(template, dtype=np.float64)
        length = t.shape[0]
        n = self.s.shape[0]
        if length > n:
            return np.zeros(0)
        tc = t - t.mean(axis=0)
        tnorm = math.sqrt(float((tc ** 2).sum()))
        if tnorm < 1e-6:
            return np.zeros(n - length + 1)
        ft = np.fft.rfft(tc, n=self.nfft, axis=0)
        num = np.fft.irfft((self.fs * np.conj(ft)).sum(axis=1), n=self.nfft)[:n - length + 1]
        w1 = self.cs1[length:] - self.cs1[:-length]
        w2 = self.cs2[length:] - self.cs2[:-length]
        var = w2 - (w1 ** 2).sum(axis=1) / length
        return num / (tnorm * np.sqrt(np.maximum(var, 1e-9)))


def local_ncc(a, b):
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    na, nb = math.sqrt(float((a ** 2).sum())), math.sqrt(float((b ** 2).sum()))
    if na < 1e-6 or nb < 1e-6:
        return None
    return float((a * b).sum() / (na * nb))


def parabolic(values, k):
    if 0 < k < len(values) - 1:
        a, b, c = values[k - 1], values[k], values[k + 1]
        denom = a - 2 * b + c
        if abs(denom) > 1e-12:
            return k + 0.5 * (a - c) / denom
    return float(k)


def anchor_windows(n_frames, anchor_frames):
    if n_frames <= anchor_frames * 2:
        length = max(1, n_frames - 2)
        return [('whole', max(0, (n_frames - length) // 2), length)]
    margin = min(int(0.4 * anchor_frames), (n_frames - anchor_frames) // 2)
    return [('head', margin, anchor_frames),
            ('middle', (n_frames - anchor_frames) // 2, anchor_frames),
            ('tail', n_frames - margin - anchor_frames, anchor_frames)]


def refine_samples(b_audio, c_audio, lag_sec, clip_t0, sr, length_sec=2.0, radius_sec=0.06):
    """Sample-level lag refinement around lag_sec using raw waveforms."""
    n = int(length_sec * sr)
    r = int(radius_sec * sr)
    c0 = int(clip_t0 * sr)
    seg = c_audio[c0:c0 + n].astype(np.float64)
    b0 = int(round((clip_t0 + lag_sec) * sr)) - r
    if seg.size < n or b0 < 0 or b0 + n + 2 * r > b_audio.size:
        return None, None
    ref = b_audio[b0:b0 + n + 2 * r].astype(np.float64)
    seg = seg - seg.mean()
    if np.sqrt((seg ** 2).sum()) < 1e-6:
        return None, None
    num = np.correlate(ref, seg, mode='valid')
    c1 = np.concatenate([[0.0], np.cumsum(ref)])
    c2 = np.concatenate([[0.0], np.cumsum(ref ** 2)])
    var = (c2[n:] - c2[:-n]) - (c1[n:] - c1[:-n]) ** 2 / n
    score = num / (np.sqrt((seg ** 2).sum()) * np.sqrt(np.maximum(var, 1e-12)))
    k = int(np.argmax(score))
    best = parabolic(score, k)
    return (b0 + best - c0) / sr, float(score[k])


# ---------------------------------------------------------------- one pair
def match_pair(b_feat, c_feat, params, searcher=None, b_audio=None, c_audio=None):
    """Locate clip features inside broadcast features. Returns dict in clip-audio seconds."""
    hop = params['hop_sec']
    anchor_frames = int(round(params['anchor_sec'] / hop))
    searcher = searcher or Searcher(b_feat, anchor_frames)
    anchors = []
    for name, start, length in anchor_windows(len(c_feat), anchor_frames):
        if length > anchor_frames:  # searcher FFT sized for anchor_frames; keep it bounded
            start, length = start + (length - anchor_frames) // 2, anchor_frames
        scores = searcher.ncc(c_feat[start:start + length])
        if scores.size == 0:
            continue
        k = int(np.argmax(scores))
        guard = int(round(2.0 / hop))
        masked = scores.copy()
        masked[max(0, k - guard):k + guard + 1] = -np.inf
        second = float(masked.max()) if np.isfinite(masked).any() else 0.0
        peak = float(scores[k])
        anchors.append({'window': name, 'clip_start_sec': round(start * hop, 3),
                        'peak': round(peak, 4), 'second_peak': round(second, 4),
                        'lag_sec': (parabolic(scores, k) - start) * hop})
    if not anchors:
        return {'status': 'clip_longer_than_broadcast', 'flags': ['out_of_bounds'],
                'confidence': 0.0}
    best = max(anchors, key=lambda a: a['peak'])
    lag = best['lag_sec']
    flags = []
    tol = params['anchor_agreement_sec']
    strong = [a for a in anchors if a['peak'] >= params['chunk_threshold']]
    if any(abs(a['lag_sec'] - lag) > tol for a in strong):
        flags.append('anchors_disagree')  # clip pieces sit in different places: edited clip
    elif len(strong) < len(anchors):
        flags.append('partial')  # e.g. the other anchor's intro does not match; not an error
    distinct = 1.0 - max(0.0, best['second_peak']) / best['peak'] if best['peak'] > 0 else 0.0

    refine_score = None
    if b_audio is not None and c_audio is not None:
        sr = params['sample_rate']
        refined, refine_score = refine_samples(b_audio, c_audio, lag, best['clip_start_sec'], sr)
        if refined is not None and refine_score >= 0.6 and abs(refined - lag) <= hop * 2:
            lag = refined
        elif refined is not None:
            flags.append('refine_failed')

    chunk = int(round(params['chunk_sec'] / hop))
    lag_frames = int(round(lag / hop))
    chunk_scores = []
    for start in range(0, len(c_feat) - chunk // 2, chunk):
        stop = min(len(c_feat), start + chunk)
        b0, b1 = start + lag_frames, stop + lag_frames
        if b0 < 0 or b1 > len(b_feat):
            chunk_scores.append(-1.0)  # outside broadcast
            continue
        value = local_ncc(c_feat[start:stop].astype(np.float64), b_feat[b0:b1].astype(np.float64))
        chunk_scores.append(np.nan if value is None else value)
    cs = np.array(chunk_scores, dtype=np.float64)
    informative = ~np.isnan(cs)
    matched = informative & (cs >= params['chunk_threshold'])
    coverage = float(matched.sum() / max(1, informative.sum()))
    clip_dur = len(c_feat) * hop
    span_start, span_end = 0.0, clip_dur
    idx = np.flatnonzero(matched)
    if idx.size:
        lead = cs[:idx[0]]
        if np.any(~np.isnan(lead)):
            span_start = idx[0] * params['chunk_sec']
            flags.append('head_unmatched')
        trail = cs[idx[-1] + 1:]
        if np.any(~np.isnan(trail)):
            span_end = min(clip_dur, (idx[-1] + 1) * params['chunk_sec'])
            flags.append('tail_unmatched')
    if np.any(cs == -1.0):
        flags.append('out_of_bounds')
    # coverage: share of the clip that lines up at this offset; distinctiveness: how far the
    # best alignment stands above the next-best one elsewhere in the broadcast.
    confidence = coverage * min(1.0, distinct / 0.5) * (0.5 if 'anchors_disagree' in flags else 1.0)
    return {
        'status': 'matched',
        'lag_sec': round(lag, 4),
        'span_clip_sec': [round(span_start, 3), round(span_end, 3)],
        'clip_duration_sec': round(clip_dur, 3),
        'confidence': round(max(0.0, min(1.0, confidence)), 4),
        'peak': best['peak'],
        'chunk_ncc_median': median_score(cs),
        'distinctiveness': round(distinct, 4),
        'coverage': round(coverage, 4),
        'refine_score': None if refine_score is None else round(refine_score, 4),
        'anchors': [{**a, 'lag_sec': round(a['lag_sec'], 4)} for a in anchors],
        'flags': flags,
    }


def median_score(chunk_scores):
    valid = chunk_scores[~np.isnan(chunk_scores) & (chunk_scores != -1.0)]
    return round(float(np.median(valid)), 4) if valid.size else None


def accepted(result, params):
    """True when this clip position is good enough to check a cut."""
    return (result.get('status') == 'matched'
            and result['confidence'] >= params['accept_confidence']
            and result['distinctiveness'] >= params['min_distinctiveness']
            and not set(result['flags']) & REJECT_FLAGS)


def needs_review(result, params):
    """Kept for the `pair` command: a clip position that cannot be used as is."""
    return not accepted(result, params) or result['confidence'] < params['review_confidence']


# ---------------------------------------------------------------- media cache
class Media:
    def __init__(self, config, cache_dir=None):
        self.config = config
        self.params = config['match']
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._audio = {}
        self._pinned = {}

    def _key(self, path):
        stat = Path(path).stat()
        raw = json.dumps([str(Path(path).resolve()), stat.st_size, int(stat.st_mtime),
                          self.params['sample_rate'], self.params['hop_sec'], 'v1'])
        return hashlib.sha1(raw.encode()).hexdigest()[:16]

    def _load(self, path):
        tools = self.config['tools']
        return (pg.load_audio(path, self.params['sample_rate'], tools['ffmpeg']),
                pg.probe_start_offset(path, tools['ffprobe']))

    def pin(self, path):
        """Keep one long broadcast decoded while its clips are matched."""
        if path not in self._pinned:
            self._pinned = {path: self._load(path)}
        return self._pinned[path]

    def audio(self, path):
        if path in self._pinned:
            return self._pinned[path]
        if path not in self._audio:
            if len(self._audio) > 8:
                self._audio.clear()
            self._audio[path] = self._load(path)
        return self._audio[path]

    def features(self, path):
        if self.cache_dir:
            target = self.cache_dir / f'{Path(path).stem}_{self._key(path)}.npy'
            if target.exists():
                return np.load(target)
        audio, _ = self.audio(path)
        feat = features(audio, self.params['sample_rate'], self.params['hop_sec'])
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(target, feat)
        return feat


def to_video_axis(result, b_offset, c_offset):
    """Convert clip-audio span + lag into broadcast video-axis seconds.

    start/end: the clip's own first/last moment when its head/tail lines up with the broadcast,
    otherwise the matched part. body_start/body_end: always the matched part only.
    """
    start_a, end_a = result['span_clip_sec']
    shift = result['lag_sec'] + b_offset
    body = (round(start_a + shift, 3), round(end_a + shift, 3))
    if 'head_unmatched' not in result['flags']:
        start_a = -c_offset  # clip's first video frame
    return round(start_a + shift, 3), round(end_a + shift, 3), body


def place(result, b_offset, c_offset):
    """Add broadcast-axis times and intro/outro flags to a match_pair result."""
    if result.get('status') != 'matched':
        return result
    start, end, (body_start, body_end) = to_video_axis(result, b_offset, c_offset)
    result.update({'start_sec': start, 'end_sec': end, 'body_start_sec': body_start,
                   'body_end_sec': body_end,
                   'intro_matched': 'head_unmatched' not in result['flags'],
                   'outro_matched': 'tail_unmatched' not in result['flags']})
    return result


# ---------------------------------------------------------------- whole catalog
def candidate_clips(broadcast, clips, window_days):
    if not broadcast.get('broadcast_date') or not broadcast.get('local_media'):
        return []
    day = dt.date.fromisoformat(broadcast['broadcast_date'])
    return [c for c in clips if c.get('broadcast_date') and c.get('local_media')
            and abs((dt.date.fromisoformat(c['broadcast_date']) - day).days) <= window_days]


def match_catalog(config, catalog, only_dates=None, log=print):
    """Match every clip against every broadcast in its date window. One row per clip."""
    params = config['match']
    root = pg.data_root(config)
    media = Media(config, root / 'cache' / 'features')
    videos = catalog['videos']
    broadcasts = [v for v in videos if v['role'] == 'broadcast']
    clips = [v for v in videos if v['role'] == 'clip']
    if only_dates:
        window = dt.timedelta(days=params['date_window_days'])
        days = {dt.date.fromisoformat(d) for d in only_dates}
        clips = [c for c in clips if c.get('broadcast_date') in only_dates]
        broadcasts = [b for b in broadcasts if b.get('broadcast_date') and any(
            abs(dt.date.fromisoformat(b['broadcast_date']) - d) <= window for d in days)]
    rows = {c['video_id']: {'clip_video_id': c['video_id'], 'clip_title': c.get('title'),
                            'clip_date': c.get('broadcast_date'), 'clip_url': c.get('url'),
                            'matches': []} for c in clips}
    anchor_frames = int(round(params['anchor_sec'] / params['hop_sec']))
    for n, b in enumerate(broadcasts, 1):
        todo = candidate_clips(b, clips, params['date_window_days'])
        if not todo:
            continue
        log(f"[{n}/{len(broadcasts)}] {b['video_id']} {b.get('program')} "
            f"{b.get('broadcast_date')}: {len(todo)} clips")
        try:
            b_audio, b_off = media.pin(b['local_media'])
            b_feat = media.features(b['local_media'])
        except (RuntimeError, ValueError, OSError) as error:
            log(f"  broadcast ERROR {error}")
            continue
        searcher = Searcher(b_feat, anchor_frames)
        for clip in todo:
            row = rows[clip['video_id']]
            try:
                c_audio, c_off = media.audio(clip['local_media'])
                result = match_pair(b_feat, media.features(clip['local_media']), params,
                                    searcher, b_audio, c_audio)
            except (RuntimeError, ValueError, OSError) as error:
                row['matches'].append({'broadcast_video_id': b['video_id'], 'status': 'error',
                                       'error': str(error), 'accepted': False, 'flags': []})
                continue
            place(result, b_off, c_off)
            result.update({'broadcast_video_id': b['video_id'], 'program': b.get('program'),
                           'broadcast_date': b.get('broadcast_date'),
                           'accepted': accepted(result, params)})
            row['matches'].append(result)
            if result['accepted']:
                intro = 'same' if result['intro_matched'] else 'other'
                log(f"  {clip['video_id']} {result['start_sec']}~{result['end_sec']} "
                    f"conf={result['confidence']} intro={intro}")
    results = []
    for clip in clips:
        row = rows[clip['video_id']]
        good = [m for m in row['matches'] if m.get('accepted')]
        if good:
            row['status'] = 'matched'
        elif not clip.get('local_media'):
            row['status'] = 'clip_not_downloaded'
        elif not clip.get('broadcast_date'):
            row['status'] = 'no_date'
        elif not row['matches']:
            row['status'] = 'no_broadcast_for_date'
        else:
            row['status'] = 'no_match'
        row['accepted_count'] = len(good)
        best = max(good, key=lambda m: m['confidence']) if good else None
        row['best'] = best['broadcast_video_id'] if best else None
        results.append(row)
    return results


def merge_previous(root, results):
    """With --dates, keep the earlier rows of clips that were not matched this time."""
    path = root / 'matches' / 'matches.json'
    if not path.exists():
        return results
    new = {r['clip_video_id'] for r in results}
    old = [r for r in pg.read_json(path).get('results', [])
           if r['clip_video_id'] not in new and 'matches' in r]
    return old + results


def write_outputs(config, catalog, results, log=print):
    import verify_cuts
    root = pg.data_root(config)
    pg.write_json(root / 'matches' / 'matches.json', {
        'schema_version': 'kbc.clip-matches/2', 'generated_at': pg.now(),
        'params': config['match'], 'results': results})
    return verify_cuts.verify_all(config, catalog, results, log=log)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('--config', default=str(pg.HERE / 'config.json'))
    run.add_argument('--dates', help='comma-separated YYYY-MM-DD to limit clips')
    pair = sub.add_parser('pair')
    pair.add_argument('--config')
    pair.add_argument('--broadcast', required=True)
    pair.add_argument('--clip', required=True)
    args = parser.parse_args(argv)
    if args.command == 'pair':
        config = pg.load_config(args.config)
        media = Media(config)
        b_audio, b_off = media.audio(args.broadcast)
        c_audio, c_off = media.audio(args.clip)
        params = config['match']
        result = match_pair(media.features(args.broadcast), media.features(args.clip), params,
                            None, b_audio, c_audio)
        place(result, b_off, c_off)
        result['accepted'] = accepted(result, params)
        result['needs_review'] = needs_review(result, params)
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return
    config = pg.load_config(args.config if Path(args.config).exists() else None)
    catalog = pg.read_json(pg.data_root(config) / 'catalog.json')
    dates = set(args.dates.split(',')) if args.dates else None
    results = match_catalog(config, catalog, dates)
    if dates:
        results = merge_previous(pg.data_root(config), results)
    labels = write_outputs(config, catalog, results)
    matched = sum(r['status'] == 'matched' for r in results)
    versions = sum(r['accepted_count'] for r in results)
    print(f'clips: {len(results)}  found in a broadcast: {matched}  '
          f'(positions: {versions})  not found: {len(results) - matched}  '
          f'broadcast label files: {len(labels)}')


if __name__ == '__main__':
    main()
