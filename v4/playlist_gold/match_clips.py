# -*- coding: utf-8 -*-
r"""Find each article clip inside the same-date full broadcast by audio matching.

    python match_clips.py run  --config config.json            # all catalog clips
    python match_clips.py pair --broadcast FULL.mp4 --clip CLIP.mp4   # one pair, prints JSON

Method: log band-energy features (20 ms hop) -> normalized cross-correlation (FFT) of a head,
middle and tail window of the clip against the broadcast -> sample-level refinement of the
head -> per-second coverage check at the found offset. Results:

    <data_root>/matches/matches.json      every clip, chosen broadcast, offsets, scores, flags
    <data_root>/matches/review_queue.csv  clips that need a human look
    <data_root>/labels/<broadcast_id>.json   kbc.boundary-labels/1 (one file per broadcast)

Times are seconds on the broadcast's video axis (first decoded video frame = 0).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pg_common as pg

REVIEW_FLAGS = {'anchors_disagree', 'head_unmatched', 'tail_unmatched', 'out_of_bounds',
                'overlap', 'duplicate', 'refine_failed'}
SOFT_FLAGS = {'refine_failed'}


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
        return {'status': 'clip_longer_than_broadcast', 'flags': ['out_of_bounds']}
    best = max(anchors, key=lambda a: a['peak'])
    lag = best['lag_sec']
    flags = []
    tol = params['anchor_agreement_sec']
    strong = [a for a in anchors if a['peak'] >= params['chunk_threshold']]
    if any(abs(a['lag_sec'] - lag) > tol for a in strong) or len(strong) < len(anchors):
        flags.append('anchors_disagree')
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


def needs_review(result, params):
    if result.get('status') != 'matched':
        return True
    if result['confidence'] < params['review_confidence']:
        return True
    if result['distinctiveness'] < params['min_distinctiveness']:
        return True
    return bool(set(result['flags']) & (REVIEW_FLAGS - SOFT_FLAGS))


# ---------------------------------------------------------------- media cache
class Media:
    def __init__(self, config, cache_dir=None):
        self.config = config
        self.params = config['match']
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._audio = {}

    def _key(self, path):
        stat = Path(path).stat()
        raw = json.dumps([str(Path(path).resolve()), stat.st_size, int(stat.st_mtime),
                          self.params['sample_rate'], self.params['hop_sec'], 'v1'])
        return hashlib.sha1(raw.encode()).hexdigest()[:16]

    def audio(self, path):
        if path not in self._audio:
            if len(self._audio) > 2:
                self._audio.clear()
            tools = self.config['tools']
            self._audio[path] = (pg.load_audio(path, self.params['sample_rate'], tools['ffmpeg']),
                                 pg.probe_start_offset(path, tools['ffprobe']))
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
    """Convert clip-audio span + lag into broadcast video-axis seconds."""
    start_a, end_a = result['span_clip_sec']
    if 'head_unmatched' not in result['flags']:
        start_a = -c_offset  # clip's first video frame
    start = start_a + result['lag_sec'] + b_offset
    end = end_a + result['lag_sec'] + b_offset
    return round(start, 3), round(end, 3)


# ---------------------------------------------------------------- whole catalog
def candidate_broadcasts(clip, broadcasts, window_days):
    if not clip.get('broadcast_date'):
        return []
    day = dt.date.fromisoformat(clip['broadcast_date'])
    found = []
    for b in broadcasts:
        if not b.get('broadcast_date') or not b.get('local_media'):
            continue
        diff = abs((dt.date.fromisoformat(b['broadcast_date']) - day).days)
        if diff <= window_days:
            found.append((diff, b))
    return [b for _, b in sorted(found, key=lambda x: x[0])]


def match_catalog(config, catalog, only_dates=None, log=print):
    params = config['match']
    root = pg.data_root(config)
    media = Media(config, root / 'cache' / 'features')
    videos = catalog['videos']
    broadcasts = [v for v in videos if v['role'] == 'broadcast']
    clips = [v for v in videos if v['role'] == 'clip']
    if only_dates:
        clips = [c for c in clips if c.get('broadcast_date') in only_dates]
    searchers = {}
    results = []
    for n, clip in enumerate(clips, 1):
        row = {'clip_video_id': clip['video_id'], 'clip_title': clip.get('title'),
               'clip_date': clip.get('broadcast_date'), 'clip_url': clip.get('url')}
        if not clip.get('local_media'):
            results.append({**row, 'status': 'clip_not_downloaded', 'needs_review': True,
                            'flags': []})
            continue
        candidates = candidate_broadcasts(clip, broadcasts, params['date_window_days'])
        if not candidates:
            status = 'no_date' if not clip.get('broadcast_date') else 'no_broadcast_for_date'
            results.append({**row, 'status': status, 'needs_review': True, 'flags': []})
            continue
        try:
            best = match_clip(media, searchers, clip, candidates, params)
        except (RuntimeError, ValueError, OSError) as error:
            results.append({**row, 'status': 'error', 'error': str(error), 'needs_review': True,
                            'flags': []})
            log(f"[{n}/{len(clips)}] {clip['video_id']} ERROR {error}")
            continue
        best['needs_review'] = needs_review(best, params)
        results.append({**row, **best})
        log(f"[{n}/{len(clips)}] {clip['video_id']} -> {best.get('broadcast_video_id')} "
            f"{best.get('start_sec')}~{best.get('end_sec')} conf={best.get('confidence')} "
            f"{'REVIEW ' + ','.join(best.get('flags', [])) if best['needs_review'] else ''}")
    mark_overlaps(results, params['overlap_tolerance_sec'])
    return results


def match_clip(media, searchers, clip, candidates, params):
    c_feat = media.features(clip['local_media'])
    c_audio, c_off = media.audio(clip['local_media'])
    best = None
    for b in candidates:
        if b['video_id'] not in searchers:
            searchers.clear()  # keep one broadcast in memory
            b_feat = media.features(b['local_media'])
            searchers[b['video_id']] = (b_feat, Searcher(
                b_feat, int(round(params['anchor_sec'] / params['hop_sec']))))
        b_feat, searcher = searchers[b['video_id']]
        b_audio, b_off = media.audio(b['local_media'])
        result = match_pair(b_feat, c_feat, params, searcher, b_audio, c_audio)
        result['broadcast_video_id'] = b['video_id']
        result['broadcast_date'] = b['broadcast_date']
        if result['status'] == 'matched':
            result['start_sec'], result['end_sec'] = to_video_axis(result, b_off, c_off)
        if best is None or result.get('confidence', 0) > best.get('confidence', 0):
            best = result
        if best.get('confidence', 0) >= 0.9:
            break
    return best


def mark_overlaps(results, tolerance):
    by_broadcast = {}
    for r in results:
        if r.get('status') == 'matched':
            by_broadcast.setdefault(r['broadcast_video_id'], []).append(r)
    for items in by_broadcast.values():
        items.sort(key=lambda r: r['start_sec'])
        for a, b in zip(items, items[1:]):
            overlap = a['end_sec'] - b['start_sec']
            if overlap > tolerance:
                same = (abs(a['start_sec'] - b['start_sec']) < 1
                        and abs(a['end_sec'] - b['end_sec']) < 1)
                flag = 'duplicate' if same else 'overlap'
                for r in (a, b):
                    if flag not in r['flags']:
                        r['flags'].append(flag)
                    r['needs_review'] = True


def frame_index(sec, fps):
    return int(round(sec * fps))


def build_labels(config, catalog, results):
    params = config['match']
    fps = params['video_fps']
    by_id = {v['video_id']: v for v in catalog['videos']}
    tools = config['tools']
    labels = {}
    for r in results:
        if r.get('status') != 'matched':
            continue
        labels.setdefault(r['broadcast_video_id'], []).append(r)
    out = {}
    for bid, items in labels.items():
        b = by_id[bid]
        items.sort(key=lambda r: r['start_sec'])
        duration = media_duration(b['local_media'], tools['ffprobe']) or b.get('duration_sec')
        articles = []
        for i, r in enumerate(items, 1):
            start, end = max(0.0, r['start_sec']), r['end_sec']
            if duration:
                end = min(end, float(duration))
            articles.append({
                'article_id': f'article_{i:02d}',
                'title': r.get('clip_title'),
                'clip_title': r.get('clip_title'),
                'start_frame_index': frame_index(start, fps),
                'end_frame_index_exclusive': frame_index(end, fps),
                'start_sec': round(start, 3),
                'end_sec': round(end, 3),
                'confidence': r['confidence'],
                'needs_review': bool(r['needs_review']),
                'match_flags': list(r['flags']),
                'clip_video_id': r['clip_video_id'],
                'anchor': None,
            })
        out[bid] = {
            'schema_version': 'kbc.boundary-labels/1',
            'asset_id': bid,
            'broadcast_date': b.get('broadcast_date'),
            'title': b.get('title'),
            'source_url': b.get('url'),
            'source_sha256': b.get('local_sha256') or (pg.sha256(b['local_media'])
                                                       if b.get('local_media') else None),
            'label_source': 'audio_match',
            'human_verified': False,
            'generated_at': pg.now(),
            'match_params': {k: params[k] for k in sorted(params)},
            'timeaxis': {
                'unit': 'native_frame', 'fps': fps,
                'frame_count': frame_index(float(duration), fps) if duration else None,
                'frame_count_estimated': True,
                'video_origin_sec': 0,
                'analysis_duration_sec': float(duration) if duration else None,
            },
            'needs_review_count': sum(a['needs_review'] for a in articles),
            'articles': articles,
        }
    return out


def media_duration(path, ffprobe='ffprobe'):
    import subprocess
    if not path:
        return None
    try:
        out = subprocess.run([pg.find_tool(ffprobe), '-v', 'error', '-show_entries',
                              'format=duration', '-of', 'json', str(path)],
                             check=True, capture_output=True).stdout
        return float(json.loads(out)['format']['duration'])
    except Exception:  # noqa: BLE001 - duration is optional metadata
        return None


def write_outputs(config, catalog, results):
    root = pg.data_root(config)
    pg.write_json(root / 'matches' / 'matches.json', {
        'schema_version': 'kbc.clip-matches/1', 'generated_at': pg.now(),
        'params': config['match'], 'results': results})
    fields = ['clip_video_id', 'clip_title', 'clip_date', 'broadcast_video_id', 'status',
              'start_sec', 'end_sec', 'confidence', 'coverage', 'distinctiveness', 'flags',
              'clip_url']
    with (root / 'matches' / 'review_queue.csv').open('w', encoding='utf-8-sig',
                                                       newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for r in results:
            if r.get('needs_review'):
                writer.writerow({**r, 'flags': ' '.join(r.get('flags', []))})
    labels = build_labels(config, catalog, results)
    for bid, obj in labels.items():
        pg.write_json(root / 'labels' / f'{bid}.json', obj)
    return labels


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
        if result['status'] == 'matched':
            result['start_sec'], result['end_sec'] = to_video_axis(result, b_off, c_off)
        result['needs_review'] = needs_review(result, params)
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return
    config = pg.load_config(args.config if Path(args.config).exists() else None)
    catalog = pg.read_json(pg.data_root(config) / 'catalog.json')
    dates = set(args.dates.split(',')) if args.dates else None
    results = match_catalog(config, catalog, dates)
    labels = write_outputs(config, catalog, results)
    matched = sum(r.get('status') == 'matched' for r in results)
    review = sum(bool(r.get('needs_review')) for r in results)
    print(f'clips: {len(results)}  matched: {matched}  needs_review: {review}  '
          f'broadcast label files: {len(labels)}')


if __name__ == '__main__':
    main()
