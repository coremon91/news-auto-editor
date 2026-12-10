# -*- coding: utf-8 -*-
r"""Step 2: check the step-1 cuts against the YouTube clips found in each broadcast.

    python verify_cuts.py --config config.json     # re-run with existing segments + matches

`match_clips.py run` calls this automatically after audio matching. Inputs:
    <data_root>/segments/<broadcast_id>.json   step 1 cuts (segment_broadcast.py)
    <data_root>/matches/matches.json           clip positions in every broadcast (match_clips.py)
Outputs:
    <data_root>/labels/<broadcast_id>.json     kbc.boundary-labels/1, one file per broadcast
    <data_root>/matches/review_queue.csv       articles and clips that need a human look

A clip is a reference, not the answer. The same article can exist as several clips (female-
and male-anchor versions). A clip whose anchor intro is the same as this broadcast's
(`intro_matched`) checks the start exactly; a clip with the other anchor's intro only shows
that the report body lies inside the article. The rules, in order:

1. merge: a cut that falls inside one clip's report body is removed (one article, not two)
2. split: one cut article holding two different clips is split at the second clip's start
   when that clip has the same intro; otherwise it is flagged
3. check: start / end against same-intro clips; the first article's greeting and the last
   article's end are taken from a clip when one is available
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pg_common as pg

CLIP_REVIEW_FLAGS = {'start_mismatch', 'end_mismatch', 'body_outside_article',
                     'multiple_articles_in_segment'}


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def accepted_matches(match_results, broadcast_id):
    """Flatten matches.json results into accepted clip positions for one broadcast."""
    out = []
    for r in match_results:
        for m in r.get('matches', []):
            if m.get('broadcast_video_id') != broadcast_id or not m.get('accepted'):
                continue
            out.append({'clip_video_id': r['clip_video_id'], 'clip_title': r.get('clip_title'),
                        **{k: m[k] for k in ('start_sec', 'end_sec', 'body_start_sec',
                                             'body_end_sec', 'intro_matched', 'outro_matched',
                                             'confidence')}})
    return sorted(out, key=lambda m: m['body_start_sec'])


def _merge_inside_bodies(segs, matches, margin):
    i = 1
    while i < len(segs):
        cut = segs[i]['start_sec']
        inside = [m for m in matches
                  if m['body_start_sec'] + margin < cut < m['body_end_sec'] - margin]
        if inside:
            prev = segs[i - 1]
            prev['end_sec'] = segs[i]['end_sec']
            # the clip spans the removed cut, so the pieces were not short articles
            flags = (set(prev['flags']) | set(segs[i]['flags'])) - {'short_segment',
                                                                      'after_short_segment'}
            prev['flags'] = sorted(flags | {'merged_by_clip'})
            prev['merged_cuts'] = prev.get('merged_cuts', []) + [
                {'cut_sec': cut, 'clip_video_ids': sorted({m['clip_video_id'] for m in inside})}]
            segs.pop(i)
        else:
            i += 1
    return segs


def _assign(segs, matches):
    for s in segs:
        s['clips'] = []
    for m in matches:
        best = max(segs, key=lambda s: _overlap(s['start_sec'], s['end_sec'],
                                                m['body_start_sec'], m['body_end_sec']))
        if _overlap(best['start_sec'], best['end_sec'], m['body_start_sec'],
                    m['body_end_sec']) > 0:
            best['clips'].append(m)


def _groups(clips):
    """Group clips of one segment into articles: versions of one article overlap in body."""
    groups = []
    for m in sorted(clips, key=lambda m: m['body_start_sec']):
        for g in groups:
            if any(_overlap(m['body_start_sec'], m['body_end_sec'], o['body_start_sec'],
                            o['body_end_sec'])
                   > 0.5 * min(m['body_end_sec'] - m['body_start_sec'],
                               o['body_end_sec'] - o['body_start_sec']) for o in g):
                g.append(m)
                break
        else:
            groups.append([m])
    return groups


def _split_multi(segs, params):
    out = []
    for s in segs:
        groups = _groups(s['clips'])
        if len(groups) < 2:
            out.append(s)
            continue
        pieces = [s]
        for g in groups[1:]:
            same = [m for m in g if m['intro_matched']]
            cur = pieces[-1]
            cut = min(m['start_sec'] for m in same) if same else None
            if cut is not None and cur['start_sec'] + 1.0 < cut < cur['end_sec'] - 1.0:
                new = {**cur, 'start_sec': round(cut, 3), 'flags': ['split_by_clip'],
                       'anchor': cur.get('anchor'), 'clips': list(g)}
                cur['end_sec'] = round(cut, 3)
                cur['clips'] = [m for m in cur['clips'] if m not in g]
                cur['flags'] = sorted(set(cur['flags']) | {'split_by_clip'})
                pieces.append(new)
            else:
                cur['flags'] = sorted(set(cur['flags']) | {'multiple_articles_in_segment'})
        out.extend(pieces)
    return out


def _check(seg, is_first, is_last, params):
    flags = set(seg['flags'])
    resolved = set()
    versions = []
    start_ok = end_ok = body_ok = False
    for m in seg['clips']:
        v = {'clip_video_id': m['clip_video_id'], 'intro_matched': m['intro_matched'],
             'outro_matched': m['outro_matched'], 'confidence': m['confidence']}
        if m['intro_matched']:
            ds = m['start_sec'] - seg['start_sec']
            v['start_diff_sec'] = round(ds, 3)
            if abs(ds) <= params['start_tolerance_sec']:
                start_ok = True
                resolved.add('opening_greeting_possible')  # clip starts at the same point
            elif is_first and 0 < ds <= params['max_greeting_sec']:
                seg['start_sec'] = round(m['start_sec'], 3)
                flags.add('start_from_clip')
                resolved.add('opening_greeting_possible')
                start_ok = True
            else:
                flags.add('start_mismatch')
        else:
            d = m['body_start_sec'] - seg['start_sec']
            v['body_start_after_cut_sec'] = round(d, 3)
            if -params['start_tolerance_sec'] <= d <= params['max_intro_sec']:
                body_ok = True
                flags.add('intro_other_version')
            else:
                flags.add('body_outside_article')
        if m['outro_matched']:
            de = m['end_sec'] - seg['end_sec']
            v['end_diff_sec'] = round(de, 3)
            if abs(de) <= params['end_tolerance_sec']:
                end_ok = True
            elif is_last and 'last_end_unverified' in flags and de < 0:
                seg['end_sec'] = round(m['end_sec'], 3)
                flags.add('end_from_clip')
                resolved.add('last_end_unverified')
                end_ok = True
            elif abs(de) <= params['end_review_sec']:
                flags.add('end_differs')
            else:
                flags.add('end_mismatch')
        if m['body_end_sec'] > seg['end_sec'] + params['end_tolerance_sec']:
            flags.add('body_outside_article')
        versions.append(v)
    if start_ok and end_ok:
        resolved |= {'short_segment', 'after_short_segment', 'no_cut_found', 'anchor_switch'}
    flags -= resolved
    if any(f in flags for f in CLIP_REVIEW_FLAGS):
        status = 'conflict'
    elif start_ok and end_ok:
        status = 'confirmed'
    elif start_ok or body_ok or end_ok:
        status = 'partly_confirmed'
    else:
        status = 'no_clip'
    return status, sorted(flags), versions


def verify_broadcast(segments_doc, matches, params):
    """Return the checked article list for one broadcast."""
    import segment_broadcast as sb
    segs = [{**s, 'flags': list(s['flags'])} for s in segments_doc['segments']]
    if not segs:
        return []
    segs = _merge_inside_bodies(segs, matches, params['inner_margin_sec'])
    _assign(segs, matches)
    segs = _split_multi(segs, params)
    articles = []
    for i, seg in enumerate(segs):
        status, flags, versions = _check(seg, i == 0, i == len(segs) - 1, params)
        if i:  # keep articles contiguous after a start moved
            articles[-1]['end_sec'] = min(articles[-1]['end_sec'], seg['start_sec'])
        clips = sorted(seg['clips'], key=lambda m: (not m['intro_matched'], -m['confidence']))
        seg_review = bool(set(flags) & sb.REVIEW_FLAGS)
        if status == 'conflict':
            needs_review = True
        elif status == 'confirmed':
            needs_review = False
        else:
            needs_review = seg_review or (status == 'no_clip' and params['review_unverified'])
        best = max((m['confidence'] for m in clips), default=None)
        if status == 'confirmed':
            confidence = min(1.0, best)
        elif status == 'partly_confirmed':
            confidence = 0.8 * best
        elif status == 'conflict':
            confidence = 0.2
        else:
            confidence = seg.get('confidence', 0.5)
        articles.append({
            'start_sec': seg['start_sec'], 'end_sec': seg['end_sec'],
            'title': (clips[0].get('clip_title') if clips else None) or '',
            'clip_title': clips[0].get('clip_title') if clips else None,
            'clip_video_id': clips[0]['clip_video_id'] if clips else None,
            'clip_video_ids': [m['clip_video_id'] for m in clips],
            'clip_versions': versions,
            'clip_check': status,
            'confidence': round(float(confidence), 4),
            'needs_review': bool(needs_review),
            'match_flags': flags,
            'anchor': seg.get('anchor'),
            'segment_id': seg.get('segment_id'),
            'merged_cuts': seg.get('merged_cuts', []),
        })
    return [a for a in articles if a['end_sec'] > a['start_sec']]


def build_label(segments_doc, articles, video, fps, match_params, verify_params):
    def frame(sec):
        return int(round(sec * fps))

    duration = segments_doc.get('duration_sec')
    out = []
    for i, a in enumerate(articles, 1):
        out.append({'article_id': f'article_{i:02d}', 'title': a['title'],
                    'clip_title': a['clip_title'],
                    'start_frame_index': frame(a['start_sec']),
                    'end_frame_index_exclusive': frame(a['end_sec']),
                    **{k: v for k, v in a.items() if k not in ('title', 'clip_title')}})
    sha = video.get('local_sha256') or (pg.sha256(video['local_media'])
                                        if video.get('local_media') else None)
    return {
        'schema_version': 'kbc.boundary-labels/1',
        'asset_id': segments_doc['asset_id'],
        'program': segments_doc.get('program'),
        'broadcast_date': segments_doc.get('broadcast_date'),
        'title': segments_doc.get('title'),
        'source_url': segments_doc.get('source_url'),
        'source_sha256': sha,
        # kept as audio_match so the PR 2 dataset loader accepts it; label_method says how
        'label_source': 'audio_match',
        'label_method': 'anchor_cut_then_clip_check',
        'human_verified': False,
        'generated_at': pg.now(),
        'segment_params': segments_doc.get('params'),
        'match_params': {k: match_params[k] for k in sorted(match_params)},
        'verify_params': verify_params,
        'timeaxis': {
            'unit': 'native_frame', 'fps': fps,
            'frame_count': frame(float(duration)) if duration else None,
            'frame_count_estimated': True,
            'video_origin_sec': 0,
            'analysis_duration_sec': float(duration) if duration else None,
        },
        'opening': {'start_sec': 0.0, 'end_sec': out[0]['start_sec']} if out else None,
        'closing': segments_doc.get('closing'),
        'needs_review_count': sum(a['needs_review'] for a in out),
        'clip_check_counts': {k: sum(a['clip_check'] == k for a in out)
                              for k in ('confirmed', 'partly_confirmed', 'no_clip', 'conflict')},
        'articles': out,
    }


def write_review_queue(path, labels, match_results):
    fields = ['kind', 'broadcast_video_id', 'program', 'broadcast_date', 'article_id',
              'start_sec', 'end_sec', 'clip_check', 'flags', 'clip_video_id', 'clip_title',
              'status', 'clip_url']
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for bid, lab in sorted(labels.items()):
            for a in lab['articles']:
                if a['needs_review']:
                    writer.writerow({'kind': 'article', 'broadcast_video_id': bid,
                                     'program': lab.get('program'),
                                     'broadcast_date': lab.get('broadcast_date'),
                                     **a, 'flags': ' '.join(a['match_flags'])})
        for r in match_results:
            if not any(m.get('accepted') for m in r.get('matches', [])):
                writer.writerow({'kind': 'clip', 'clip_video_id': r['clip_video_id'],
                                 'clip_title': r.get('clip_title'),
                                 'broadcast_date': r.get('clip_date'), 'status': r.get('status'),
                                 'clip_url': r.get('clip_url')})


def verify_all(config, catalog, match_results, log=print):
    root = pg.data_root(config)
    fps = config['match']['video_fps']
    by_id = {v['video_id']: v for v in catalog['videos']}
    labels = {}
    seg_dir = root / 'segments'
    for path in sorted(seg_dir.glob('*.json')):
        doc = pg.read_json(path)
        bid = doc['asset_id']
        matches = accepted_matches(match_results, bid)
        articles = verify_broadcast(doc, matches, config['verify'])
        labels[bid] = build_label(doc, articles, by_id.get(bid, {}), fps, config['match'],
                                  config['verify'])
        pg.write_json(root / 'labels' / f'{bid}.json', labels[bid])
        counts = labels[bid]['clip_check_counts']
        log(f"{bid} {doc.get('program')} {doc.get('broadcast_date')}: "
            f"articles={len(articles)} confirmed={counts['confirmed']} "
            f"partly={counts['partly_confirmed']} no_clip={counts['no_clip']} "
            f"conflict={counts['conflict']} needs_review={labels[bid]['needs_review_count']}")
    if not labels:
        log(f'no step-1 cuts in {seg_dir}; run segment_broadcast.py run first')
    write_review_queue(root / 'matches' / 'review_queue.csv', labels, match_results)
    return labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(pg.HERE / 'config.json'))
    args = parser.parse_args(argv)
    config = pg.load_config(args.config if Path(args.config).exists() else None)
    root = pg.data_root(config)
    catalog = pg.read_json(root / 'catalog.json')
    results = pg.read_json(root / 'matches' / 'matches.json')['results']
    labels = verify_all(config, catalog, results)
    print(f'label files: {len(labels)} -> {root / "labels"}')


if __name__ == '__main__':
    main()
