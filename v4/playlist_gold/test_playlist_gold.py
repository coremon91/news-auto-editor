# -*- coding: utf-8 -*-
"""Offline tests: no YouTube, no face models. Run: python -m pytest v4/playlist_gold -q"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import anchor_faces as af  # noqa: E402
import collect_playlists as cp  # noqa: E402
import match_clips as mc  # noqa: E402
import pg_common as pg  # noqa: E402
import segment_broadcast as sb  # noqa: E402
import validate_against_human as vh  # noqa: E402
import verify_cuts as vc  # noqa: E402

SR = 16000
HAS_FFMPEG = shutil.which('ffmpeg') is not None and shutil.which('ffprobe') is not None


def synth_speechlike(sec, seed):
    rng = np.random.default_rng(seed)
    n = int(sec * SR)
    out = np.zeros(n, np.float32)
    t = 0
    while t < n:
        length = int(rng.uniform(0.05, 0.3) * SR)
        tt = np.arange(length) / SR
        burst = np.sin(2 * np.pi * rng.uniform(150, 3000) * tt + rng.uniform(0, 6))
        burst = (burst + rng.normal(0, 0.05, length)) * np.hanning(length) * rng.uniform(0.1, 1)
        out[t:t + length] += burst[:n - t].astype(np.float32)
        t += int(length * rng.uniform(0.5, 1.5))
    return 0.3 * out


def write_audio(path, audio, extra=()):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1',
                    '-i', '-', *extra, str(path)], input=audio.astype('<f4').tobytes(), check=True)


def make_config(tmp_path, roles=('broadcast', 'clip'), three=False):
    playlists = [{'id': 'PLA', 'role': roles[0], 'program': '8news', 'label': 'A'},
                 {'id': 'PLB', 'role': roles[1], 'program': 'clip', 'label': 'B'}]
    if three:
        playlists.insert(0, {'id': 'PLM', 'role': 'broadcast', 'program': 'morningwide',
                             'label': 'M'})
    cfg = {'data_root': str(tmp_path / 'data'), 'playlists': playlists}
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    return pg.load_config(path)


# ---------------------------------------------------------------- config / catalog
def test_date_from_title_variants():
    assert pg.date_from_title('[KBC 8뉴스] 2026.10.28(수)') == '2026-10-28'
    assert pg.date_from_title('KBC 뉴스 2026년 10월 28일') == '2026-10-28'
    assert pg.date_from_title('뉴스 20261028 다시보기') == '2026-10-28'
    assert pg.date_from_title('26.10.28 저녁 뉴스') == '2026-10-28'
    assert pg.date_from_title('10월 28일 뉴스', fallback_year='2026') == '2026-10-28'
    assert pg.date_from_title('5.18 왜곡 혐의 지만원 구속') is None
    assert pg.date_from_title('2026.13.45') is None


def test_config_requires_both_roles(tmp_path):
    path = tmp_path / 'c.json'
    path.write_text(json.dumps({'playlists': [{'id': 'X', 'role': 'clip'}]}), encoding='utf-8')
    with pytest.raises(ValueError):
        pg.load_config(path)


def test_default_config_has_two_broadcast_programs():
    cfg = pg.load_config()
    assert pg.broadcast_programs(cfg) == ['morningwide', '8news']
    ids = {p['program']: p['id'] for p in cfg['playlists']}
    assert ids['8news'] == 'PLksVplp0JSVqQmizef1xDz6lp6gLtmdDb'
    assert ids['morningwide'] == 'PLksVplp0JSVp7F-n9fBIw6vesQUHETP86'
    assert ids['clip'] == 'PLksVplp0JSVrcbk1MesDsZoa8RiAIdo3i'
    example = json.loads((Path(__file__).resolve().parent / 'config.example.json')
                         .read_text(encoding='utf-8'))
    assert [(p['id'], p['role'], p['program']) for p in example['playlists']] == \
        [(p['id'], p['role'], p['program']) for p in cfg['playlists']]


def _write_raw(cfg, playlist_id, infos):
    raw = pg.data_root(cfg) / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f'{playlist_id}.jsonl').write_text(
        '\n'.join(json.dumps(i, ensure_ascii=False) for i in infos) + '\n', encoding='utf-8')


def test_catalog_roles_dates_overrides_and_swap(tmp_path):
    cfg = make_config(tmp_path)
    _write_raw(cfg, 'PLA', [
        {'id': 'full1', 'title': 'KBC 뉴스 2026.10.28', 'upload_date': '20261029',
         'duration': 1116, 'subtitles': {'ko': []}, 'automatic_captions': {'ko': [], 'en': []}},
        {'id': 'full2', 'title': '저녁 뉴스', 'upload_date': '20261027'}])
    _write_raw(cfg, 'PLB', [
        {'id': 'clip1', 'title': '광주 도시철도 2호선', 'upload_date': '20261028'},
        {'id': 'clip2', 'title': '날짜 없음', 'upload_date': None}])
    media = pg.data_root(cfg) / 'media' / 'clip'
    media.mkdir(parents=True)
    (media / 'clip1.mp4').write_bytes(b'x')
    (media / 'clip1.ko.vtt').write_text('WEBVTT', encoding='utf-8')
    overrides = tmp_path / 'overrides.csv'
    overrides.write_text('video_id,broadcast_date\nclip2,2026-10-27\n', encoding='utf-8')
    cfg['date']['overrides_csv'] = str(overrides)

    catalog = cp.build_catalog(cfg)
    by = {v['video_id']: v for v in catalog['videos']}
    assert by['full1']['role'] == 'broadcast' and by['full1']['date_source'] == 'title'
    assert by['full1']['program'] == '8news' and by['clip1']['program'] == 'clip'
    assert by['full1']['broadcast_date'] == '2026-10-28'
    assert by['full1']['subtitle_langs'] == ['ko']
    assert by['full1']['auto_caption_langs_ko'] == ['ko']
    assert by['full2']['broadcast_date'] == '2026-10-27'
    assert by['full2']['date_source'] == 'upload_date'
    assert by['clip1']['local_media'].endswith('clip1.mp4')
    assert len(by['clip1']['local_subtitles']) == 1
    assert by['clip2']['broadcast_date'] == '2026-10-27'
    assert by['clip2']['date_source'] == 'override'
    assert (pg.data_root(cfg) / 'catalog.csv').exists()

    swapped = make_config(tmp_path, roles=('clip', 'broadcast'))
    catalog = cp.build_catalog(swapped)
    assert {v['video_id']: v['role'] for v in catalog['videos']}['full1'] == 'clip'


def test_catalog_two_broadcast_programs_and_duplicates(tmp_path, capsys):
    cfg = make_config(tmp_path, three=True)
    _write_raw(cfg, 'PLM', [{'id': 'm1', 'title': '모닝와이드 2026.10.29'}])
    _write_raw(cfg, 'PLA', [{'id': 'e1', 'title': '8뉴스 2026.10.28'}])
    _write_raw(cfg, 'PLB', [{'id': 'c1', 'title': '기사', 'upload_date': '20261028'},
                            {'id': 'e1', 'title': '8뉴스 2026.10.28'}])
    catalog = cp.build_catalog(cfg)
    by = {v['video_id']: v for v in catalog['videos']}
    assert len(catalog['videos']) == 3
    assert by['m1']['program'] == 'morningwide' and by['e1']['role'] == 'broadcast'
    assert by['e1']['also_in_playlists'] == ['PLB']
    cp.summarize(catalog)
    out = capsys.readouterr().out
    assert 'dates with both 8news and clips: 1' in out
    assert 'dates with both morningwide and clips: 0' in out


def test_yt_dlp_command_options(tmp_path):
    cfg = make_config(tmp_path)
    cfg['download']['cookies_from_browser'] = 'chrome'
    cmd = cp.yt_dlp_base(cfg)
    assert cmd[:5] == [sys.executable, '-m', 'yt_dlp', '--js-runtimes', 'node']
    assert cmd[-2:] == ['--cookies-from-browser', 'chrome']


# ---------------------------------------------------------------- audio matching
def test_match_pair_finds_offset_and_rejects_unrelated():
    params = pg.load_config()['match']
    b = synth_speechlike(600, 1)
    clip = 0.5 * b[int(200 * SR):int(245.5 * SR)]
    bf = mc.features(b, SR)
    r = mc.match_pair(bf, mc.features(clip, SR), params, None, b, clip)
    assert abs(r['lag_sec'] - 200.0) < 0.005
    assert r['span_clip_sec'] == [0.0, pytest.approx(45.48, abs=0.03)]
    assert r['confidence'] > 0.9 and mc.accepted(r, params) and not mc.needs_review(r, params)

    other = synth_speechlike(40, 99)
    r2 = mc.match_pair(bf, mc.features(other, SR), params, None, b, other)
    assert not mc.accepted(r2, params) and r2['confidence'] < 0.3


def test_match_pair_other_anchor_intro_still_matches_body():
    """Same report, but the clip opens with the other anchor's intro (not in this broadcast)."""
    params = pg.load_config()['match']
    b = synth_speechlike(600, 2)
    intro = synth_speechlike(6, 50)
    clip = np.concatenate([intro, b[int(100 * SR):int(140 * SR)]])
    r = mc.match_pair(mc.features(b, SR), mc.features(clip, SR), params, None, b, clip)
    mc.place(r, 0.0, 0.0)
    assert 'head_unmatched' in r['flags'] and r['intro_matched'] is False
    assert r['outro_matched'] is True
    assert abs(r['body_start_sec'] - 100.0) <= 1.0 and abs(r['end_sec'] - 140.0) < 0.1
    assert mc.accepted(r, params)  # usable as a reference for the report body


def _segments_doc(bid, starts, duration, flags=None):
    flags = flags or {}
    segs = []
    for i, s in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else duration
        f = list(flags.get(i, []))
        segs.append({'segment_id': f'seg_{i + 1:02d}', 'start_sec': s, 'end_sec': end,
                     'anchor': 'male', 'anchor_seen_sec': [s, s + 3], 'cut_score': 9.0,
                     'confidence': 0.6, 'needs_review': bool(f), 'flags': f})
    segs[0]['flags'].append('opening_greeting_possible')
    segs[-1]['flags'].append('last_end_unverified')
    return {'schema_version': sb.SCHEMA, 'asset_id': bid, 'program': '8news',
            'broadcast_date': '2026-10-28', 'duration_sec': duration, 'segments': segs,
            'opening': {'start_sec': 0.0, 'end_sec': starts[0]}, 'closing': None}


@pytest.mark.skipif(not HAS_FFMPEG, reason='ffmpeg/ffprobe required')
def test_cut_first_then_check_with_clips_end_to_end(tmp_path):
    cfg = make_config(tmp_path, three=True)
    media = pg.data_root(cfg) / 'media'
    (media / 'broadcast').mkdir(parents=True)
    (media / 'clip').mkdir(parents=True)
    b = synth_speechlike(300, 7)                        # 8news 10-28
    write_audio(media / 'broadcast' / 'full1.m4a', b, ['-c:a', 'aac', '-b:a', '96k'])
    morning = synth_speechlike(200, 8)                  # morningwide 10-29 reruns report c2
    morning[int(50 * SR):int(90.5 * SR)] = b[int(80 * SR):int(120.5 * SR)]
    write_audio(media / 'broadcast' / 'full2.m4a', morning, ['-c:a', 'aac', '-b:a', '96k'])
    truth = {'c1': (30.0, 75.0), 'c2': (75.0, 120.5), 'c3': (200.25, 241.0)}
    for cid, (s, e) in truth.items():
        write_audio(media / 'clip' / f'{cid}.mp4', 0.7 * b[int(s * SR):int(e * SR)],
                    ['-c:a', 'aac', '-b:a', '64k'])
    # the same c2 report as a female-anchor clip: other intro + same body
    other = np.concatenate([synth_speechlike(5, 77), b[int(80 * SR):int(120.5 * SR)]])
    write_audio(media / 'clip' / 'c2f.mp4', other, ['-c:a', 'aac', '-b:a', '64k'])
    write_audio(media / 'clip' / 'bad.mp4', synth_speechlike(30, 123), ['-c:a', 'aac'])
    write_audio(media / 'clip' / 'other_day.mp4', b[:SR * 30], ['-c:a', 'aac'])
    _write_raw(cfg, 'PLM', [{'id': 'full2', 'title': '모닝와이드 2026.10.29', 'duration': 200}])
    _write_raw(cfg, 'PLA', [{'id': 'full1', 'title': '8뉴스 2026.10.28', 'duration': 300}])
    _write_raw(cfg, 'PLB', [{'id': c, 'title': f'기사 {c}', 'upload_date': '20261028'}
                            for c in [*truth, 'c2f', 'bad']] +
               [{'id': 'other_day', 'title': '다른 날', 'upload_date': '20261105'}])
    catalog = cp.build_catalog(cfg)
    # step 1 (cut first): pretend the anchor shots gave these cuts; 220 is a wrong extra cut
    pg.write_json(pg.data_root(cfg) / 'segments' / 'full1.json',
                  _segments_doc('full1', [30.0, 75.0, 120.5, 200.25, 220.0], 300.0,
                                {3: ['short_segment']}))
    results = mc.match_catalog(cfg, catalog, log=lambda *_: None)
    labels = mc.write_outputs(cfg, catalog, results, log=lambda *_: None)

    by = {r['clip_video_id']: r for r in results}
    for cid, (s, e) in truth.items():
        m = next(m for m in by[cid]['matches'] if m['broadcast_video_id'] == 'full1')
        assert m['accepted'] and m['intro_matched'], m
        assert abs(m['start_sec'] - s) < 0.05 and abs(m['end_sec'] - e) < 0.08, m
    # c2 also aired in the morning program, without its intro
    m2 = next(m for m in by['c2']['matches'] if m['broadcast_video_id'] == 'full2')
    # body start is only second-accurate; a random intro chunk can line up by chance
    assert m2['accepted'] and not m2['intro_matched'] and 45 <= m2['body_start_sec'] <= 51
    assert by['c2']['accepted_count'] == 2
    f1 = next(m for m in by['c2f']['matches'] if m['broadcast_video_id'] == 'full1')
    assert f1['accepted'] and not f1['intro_matched'] and 75 <= f1['body_start_sec'] <= 81
    assert by['bad']['status'] == 'no_match'
    assert by['other_day']['status'] == 'no_broadcast_for_date'

    lab = labels['full1']
    assert lab['schema_version'] == 'kbc.boundary-labels/1' and lab['human_verified'] is False
    arts = lab['articles']
    assert [a['start_sec'] for a in arts] == [30.0, 75.0, 120.5, 200.25]
    assert [a['clip_check'] for a in arts] == ['confirmed', 'confirmed', 'no_clip', 'confirmed']
    assert set(arts[1]['clip_video_ids']) == {'c2', 'c2f'}       # both anchor versions
    assert 'intro_other_version' in arts[1]['match_flags']
    assert 'merged_by_clip' in arts[3]['match_flags']            # wrong cut at 220 removed
    assert abs(arts[3]['end_sec'] - 241.0) < 0.08 and 'end_from_clip' in arts[3]['match_flags']
    assert not any(a['needs_review'] for a in arts)
    assert arts[0]['start_frame_index'] == round(30.0 * 30000 / 1001)
    assert 'full2' not in labels                                  # no step-1 cuts for it yet
    queue = (pg.data_root(cfg) / 'matches' / 'review_queue.csv').read_text(encoding='utf-8-sig')
    assert 'bad' in queue and 'other_day' in queue and 'c1' not in queue
    assert list((pg.data_root(cfg) / 'cache' / 'features').glob('full1_*.npy'))


# ---------------------------------------------------------------- step 2 rules
def _m(cid, start, end, intro=True, outro=True, body=None, conf=0.95):
    body = body or (start, end)
    return {'clip_video_id': cid, 'clip_title': cid, 'start_sec': start, 'end_sec': end,
            'body_start_sec': body[0], 'body_end_sec': body[1], 'intro_matched': intro,
            'outro_matched': outro, 'confidence': conf}


def test_verify_split_conflict_and_greeting():
    params = pg.load_config()['verify']
    doc = _segments_doc('b', [50.0, 200.0, 300.0], 400.0)
    matches = [
        _m('first', 55.0, 200.0),                                 # greeting 50~55 left out
        _m('a', 200.0, 250.0), _m('b', 250.0, 300.0),             # two articles in one cut
        _m('late', 310.0, 360.0, intro=True),                     # start 10 s after the cut
    ]
    arts = vc.verify_broadcast(doc, matches, params)
    assert [a['start_sec'] for a in arts] == [55.0, 200.0, 250.0, 300.0]
    assert 'start_from_clip' in arts[0]['match_flags'] and arts[0]['clip_check'] == 'confirmed'
    assert 'split_by_clip' in arts[1]['match_flags'] and arts[2]['clip_video_id'] == 'b'
    assert arts[3]['clip_check'] == 'conflict' and arts[3]['needs_review']
    assert 'start_mismatch' in arts[3]['match_flags']


def test_verify_without_clips_keeps_cut_flags():
    params = pg.load_config()['verify']
    doc = _segments_doc('b', [50.0, 200.0, 215.0], 400.0, {1: ['short_segment']})
    arts = vc.verify_broadcast(doc, [], params)
    assert [a['clip_check'] for a in arts] == ['no_clip'] * 3
    assert [a['needs_review'] for a in arts] == [True, True, True]  # greeting, short, last end
    doc2 = _segments_doc('b', [50.0, 200.0, 300.0], 400.0)
    doc2['segments'][1]['flags'] = []
    assert not vc.verify_broadcast(doc2, [], params)[1]['needs_review']


# ---------------------------------------------------------------- step 1 rules
def test_segments_from_anchor_intervals():
    params = pg.load_config()['segment']
    iv = [{'anchor': 'male', 'start_sec': 55.0, 'end_sec': 80.0},
          {'anchor': 'male', 'start_sec': 82.0, 'end_sec': 84.0},     # 2 s cutaway: same intro
          {'anchor': 'male', 'start_sec': 210.0, 'end_sec': 215.0},
          {'anchor': 'female', 'start_sec': 215.5, 'end_sec': 222.0},  # anchor switch
          {'anchor': 'male', 'start_sec': 300.0, 'end_sec': 310.0},
          {'anchor': 'male', 'start_sec': 400.0, 'end_sec': 412.0}]   # sign-off
    segs, opening, closing = sb.build_segments(iv, 415.0, params)
    assert [s['start_sec'] for s in segs] == [55.0, 210.0, 215.5, 300.0]
    assert [s['end_sec'] for s in segs] == [210.0, 215.5, 300.0, 400.0]
    assert opening == {'start_sec': 0.0, 'end_sec': 55.0}
    assert closing == {'start_sec': 400.0, 'end_sec': 415.0}
    assert 'opening_greeting_possible' in segs[0]['flags']
    assert 'short_segment' in segs[1]['flags'] and 'anchor_switch' in segs[2]['flags']
    assert 'after_short_segment' in segs[2]['flags'] and segs[2]['needs_review']
    assert segs[2]['anchor'] == 'female' and not segs[3]['needs_review']
    cut = {55.0: {'time_sec': 54.988, 'score': 9.0}, 210.0: None,
           215.5: {'time_sec': 215.3, 'score': 7.0}, 300.0: {'time_sec': 299.9, 'score': 8.0},
           400.0: {'time_sec': 399.8, 'score': 8.0}}
    segs, _, _ = sb.build_segments(iv, 415.0, params, cut)
    assert segs[0]['start_sec'] == 54.988 and 'no_cut_found' in segs[1]['flags']


def test_find_cut_in_frames():
    frames = np.full((40, 36, 64), 20, np.uint8)
    frames[23:] = 200
    frames += np.random.default_rng(0).integers(0, 3, frames.shape, dtype=np.uint8)
    assert sb.find_cut(frames, 1000, 30000 / 1001, 4.0)[1] == 1023
    assert sb.find_cut(frames[:20], 1000, 30000 / 1001, 4.0) is None


@pytest.mark.skipif(not HAS_FFMPEG, reason='ffmpeg/ffprobe required')
def test_refine_start_to_shot_change_with_ffmpeg(tmp_path):
    video = tmp_path / 'v.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                    'color=c=0x202020:s=64x36:r=30000/1001:d=2', '-f', 'lavfi', '-i',
                    'color=c=0xd0d0d0:s=64x36:r=30000/1001:d=2', '-filter_complex',
                    '[0:v][1:v]concat=n=2:v=1[v]', '-map', '[v]', '-c:v', 'mpeg4',
                    '-q:v', '2', str(video)], check=True)
    params = pg.load_config()['segment']
    fps = 30000 / 1001
    out = sb.refine_starts(video, [2.536], 1.0, params, fps)
    assert out[2.536]['frame_index'] == 60 and abs(out[2.536]['time_sec'] - 60 / fps) < 1e-3


# ---------------------------------------------------------------- real 10-28 broadcast
RECORDS = Path(__file__).resolve().parent.parent / 'records' / '2026-10-28'


def _1028_anchor_intervals_and_cuts():
    """Anchor on-screen intervals from the saved 10-28 face boxes (no identities were stored,
    so the anchor desk position stands in for the SFace cluster) and the saved shot changes."""
    signals = json.loads((RECORDS / 'signals.json').read_text(encoding='utf-8-sig'))

    def anchor(face):
        x, y, w = face['bbox_normalized'][:3]
        return 0.15 <= x <= 0.27 and 0.14 <= y <= 0.25 and 0.075 <= w <= 0.11

    times = [s['time_sec'] for s in signals['samples']]
    names = ['male' if any(anchor(f) for f in s['faces']) else None for s in signals['samples']]
    # samples are 5 s apart between shot changes, so merge wider gaps than the 1 s pipeline
    intervals = af.presence_intervals(times, names, 0.5, 6.0)
    cuts = [c['time_sec'] for c in signals['cuts']]
    return intervals, cuts, signals['asset']['duration_sec']


def _cut_lookup(intervals, cuts, params):
    out = {}
    for start, _, _ in sb.article_starts(intervals, params['min_gap_sec']):
        near = [c for c in cuts if start - 1.2 <= c <= start + 0.05]
        out[round(start, 3)] = {'time_sec': near[-1], 'score': 9.0} if near else None
    return out


def test_step1_and_step2_on_real_1028_broadcast():
    gold, fps, asset = vh.load_gold(GOLD)
    params = pg.load_config()
    intervals, cuts, duration = _1028_anchor_intervals_and_cuts()
    segs, opening, closing = sb.build_segments(intervals, duration, params['segment'],
                                               _cut_lookup(intervals, cuts, params['segment']))
    # step 1 alone: 16 cuts. 13 human starts within 1 frame; the first keeps the greeting and
    # article 11 is cut again where the anchor re-appears at 917 s (both sides flagged)
    rows, summary = vh.compare(gold, segs, fps, [0.034, 0.05, 0.5, 5.0])
    assert summary['matched'] == 15 and len(segs) == 16
    assert summary['within_tolerance']['0.05s']['start'] == 13
    assert rows[0]['start_error_sec'] == pytest.approx(54.988 - 59.226, abs=0.01)
    extra = [s for s in segs if s['segment_id'] in summary['extra_predictions']]
    assert len(extra) == 1 and extra[0]['start_sec'] == pytest.approx(901.0, abs=0.05)
    assert 'short_segment' in extra[0]['flags'] and extra[0]['needs_review']
    a11 = next(r for r in rows if r['article_id'] == 'article_11')
    assert a11['start_error_sec'] == pytest.approx(917.35 - 901.0, abs=0.1)
    assert segs[0]['needs_review'] and segs[-1]['needs_review']  # greeting, last end
    late = next(s for s in segs if s['start_sec'] == pytest.approx(917.35, abs=0.05))
    assert 'after_short_segment' in late['flags'] and late['needs_review']

    # step 2 with clips: first article (same anchor, greeting left out), article 11 as the
    # other anchor's version, last article with its end, article 4 in two versions
    g = {r['article_id']: r for r in gold}
    a1, a4, a11, a15 = g['article_01'], g['article_04'], g['article_11'], g['article_15']
    matches = [
        _m('c01', a1['start_sec'], a1['end_sec']),
        _m('c04m', a4['start_sec'], a4['end_sec']),
        _m('c04f', a4['start_sec'] + 6, a4['end_sec'], intro=False,
           body=(a4['start_sec'] + 7, a4['end_sec'])),
        _m('c11f', a11['start_sec'] + 5, a11['end_sec'], intro=False,
           body=(a11['start_sec'] + 5, a11['end_sec'])),
        _m('c15', a15['start_sec'], a15['end_sec']),
    ]
    doc = {'asset_id': asset, 'segments': segs, 'duration_sec': duration}
    arts = vc.verify_broadcast(doc, matches, params['verify'])
    rows, summary = vh.compare(gold, arts, fps, [0.034, 0.05, 0.5, 1.0])
    assert len(arts) == 15 and summary['matched'] == 15 and not summary['extra_predictions']
    assert summary['within_tolerance']['0.05s']['start'] == 15
    assert summary['within_tolerance']['1.0s']['end'] == 15
    assert summary['clip_check'] == {'confirmed': 3, 'partly_confirmed': 1, 'no_clip': 11,
                                     'conflict': 0}
    assert not any(a['needs_review'] for a in arts)
    label = vc.build_label({**doc, 'program': '8news', 'broadcast_date': '2026-10-28'}, arts,
                           {'url': 'https://www.youtube.com/watch?v=l8kl_k2YpoY'}, fps,
                           params['match'], params['verify'])
    starts = [a['start_frame_index'] for a in label['articles']]
    assert starts == sorted(starts) and label['opening']['end_sec'] == pytest.approx(59.226)
    assert set(label['articles'][3]['clip_video_ids']) == {'c04m', 'c04f'}


# ---------------------------------------------------------------- validation vs 10-28
GOLD = Path(__file__).resolve().parent / pg.DEFAULT_CONFIG['validation']['gold']


def test_validate_against_real_1028_gold():
    gold, fps, asset = vh.load_gold(GOLD)
    assert len(gold) == 15 and asset == 'l8kl_k2YpoY' and abs(fps - 29.97) < 0.01
    pred = [{'start_sec': g['start_sec'] + 0.02, 'end_sec': g['end_sec'] - 0.02,
             'clip_video_id': f'c{i}', 'confidence': 1.0, 'needs_review': False}
            for i, g in enumerate(gold)]
    pred[0]['start_sec'] -= 4.0  # clip keeps the greeting
    pred[0]['needs_review'] = True
    del pred[5]                  # one article without a clip
    pred.append({'start_sec': 1100, 'end_sec': 1110, 'clip_video_id': 'x', 'needs_review': False})
    rows, summary = vh.compare(gold, pred, fps, [0.034, 0.5, 1.0])
    assert summary['matched'] == 14 and summary['missing'] == ['article_06']
    assert summary['extra_predictions'] == ['x']
    assert summary['within_tolerance']['0.034s'] == {'start': 13, 'end': 14}
    assert summary['errors_over_1s'] == 1 and summary['errors_over_1s_flagged_for_review'] == 1
    assert rows[0]['start_error_frames'] == round(-3.98 * fps)
    assert '누락' in vh.markdown(asset, rows, summary)


# ---------------------------------------------------------------- anchors
def _identity_set(seed=0):
    rng = np.random.default_rng(seed)
    base = af.normalize(rng.normal(size=(3, 128)))
    emb, vids, truth = [], [], []
    for video in range(4):
        for who, count in ((0, 60), (1, 50), (2, 25 if video == 0 else 0)):  # 2 = one-off guest
            emb.append(base[who] + rng.normal(scale=0.06, size=(count, 128)))
            vids += [f'v{video}'] * count
            truth += [who] * count
    return af.normalize(np.concatenate(emb)), vids, np.array(truth), base


def test_cluster_and_pick_two_anchors():
    emb, vids, truth, base = _identity_set()
    labels, cents = af.cluster_embeddings(emb, 0.45)
    assert len(cents) == 3
    anchors = af.pick_anchors(labels, vids, 2)
    picked_truth = {int(np.bincount(truth[labels == k]).argmax()) for k in anchors}
    assert picked_truth == {0, 1}  # the guest seen in one broadcast is not an anchor
    idx, _ = af.assign_faces(emb, cents[anchors], 0.4)
    assert (idx[truth == 2] == -1).all()


def test_presence_intervals_and_article_anchor():
    times = [0, 1, 2, 3, 10, 11, 30, 31, 32]
    names = ['female'] * 4 + [None, None] + ['male'] * 3
    iv = af.presence_intervals(times, names, 1.0, 2.5)
    assert iv == [{'anchor': 'female', 'start_sec': 0, 'end_sec': 4.0},
                  {'anchor': 'male', 'start_sec': 30, 'end_sec': 33.0}]
    assert af.article_anchor(iv, 0, 25)[0] == 'female'
    assert af.article_anchor(iv, 29.5, 60)[0] == 'male'
    assert af.article_anchor(iv, 12, 28)[0] is None


def test_presence_intervals_with_other_face_at_same_time():
    # PC run 2026-12-10: an anchor and a non-anchor face in the same sample crashed sorting
    times = [10.0, 10.0, 11.0, 11.0, 12.0]
    names = ['female', None, None, 'female', 'male']
    out = af.presence_intervals(times, names, 1.0, 2.5)
    assert out == [{'anchor': 'female', 'start_sec': 10.0, 'end_sec': 12.0},
                   {'anchor': 'male', 'start_sec': 12.0, 'end_sec': 13.0}]
