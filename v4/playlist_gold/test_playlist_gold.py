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
import validate_against_human as vh  # noqa: E402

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


def make_config(tmp_path, roles=('broadcast', 'clip')):
    cfg = {'data_root': str(tmp_path / 'data'),
           'playlists': [{'id': 'PLA', 'role': roles[0], 'label': 'A'},
                         {'id': 'PLB', 'role': roles[1], 'label': 'B'}]}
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
    assert r['confidence'] > 0.9 and not mc.needs_review(r, params)

    other = synth_speechlike(40, 99)
    r2 = mc.match_pair(bf, mc.features(other, SR), params, None, b, other)
    assert mc.needs_review(r2, params) and r2['confidence'] < 0.3


def test_match_pair_flags_spliced_clip():
    params = pg.load_config()['match']
    b = synth_speechlike(600, 2)
    intro = synth_speechlike(6, 50)  # title sting that is not in the broadcast
    clip = np.concatenate([intro, b[int(100 * SR):int(140 * SR)]])
    r = mc.match_pair(mc.features(b, SR), mc.features(clip, SR), params, None, b, clip)
    assert 'head_unmatched' in r['flags'] and mc.needs_review(r, params)
    start, _ = mc.to_video_axis(r, 0.0, 0.0)
    assert abs(start - 100.0) <= 1.0


@pytest.mark.skipif(not HAS_FFMPEG, reason='ffmpeg/ffprobe required')
def test_match_catalog_end_to_end_with_codecs(tmp_path):
    cfg = make_config(tmp_path)
    media = pg.data_root(cfg) / 'media'
    (media / 'broadcast').mkdir(parents=True)
    (media / 'clip').mkdir(parents=True)
    b = synth_speechlike(300, 7)
    write_audio(media / 'broadcast' / 'full1.m4a', b, ['-c:a', 'aac', '-b:a', '96k'])
    truth = {'c1': (30.0, 75.0), 'c2': (75.0, 120.5), 'c3': (200.25, 241.0)}
    for cid, (s, e) in truth.items():
        piece = 0.7 * b[int(s * SR):int(e * SR)]
        write_audio(media / 'clip' / f'{cid}.mp4', piece, ['-c:a', 'aac', '-b:a', '64k'])
    write_audio(media / 'clip' / 'bad.mp4', synth_speechlike(30, 123), ['-c:a', 'aac'])
    write_audio(media / 'clip' / 'other_day.mp4', b[:SR * 30], ['-c:a', 'aac'])
    _write_raw(cfg, 'PLA', [{'id': 'full1', 'title': '뉴스 2026.10.28', 'duration': 300}])
    _write_raw(cfg, 'PLB', [{'id': c, 'title': f'기사 {c}', 'upload_date': '20261028'}
                            for c in truth] +
               [{'id': 'bad', 'title': '무관한 영상', 'upload_date': '20261028'},
                {'id': 'other_day', 'title': '다른 날', 'upload_date': '20261101'}])
    catalog = cp.build_catalog(cfg)
    results = mc.match_catalog(cfg, catalog, log=lambda *_: None)
    labels = mc.write_outputs(cfg, catalog, results)

    by = {r['clip_video_id']: r for r in results}
    for cid, (s, e) in truth.items():
        assert abs(by[cid]['start_sec'] - s) < 0.05, by[cid]
        assert abs(by[cid]['end_sec'] - e) < 0.08, by[cid]
        assert not by[cid]['needs_review'], by[cid]
    assert by['bad']['needs_review']
    assert by['other_day']['status'] == 'no_broadcast_for_date'

    lab = labels['full1']
    assert lab['schema_version'] == 'kbc.boundary-labels/1' and lab['human_verified'] is False
    good = [a['clip_video_id'] for a in lab['articles'] if not a['needs_review']]
    assert good == ['c1', 'c2', 'c3']
    first = lab['articles'][0]
    assert first['start_frame_index'] == round(first['start_sec'] * 30000 / 1001)
    assert (pg.data_root(cfg) / 'labels' / 'full1.json').exists()
    queue = (pg.data_root(cfg) / 'matches' / 'review_queue.csv').read_text(encoding='utf-8-sig')
    assert 'bad' in queue and 'other_day' in queue and 'c1' not in queue
    # cached features are reused on a second run
    assert list((pg.data_root(cfg) / 'cache' / 'features').glob('full1_*.npy'))


def test_overlap_marking():
    rows = [{'status': 'matched', 'broadcast_video_id': 'b', 'start_sec': 0, 'end_sec': 50,
             'flags': [], 'needs_review': False},
            {'status': 'matched', 'broadcast_video_id': 'b', 'start_sec': 40, 'end_sec': 90,
             'flags': [], 'needs_review': False},
            {'status': 'matched', 'broadcast_video_id': 'b', 'start_sec': 90, 'end_sec': 120,
             'flags': [], 'needs_review': False}]
    mc.mark_overlaps(rows, 0.5)
    assert rows[0]['flags'] == ['overlap'] and rows[1]['needs_review'] and not rows[2]['flags']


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
