# -*- coding: utf-8 -*-
"""Offline tests for cut_one_broadcast.py (no YouTube, no LLM server, no face models)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cut_one_broadcast as co  # noqa: E402

VTT = """WEBVTT
Kind: captions
Language: ko

00:00:01.000 --> 00:00:03.000 align:start position:0%
안녕하십니까<00:00:01.500><c> 8뉴스입니다</c>

00:00:03.000 --> 00:00:03.010
안녕하십니까 8뉴스입니다

00:00:03.010 --> 00:00:06.000
안녕하십니까 8뉴스입니다
첫 소식입니다

00:01:05.000 --> 00:01:07.000
KBC 홍길동입니다
"""


def test_parse_vtt_dedups_rolling_lines():
    segs = co.parse_vtt(VTT)
    texts = [s['text'] for s in segs]
    assert texts == ['안녕하십니까 8뉴스입니다', '첫 소식입니다', 'KBC 홍길동입니다']
    assert segs[0]['start_sec'] == 1.0
    assert segs[-1]['start_sec'] == 65.0


def seg(i, start, end, anchor='anchor_A', flags=()):
    return {
        'segment_id': f'seg_{i:02d}',
        'start_sec': start,
        'end_sec': end,
        'anchor': anchor,
        'flags': list(flags),
    }


def test_signals_find_signoff_and_transition():
    tr = [
        {'start_sec': 55, 'end_sec': 58, 'text': '광주 케이비씨 홍길동입니다'},
        {'start_sec': 60.2, 'end_sec': 63, 'text': '다음 소식입니다 광주시장이'},
    ]
    prompt, sig = co.build_prompt(tr, seg(1, 0, 60), seg(2, 60, 120, 'anchor_B'))
    assert sig['reporter_signoff_before'] == '케이비씨 홍길동입니다'
    assert sig['anchor_transition_phrase'] in ('다음 소식', '소식입니다')
    assert '광주시장' in prompt and 'anchor_A' in prompt and 'anchor_B' in prompt
    assert '[   +0.2초]' in prompt


def test_parse_decision_tolerates_fences_and_bad_values():
    d = co.parse_decision('```json\n{"decision":"same_item","title":"","reason":"대담"}\n```')
    assert d['decision'] == 'same_item'
    assert co.parse_decision('모르겠어요')['decision'] is None
    assert co.parse_decision('{"decision":"maybe"}')['decision'] is None


def test_apply_decisions_merge_closing_and_fallback():
    segs = [seg(1, 10, 100), seg(2, 100, 130), seg(3, 130, 250), seg(4, 250, 400), seg(5, 400, 420)]
    decs = [
        {'decision': 'new_item', 'title': '첫 기사'},
        {'decision': 'same_item'},
        {'decision': None},
        {'decision': 'new_item', 'title': '넷째'},
        {'decision': 'closing'},
    ]
    items = co.apply_decisions(segs, decs)
    assert [(i['start_sec'], i['end_sec']) for i in items] == [(10, 130), (130, 250), (250, 400)]
    assert items[0]['merged_from'] == ['seg_01', 'seg_02']
    assert items[1]['notes'] == ['llm_no_answer']
    assert 'next_is_closing' in items[2]['notes']
    # first candidate is never merged into the opening, early "closing" is ignored
    items = co.apply_decisions(
        segs[:3], [{'decision': 'same_item'}, {'decision': 'closing'}, {}], closing_window=1
    )
    assert len(items) == 3


def match(cid, start, end, intro=True, outro=True, body=None):
    b0, b1 = body or (start + 15, end)
    return {
        'clip_video_id': cid,
        'clip_title': cid,
        'start_sec': start,
        'end_sec': end,
        'body_start_sec': b0,
        'body_end_sec': b1,
        'intro_matched': intro,
        'outro_matched': outro,
        'confidence': 0.9,
    }


def test_compare_with_clips_errors_and_flags():
    items = co.segments_as_items(
        [seg(1, 10, 100), seg(2, 100, 200), seg(3, 200, 300), seg(4, 300, 400)]
    )
    matches = [
        match('c1', 10.3, 98.0),  # good, end 2s early
        match('c1b', 9.0, 98.0, intro=False, body=(30, 98)),  # other anchor version
        match('c2', 150, 290, body=(160, 290)),  # spans item 2 and 3
        match('c4a', 300, 350),
        match('c4b', 350.5, 400),
    ]  # two articles in item 4
    rows, orphans = co.compare_with_clips(items, matches)
    assert rows[0]['start_error_sec'] == -0.3 and rows[0]['end_error_sec'] == 2.0
    assert rows[0]['clip_count'] == 2
    assert any('잘못 자름' in n for n in rows[2]['notes'])
    assert rows[1]['notes'] == ['클립 없음']
    assert any('나눠야' in n for n in rows[3]['notes'])
    assert not orphans
    s = co.error_summary(rows)
    assert s['start']['n'] == 3 and s['split_needed'] == 1 and s['wrong_cut'] == 1
    md = co.render_report(
        {'video_id': 'x', 'url': 'u'}, rows, {'얼굴 규칙만': s}, orphans, {'stt_source': 'none'}
    )
    assert '| 1 | 00:10.00 |' in md and '-0.30' in md


def test_choose_broadcast_prefers_recent_with_clips():
    def v(i, role, prog, d):
        return {'video_id': i, 'role': role, 'program': prog, 'broadcast_date': d}
    cat = {
        'videos': [
            v('a', 'broadcast', '8news', '2026-12-01'),
            v('b', 'broadcast', '8news', '2026-12-05'),
            v('m', 'broadcast', 'morningwide', '2026-12-06'),
            *[v(f'c{i}', 'clip', 'clip', '2026-12-01') for i in range(4)],
            v('c9', 'clip', 'clip', '2026-12-05'),
        ]
    }
    assert co.choose_broadcast(cat)['video_id'] == 'a'
    cat['videos'] += [v(f'd{i}', 'clip', 'clip', '2026-12-05') for i in range(3)]
    assert co.choose_broadcast(cat)['video_id'] == 'b'
    assert co.choose_broadcast(cat, 'none') is None


def test_pick_anchor_clusters_skips_small_second_face():
    labels = np.array([0] * 300 + [1] * 200 + [2] * 10)
    assert co.pick_anchor_clusters(labels)[0] == [0, 1]
    labels = np.array([0] * 300 + [2] * 30)
    assert co.pick_anchor_clusters(labels)[0] == [0]


# ---------------------------------------------------------------- clip_rules.py
import clip_rules as cr  # noqa: E402

FFMPEG_LOG = """[silencedetect @ 0x1] silence_start: 0
[blackdetect @ 0x2] black_start:0 black_end:0.5005 black_duration:0.5005
[silencedetect @ 0x1] silence_end: 0.700023 | silence_duration: 0.700023
[silencedetect @ 0x1] silence_start: 30.2
[silencedetect @ 0x1] silence_start: 61.1
"""


def test_parse_intervals_and_measure():
    sil, black = cr.parse_intervals(FFMPEG_LOG, 62.0)
    assert sil == [(0.0, 0.700023), (61.1, 62.0)]  # last one stays open to the end
    assert black == [(0.0, 0.5005)]
    cues = [{'start_sec': 55.0, 'end_sec': 60.5, 'text': '광주 KBC 홍길동입니다'}]
    m = cr.measure_from(FFMPEG_LOG, 0.0, 62.0, 0.0, cues, cr.DEFAULTS)
    assert m['head_silence_sec'] == 0.7 and m['tail_silence_sec'] == 0.9
    assert m['head_black_sec'] == 0.5 and m['tail_black_sec'] == 0.0
    assert m['ending'] == 'signoff' and m['signoff_to_end_sec'] == 1.5
    m = cr.measure_from('', 0.0, 10.0, 0.2, [], cr.DEFAULTS)  # audio starts 0.2 s late
    assert m['head_silence_sec'] == 0.2 and m['ending'] == 'anchor_or_other'


def test_build_rules_needs_enough_clips():
    rows = [
        {'status': 'ok', 'head_silence_sec': h, 'tail_silence_sec': t, 'head_black_sec': 0,
         'tail_black_sec': 0, 'ending': e, 'signoff_to_end_sec': 1.0 if e == 'signoff' else None}
        for h, t, e in [(0.3, 1.0, 'signoff'), (0.4, 1.2, 'signoff'), (0.5, 0.8, 'x'),
                        (0.4, 1.1, 'signoff'), (0.2, 0.9, 'x'), (0.4, 1.0, 'signoff')]
    ] + [{'status': 'error'}]
    out = cr.build_rules(rows, min_samples=5)
    assert out['clips_measured'] == 6 and out['enough_data']
    assert out['rules']['head_silence_sec'] == 0.4
    assert out['rules']['tail_silence_other_sec'] == 1.0  # only 2 "other" clips -> all clips
    assert out['rules']['signoff_to_end_sec'] is None  # 4 < 5
    assert not cr.build_rules(rows[:3], min_samples=5)['enough_data']
    assert '앞 무음' in cr.render_md(out, cr.DEFAULTS)


def test_adjust_cut_uses_speech_edges():
    silences = [(9.0, 10.6), (69.0, 71.0)]
    speech = cr.speech_from_silences(silences, 9.0, 71.0)
    assert speech == [(10.6, 69.0)]
    rules = {'head_silence_sec': 0.4, 'tail_silence_other_sec': 1.0}
    start, end = cr.adjust_cut(10.0, 70.5, speech, rules)
    assert abs(start - 10.2) < 0.02 and abs(end - 70.0) < 0.02
    # no speech nearby -> unchanged
    assert cr.adjust_cut(10.0, 70.5, [], rules) == (10.0, 70.5)
    assert cr.adjust_cut(10.0, 70.5, speech, {}) == (10.0, 70.5)


def test_adjust_cut_keeps_cut_while_talking_and_ignores_word_gaps():
    silences = [(9.0, 10.6), (30.0, 30.08), (69.0, 71.0)]
    speech = cr.speech_from_silences(silences, 9.0, 71.0)
    assert speech == [(10.6, 69.0)]  # 0.08 s word gap is not a pause
    rules = {'head_silence_sec': 0.4, 'tail_silence_other_sec': 1.0}
    # anchor already talking across the cut at 20 s and 50 s: keep both cuts
    assert cr.adjust_cut(20.0, 50.0, speech, rules) == (20.0, 50.0)


def test_one_anchor_per_broadcast():
    # 2026-12-10 PC run: a reporter's face became "anchor B"; one broadcast has one anchor
    labels = np.array([0] * 167 + [1] * 48 + [2] * 10)
    assert co.pick_anchor_clusters(labels, co.ANCHORS_PER_BROADCAST)[0] == [0]


def test_card_lengths_finds_shared_end_screen():
    rng = np.random.default_rng(0)
    card = rng.integers(0, 255, (20, 36, 64)).astype(np.float32)  # 2 s at 10 fps, from the end
    seqs = []
    for i, n in enumerate([20, 20, 20, 19, 20]):
        body = rng.integers(0, 255, (30, 36, 64)).astype(np.float32)
        seqs.append(np.concatenate([card[:n] + rng.normal(0, 2, (n, 36, 64)), body]))
    lengths, sec = cr.card_lengths(seqs, 0.1, cr.DEFAULTS)
    assert sec == 2.0 and lengths[3] == 1.9
    # clips ending on different pictures: no shared screen
    other = [rng.integers(0, 255, (40, 36, 64)) for _ in range(5)]
    assert cr.card_lengths(other, 0.1, cr.DEFAULTS) == ([0.0] * 5, 0.0)


def test_measure_raw_skips_end_card():
    # body ends at 60 s with 0.8 s quiet, then a 2 s end card with music (no silence)
    raw = {'video_start': 0.0, 'video_end': 62.0, 'silences': [[0.0, 0.3], [59.2, 60.0]],
           'blacks': [], 'signoff_cue_ends': [58.9]}
    m = cr.measure_raw(raw, cr.DEFAULTS, 0.0, 2.0)
    assert m['tail_card_sec'] == 2.0 and m['duration_sec'] == 60.0
    assert m['tail_silence_sec'] == 0.8 and m['head_silence_sec'] == 0.3
    assert m['ending'] == 'signoff' and m['signoff_to_end_sec'] == 1.1
    assert cr.measure_raw(raw, cr.DEFAULTS)['tail_silence_sec'] == 0.0  # card hides the quiet part


def test_mp4_command_appends_end_card():
    cmd = co.mp4_command('ffmpeg', 'b.mp4', 10.0, 50.0, 'o.mp4', (1280, 720), None, 'end.mp4')
    graph = cmd[cmd.index('-filter_complex') + 1]
    i = cmd.index('b.mp4')
    assert cmd[i - 5:i + 1] == ['-ss', '10.000', '-t', '50.000', '-i', 'b.mp4']
    assert 'end.mp4' in cmd and '[v0][a0][v1][a1]concat=n=2:v=1:a=1' in graph
    plain = co.mp4_command('ffmpeg', 'b.mp4', 10.0, 50.0, 'o.mp4', (1280, 720))
    assert '-filter_complex' not in plain


def test_card_lengths_still_last_frames_do_not_cut_card_short():
    # 2026-12-14: the last frames are a still picture (noise ~0), the rest of the card has
    # normal encoding noise (~3). The old limit (5 x noise) ended the card after 0.5 s and the
    # rest of the card became "+5 s end silence".
    rng = np.random.default_rng(1)
    card = rng.integers(0, 255, (60, 36, 64)).astype(np.float32)  # 6 s card
    seqs = []
    for _ in range(6):
        noise = np.concatenate([rng.normal(0, 0.05, (5, 36, 64)), rng.normal(0, 3.5, (55, 36, 64))])
        body = rng.integers(0, 255, (40, 36, 64)).astype(np.float32)
        x = np.concatenate([card + noise, body])
        x[20] += 40  # one odd frame inside the card
        seqs.append(x)
    lengths, sec = cr.card_lengths(seqs, 0.1, cr.DEFAULTS)
    assert sec == 6.0 and all(v == 6.0 for v in lengths)


def test_build_rules_caps_long_tail_and_skips_clips_without_card():
    base = {'status': 'ok', 'head_silence_sec': 0.4, 'head_black_sec': 0, 'tail_black_sec': 0,
            'ending': 'x', 'signoff_to_end_sec': None}
    rows = [dict(base, tail_silence_sec=5.0, tail_card_sec=0.5) for _ in range(5)]
    rows += [dict(base, tail_silence_sec=9.0, tail_card_sec=0.0)]
    out = cr.build_rules(rows, 5, {'tail': {'card_sec': 0.5, 'file': 'end_card.mp4'}}, 2.0)
    assert out['clips_without_end_card'] == 1
    assert out['rules']['tail_silence_other_sec'] == 2.0
    assert out['tail_capped_from'] == {
        'tail_silence_signoff_sec': 5.0,
        'tail_silence_other_sec': 5.0,
    }
    assert '너무 길게' in cr.render_md(out, cr.DEFAULTS)


def _fake_whisper(fail_on_gpu, made, calls, stop_after=None):
    class Piece:
        def __init__(self, t):
            self.start, self.end, self.text = t, t + 10, f'말 {t}'

    class Info:
        duration = 100.0

    class FakeModel:
        def __init__(self, name, device, compute_type, cpu_threads):
            made.append((device, compute_type))
            self.device = device

        def transcribe(self, media, **opts):
            calls.append(opts)
            start = int(opts.get('clip_timestamps', [0])[0])

            def gen():
                if fail_on_gpu and self.device != 'cpu':
                    raise RuntimeError('Library cublas64_12.dll is not found')
                for t in range(start, 100, 10):
                    if stop_after is not None and t >= stop_after:
                        raise KeyboardInterrupt
                    yield Piece(t)
            return gen(), Info()
    return FakeModel


def test_whisper_falls_back_to_cpu_and_shows_progress(tmp_path, monkeypatch, capsys):
    import cut_one_broadcast as co
    monkeypatch.setattr(co, 'whisper_device', lambda: ('cuda', 'float16'))
    monkeypatch.setattr(co, 'load_audio_16k', lambda media, ffmpeg='ffmpeg': co.np.zeros(16000, 'float32'))
    made, calls = [], []
    ticks = iter(range(0, 10000, 5))
    segs = co.whisper_segments(_fake_whisper(True, made, calls), 'small', 'x.mp4', tmp_path / 'p.json',
                               report_every=30, now=lambda: next(ticks))
    assert made == [('cuda', 'float16'), ('cpu', 'int8')]
    assert [x['start_sec'] for x in segs] == list(range(0, 100, 10))
    out = capsys.readouterr().out
    assert 'CPU로 합니다' in out and '/ 1:40 (' in out and '남은 시간' in out


def test_whisper_resumes_from_partial(tmp_path, monkeypatch):
    import pytest

    import cut_one_broadcast as co
    monkeypatch.setattr(co, 'whisper_device', lambda: ('cpu', 'int8'))
    monkeypatch.setattr(co, 'load_audio_16k', lambda media, ffmpeg='ffmpeg': co.np.zeros(16000, 'float32'))
    partial = tmp_path / 'p.json'
    made, calls = [], []
    with pytest.raises(KeyboardInterrupt):  # 중간에 멈춤 (창을 닫았거나 [멈추기])
        co.whisper_segments(_fake_whisper(False, made, calls, stop_after=60), 'small', 'x.mp4', partial,
                            report_every=10)
    assert partial.exists()
    calls.clear()
    segs = co.whisper_segments(_fake_whisper(False, made, calls), 'small', 'x.mp4', partial, report_every=10)
    assert calls[0].get('clip_timestamps') == [60]          # 저장된 마지막 줄 끝(60초)부터 이어서
    assert [x['start_sec'] for x in segs] == list(range(0, 100, 10))


def test_whisper_gets_audio_array_not_file_path(tmp_path, monkeypatch):
    """faster-whisper 에 파일 경로가 아니라 FFmpeg 로 꺼낸 숫자 배열을 넘김 (PyAV 버전 문제 피하기)."""
    import cut_one_broadcast as co
    monkeypatch.setattr(co, 'whisper_device', lambda: ('cpu', 'int8'))
    seen = []
    monkeypatch.setattr(co, 'load_audio_16k', lambda media, ffmpeg='ffmpeg': seen.append((media, ffmpeg))
                        or co.np.zeros(16000, 'float32'))
    made, calls = [], []
    Fake = _fake_whisper(False, made, calls)
    got = []
    orig = Fake.transcribe
    Fake.transcribe = lambda self, audio, **o: got.append(audio) or orig(self, audio, **o)
    co.whisper_segments(Fake, 'small', 'x.mp4', tmp_path / 'p.json', ffmpeg='my_ffmpeg')
    assert seen == [('x.mp4', 'my_ffmpeg')]
    assert isinstance(got[0], co.np.ndarray) and got[0].dtype == co.np.float32


def test_load_audio_16k_with_real_ffmpeg(tmp_path):
    import shutil
    import subprocess

    import pytest

    import cut_one_broadcast as co
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg 없음')
    src = tmp_path / 'tone.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=black:s=64x64:d=2',
                    '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100:duration=2',
                    '-ac', '2', '-shortest', '-c:v', 'libx264', '-c:a', 'aac', str(src)], check=True)
    audio = co.load_audio_16k(src)
    assert audio.dtype == co.np.float32
    assert abs(len(audio) / co.WHISPER_RATE - 2.0) < 0.1
    assert 0.1 < float(abs(audio).max()) <= 1.0
    with pytest.raises(SystemExit):
        co.load_audio_16k(tmp_path / 'missing.mp4')


def test_anchor_is_the_face_that_keeps_coming_back_to_the_same_seat():
    # up_a52806228fbb: 인터뷰 손님이 한 번 길게(200장) 나와서 앵커(여러 번, 186장) 대신 뽑혔음
    guest = np.arange(864, 1064)
    anchor = np.concatenate([np.arange(t, t + 9) for t in range(1270, 2270, 100)])
    mayor = np.concatenate([np.arange(t, t + 6) for t in range(1300, 2300, 100)])
    times = np.concatenate([guest, anchor, mayor]).astype(float)
    labels = np.array([0] * len(guest) + [1] * len(anchor) + [2] * len(mayor))
    boxes = np.zeros((len(times), 4))
    boxes[:, 2] = 0.09
    boxes[labels == 0, 0] = 0.30
    boxes[labels == 1, 0] = 0.22
    boxes[labels == 2, 0] = np.repeat(np.linspace(0.05, 0.85, 10), 6)   # 나올 때마다 다른 자리
    assert co.pick_anchor_clusters(labels, 1)[0] == [0]
    assert co.pick_anchor_clusters(labels, 1, times=times, boxes=boxes)[0] == [1]
    only_guest = labels == 0                                # 돌아온 사람이 없으면 예전처럼 많이 나온 얼굴
    assert co.pick_anchor_clusters(labels[only_guest], 1, times=times[only_guest], boxes=boxes[only_guest])[0] == [0]


def test_step_faces_looks_only_inside_local_news(tmp_path):
    import pg_common as pg
    guest, anchor = np.eye(128, dtype=np.float32)[0], np.eye(128, dtype=np.float32)[1]
    times = np.array([float(t) for t in range(100, 300)] + [float(t) for t in range(1270, 1300)])
    emb = np.array([guest] * 200 + [anchor] * 30)
    (tmp_path / 'faces').mkdir()
    np.savez(tmp_path / 'faces' / 'v.npz', time_sec=times, embedding=emb, score=np.ones(230),
             bbox=np.tile([0.2, 0.1, 0.09, 0.2], (230, 1)), crop=np.zeros((230, 112, 112, 3), np.uint8),
             fps=np.array(30.0), sample_sec=np.array(1.0), frames_read=np.array(108000))
    config = pg.load_config(None)
    window = {'start': 1267.5, 'end': 2600.0, 'how': '중간 인사'}
    import anchor_faces as af
    from unittest import mock
    with mock.patch.object(af, 'contact_sheet'):
        whole = co.step_faces(config, tmp_path, {'video_id': 'v'}, tmp_path)
        assert whole[1][0]['centroid'][0] == 1.0          # 손님 (한 번씩만 나와서 많이 나온 얼굴)
        local = co.step_faces(config, tmp_path, {'video_id': 'v'}, tmp_path, window)
        assert local[1][0]['centroid'][1] == 1.0 and local[3]   # 범위가 바뀌면 저장된 앵커를 다시 고름
        assert min(local[0]['time_sec']) == 1270.0
        assert not co.step_faces(config, tmp_path, {'video_id': 'v'}, tmp_path, window)[3]
