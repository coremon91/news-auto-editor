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
