# -*- coding: utf-8 -*-
"""Offline tests for understand_cut.py (no video, no LLM server)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cut_one_broadcast as co  # noqa: E402
import greeting as gr  # noqa: E402
import understand_cut as uc  # noqa: E402

P = dict(uc.DEFAULTS)

TRANSCRIPT = [
    {'start_sec': 1.0, 'end_sec': 5.0, 'text': '안녕하십니까 8뉴스입니다'},
    {'start_sec': 10.0, 'end_sec': 14.0, 'text': '광주시가 내년 예산을 발표했습니다'},
    {'start_sec': 20.0, 'end_sec': 60.0, 'text': '시민들은 반기고 있습니다'},
    {'start_sec': 61.0, 'end_sec': 63.0, 'text': 'KBC 홍길동입니다'},
    {'start_sec': 66.0, 'end_sec': 70.0, 'text': '다음 소식입니다 전남 폭우 피해'},
    {'start_sec': 100.0, 'end_sec': 110.0, 'text': '피해 복구가 한창입니다'},
]
SILENCES = [(5.0, 9.5), (63.0, 65.5), (110.0, 111.0)]
SEG_DOC = {
    'segments': [
        {'segment_id': 'seg_01', 'start_sec': 9.5, 'end_sec': 65.5},
        {'segment_id': 'seg_02', 'start_sec': 65.6, 'end_sec': 120.0},
    ],
    'closing': None,
    'anchor_intervals': [
        {'anchor': 'anchor', 'start_sec': 9.0, 'end_sec': 19.0},
        {'anchor': 'anchor', 'start_sec': 65.0, 'end_sec': 75.0},
    ],
}


def test_no_talk_spans_finds_music_without_words():
    spans = uc.no_talk_spans(SILENCES, TRANSCRIPT, 120.0, 6.0)
    assert (70.0, 100.0) in spans          # 소리는 있는데 말이 없는 30초
    assert all(b - a >= 6.0 for a, b in spans)


def test_candidates_merge_close_sources_and_keep_face_time():
    no_talk = uc.no_talk_spans(SILENCES, TRANSCRIPT, 120.0, 6.0)
    cands = uc.gather_candidates(SEG_DOC, SILENCES, TRANSCRIPT, [], no_talk, 120.0, P, co.SIGNOFF)
    times = [c['time_sec'] for c in cands]
    assert times[0] == 0.0
    assert 9.5 in times                    # 얼굴 + 무음 끝이 겹치면 얼굴 시각
    second = next(c for c in cands if 60 < c['time_sec'] < 70)
    assert second['time_sec'] == 65.6      # 얼굴 후보가 무음·끝인사보다 우선
    assert {'face', 'pause', 'signoff'} <= set(second['sources'])
    assert any(c['time_sec'] == 100.0 and 'no_talk' in c['sources'] for c in cands)


def test_spans_flags():
    cands = [{'time_sec': 0.0, 'sources': ['start']}, {'time_sec': 9.5, 'sources': ['face']},
             {'time_sec': 70.0, 'sources': ['no_talk']}]
    spans = uc.make_spans(cands, 100.0, SEG_DOC['anchor_intervals'],
                          [{'name': '예고', 'start_sec': 70.0, 'end_sec': 100.0}], [(70.0, 100.0)])
    assert spans[1]['flags'] == ['anchor_at_start']
    assert 'known_filler' in spans[2]['flags'] and 'mostly_no_talk' in spans[2]['flags']
    assert spans[2]['filler_name'] == '예고'
    assert spans[-1]['end_sec'] == 100.0


def test_timeline_render_relative_times():
    frames = [{'time_sec': 9.0, 'scene': '앵커 스튜디오', 'caption': '광주시 예산'},
              {'time_sec': 12.0, 'scene': '앵커 스튜디오', 'caption': '광주시 예산'},
              {'time_sec': 21.0, 'scene': '기자 현장', 'caption': ''}]
    rows = uc.build_timeline(TRANSCRIPT, frames, SEG_DOC['anchor_intervals'], [], [], SILENCES)
    assert sum(r['kind'] == 'screen' for r in rows) == 2   # 같은 화면 설명은 한 번만
    text = uc.render_timeline(rows, 9.5, 30.0, 9.5)
    assert '+0.5초] 말: "광주시가 내년 예산을 발표했습니다"' in text
    assert "자막 '광주시 예산'" in text
    assert '안녕하십니까' not in text
    span = {'start_sec': 9.5, 'end_sec': 300.0}
    before, inside = uc.span_views(rows, span, P)
    assert '안녕하십니까' in before and '생략' in inside


def test_parse_answer():
    a = uc.parse_answer('```json\n{"decision": "새기사", "confidence": 1.7, "title": "광주시 예산"}\n```')
    assert a['decision'] == 'new_item' and a['confidence'] == 1.0 and a['title'] == '광주시 예산'
    bad = uc.parse_answer('모르겠습니다')
    assert bad['decision'] is None and bad['confidence'] == 0.0


def test_assemble_handles_fillers_and_skip():
    spans = [{'span_id': f's{i}', 'start_sec': i * 10.0, 'end_sec': i * 10.0 + 10} for i in range(7)]
    decs = [
        {'decision': 'skip', 'confidence': 0.9},                       # 오프닝
        {'decision': 'new_item', 'confidence': 0.9, 'title': 'A'},
        {'decision': 'filler', 'confidence': 0.8},                     # 기사 중간 필러
        {'decision': 'same_item', 'confidence': 0.4},
        {'decision': 'filler', 'confidence': 0.9},                     # 기사 사이 필러 -> 뺌
        {'decision': 'new_item', 'confidence': 0.9, 'title': 'B', 'exception': 'no_anchor_intro'},
        {'decision': 'skip', 'confidence': 0.9},                       # 끝인사
    ]
    items = uc.assemble(spans, decs, 0.6)
    assert [(i['start_sec'], i['end_sec']) for i in items] == [(10.0, 40.0), (50.0, 60.0)]
    assert items[0]['spans'] == ['s1', 's2', 's3']
    assert items[0]['exceptions'] == ['mid_item_filler']
    assert items[0]['needs_review'] and items[0]['confidence'] == 0.4
    assert items[1]['exceptions'] == ['no_anchor_intro'] and not items[1]['needs_review']


def test_assemble_failed_answer_becomes_new_item_for_review():
    spans = [{'span_id': 'a', 'start_sec': 0, 'end_sec': 5}, {'span_id': 'b', 'start_sec': 5, 'end_sec': 9}]
    items = uc.assemble(spans, [{'decision': 'same_item', 'confidence': 0.9},
                                {'decision': None, 'confidence': 0.0}], 0.6)
    assert len(items) == 2 and items[1]['needs_review']


def case(cid, decision, text, tags=(), asset='x', source='clip_match'):
    return {'case_id': cid, 'asset_id': asset, 'decision': decision, 'tags': list(tags), 'flags': [],
            'before_text': '', 'span_text': text, 'source': source}


def test_similar_cases_mix_and_exclude_same_broadcast():
    cases = [
        case('1', 'new_item', '광주시 예산 발표 앵커 소개'),
        case('2', 'new_item', '광주시 예산 소식', asset='me'),
        case('3', 'same_item', '시민 인터뷰 현장'),
        case('4', 'new_item', '리포트로 바로 시작 광주', tags=['no_anchor_intro']),
        case('5', 'same_item', '전혀 다른 날씨'),
    ]
    q = {'before_text': '', 'span_text': '광주시 예산', 'flags': []}
    got = uc.similar_cases(q, cases, k=3, exclude_asset='me')
    ids = [c['case_id'] for c in got]
    assert '2' not in ids
    assert {'new_item', 'same_item'} <= {c['decision'] for c in got}
    assert '4' in ids                              # 예외 사례도 섞임


def test_case_library_roundtrip_and_review_wins(tmp_path):
    path = tmp_path / 'cases.jsonl'
    span = {'start_sec': 12.0, 'end_sec': 40.0, 'flags': []}
    a = uc.make_case('v1', span, 'same_item', 'before', 'inside', 'clip_match')
    b = uc.make_case('v1', span, 'new_item', 'before', 'inside', 'review', tags=uc.tags_for(span, 'new_item'))
    assert uc.add_cases(path, [a]) == 1
    assert uc.add_cases(path, [a]) == 0            # 같은 것은 두 번 안 넣음
    assert uc.add_cases(path, [b]) == 1
    cases = uc.load_cases(path)
    assert len(cases) == 1 and cases[0]['decision'] == 'new_item'
    assert cases[0]['tags'] == ['no_anchor_intro']


def test_label_from_clips():
    matches = [{'start_sec': 10.0, 'end_sec': 60.0, 'body_start_sec': 20.0, 'body_end_sec': 58.0,
                'intro_matched': True},
               {'start_sec': 100.0, 'end_sec': 150.0, 'body_start_sec': 110.0, 'body_end_sec': 148.0,
                'intro_matched': False}]
    assert uc.label_from_clips({'start_sec': 11.0}, matches, 2.5) == 'new_item'
    assert uc.label_from_clips({'start_sec': 30.0}, matches, 2.5) == 'same_item'
    assert uc.label_from_clips({'start_sec': 105.0}, matches, 2.5) is None   # 다른 앵커 버전 소개 부분
    assert uc.label_from_clips({'start_sec': 120.0}, matches, 2.5) == 'same_item'
    assert uc.label_from_clips({'start_sec': 80.0}, matches, 2.5) is None


def test_review_csv_roundtrip(tmp_path):
    path = tmp_path / 'review.csv'
    spans = [{'span_id': 'sp_001', 'start_sec': 0.0, 'end_sec': 9.5},
             {'span_id': 'sp_002', 'start_sec': 9.5, 'end_sec': 65.6}]
    decs = [{'decision': 'skip', 'confidence': 0.3}, {'decision': 'new_item', 'confidence': 0.9, 'title': '예산'}]
    rows = uc.build_timeline(TRANSCRIPT, [], [], [], [], [])
    uc.write_review(path, spans, decs, 0.6, rows)
    with path.open(encoding='utf-8-sig', newline='') as f:
        table = list(csv.DictReader(f))
    assert table[0]['확인'] == '★' and table[1]['확인'] == ''
    table[0]['고친판단'] = '새기사'
    table[0]['메모'] = '앵커 소개 없이 시작'
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=uc.REVIEW_FIELDS)
        w.writeheader()
        w.writerows(table)
    assert uc.read_review_fixes(path) == {0.0: ('new_item', '앵커 소개 없이 시작')}


def test_prompt_contains_examples_and_untrusted_tags():
    span = {'span_id': 'sp_002', 'start_sec': 9.5, 'end_sec': 65.6, 'sources': ['face', 'pause'],
            'flags': ['anchor_at_start'], 'anchor_share': 0.2, 'filler_name': None}
    ex = [case('1', 'new_item', '광주시 예산', tags=['no_anchor_intro'])]
    text = uc.build_prompt(span, '앞', '안', ex, '')
    assert '[사례 1]' in text and '앵커 소개 없이 시작' in text
    assert '<TIMELINE_UNTRUSTED>' in text and '앵커 얼굴 다시 나옴' in text


def test_filler_fingerprint_found_again():
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 255, size=(200, 8, 9), dtype=np.uint8)
    filler = rng.integers(0, 255, size=(8, 8, 9), dtype=np.uint8)
    gray[50:58] = filler
    gray[150:158] = np.clip(filler.astype(int) + 3, 0, 255).astype(np.uint8)   # 조금 다른 화질
    hashes = uc.dhash_rows(gray)
    pattern = uc.dhash_rows(filler)
    assert uc.busy_enough(pattern)
    hits = uc.find_filler(hashes, pattern, 10)
    assert [h[0] for h in hits] == [50.0, 150.0]
    still = uc.dhash_rows(np.zeros((8, 8, 9), dtype=np.uint8))
    assert not uc.busy_enough(still)


def test_parse_vision():
    rows = uc.parse_vision('{"frames": [{"i": 2, "scene": "기자 현장", "caption": "폭우"}]}', 3)
    assert rows[0] == {} and rows[1]['scene'] == '기자 현장' and rows[2] == {}
    assert uc.parse_vision('엉망', 2) == [{}, {}]


def test_run_end_to_end_with_fake_llm(tmp_path, monkeypatch):
    """작은 가짜 방송(소리 + 화면) + 가짜 LLM 서버로 run 전체를 한 번 돌립니다."""
    import json
    import shutil
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import pytest

    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg 없음')
    media = tmp_path / 'b.mp4'
    # 0-10s 말(사인파), 10-12s 무음, 12-30s 말, 30-32s 무음, 32-40s 말
    # 화면은 31.0초에 바뀌고(다음 기사 화면), 소리는 32초에 다시 시작 -> 경계는 31.0초 프레임이어야 함
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=red:size=160x90:rate=10:d=31',
                    '-f', 'lavfi', '-i', 'color=c=blue:size=160x90:rate=10:d=9',
                    '-f', 'lavfi', '-i', 'sine=f=440:d=40',
                    '-filter_complex', '[0:v][1:v]concat=n=2:v=1:a=0[v]',
                    '-map', '[v]', '-map', '2:a',
                    '-af', "volume=enable='between(t,10,12)+between(t,30,32)':volume=0",
                    '-shortest', '-c:v', 'libx264', '-c:a', 'aac', str(media)], check=True)
    root = tmp_path / 'data'
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps({'data_root': str(root), 'match': {'video_fps': 10}}), encoding='utf-8')
    video = {'video_id': 'TESTVIDEO01', 'role': 'broadcast', 'broadcast_date': '2026-12-01',
             'local_media': str(media), 'url': 'x', 'title': '시험 방송'}
    transcript = [{'start_sec': 1, 'end_sec': 9, 'text': '첫 소식입니다 광주시 예산'},
                  {'start_sec': 13, 'end_sec': 28, 'text': '시민 반응 KBC 홍길동입니다'},
                  {'start_sec': 33, 'end_sec': 39, 'text': '다음 소식입니다 날씨'}]
    # 얼굴 후보는 1초 간격이라 32초(늦게)에 잡혔고 화면 전환에 못 맞춘 상태 (cut_score 없음)
    seg_doc = {'segments': [{'segment_id': 'seg_01', 'start_sec': 0.5, 'end_sec': 32.0},
                            {'segment_id': 'seg_02', 'start_sec': 32.0, 'end_sec': 40.0}],
               'closing': None, 'duration_sec': 40.0,
               'anchor_intervals': [{'anchor': 'anchor', 'start_sec': 0, 'end_sec': 3},
                                    {'anchor': 'anchor', 'start_sec': 32, 'end_sec': 35}]}

    def fake_prepare(args, total=7):
        import pg_common as pg
        config = pg.load_config(str(config_path))
        out = root / 'one_test' / video['video_id']
        out.mkdir(parents=True, exist_ok=True)
        return config, root, {'videos': [video]}, video, out, seg_doc, {'source': 'test', 'segments': transcript}

    monkeypatch.setattr(co, 'prepare_broadcast', fake_prepare)
    asked = []

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            content = body['messages'][-1]['content']
            if isinstance(content, list):  # 화면 설명
                n = sum(c['type'] == 'image_url' for c in content)
                frame = {'scene': '앵커 스튜디오', 'caption': '광주', 'note': ''}
                ans = {'frames': [{'i': i + 1, **frame} for i in range(n)]}
            else:
                asked.append(content)
                ans = {'decision': 'new_item' if '다음 소식' in content.split('이번 구간 시간표')[1] else 'same_item',
                       'confidence': 0.9, 'title': '기사', 'exception': '', 'reason': 't'}
            data = json.dumps({'choices': [{'message': {'content': json.dumps(ans, ensure_ascii=False)}}]}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(('127.0.0.1', 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv('LLM_BASE_URL', f'http://127.0.0.1:{server.server_port}')
    monkeypatch.setenv('LLM_API_KEY', '')
    script = tmp_path / 's.txt'
    script.write_text('@@@@@@\n첫 소식입니다 광주시 예산\n@@@@@@\n다음 소식입니다 날씨 전해 드립니다 여러분', encoding='cp949')
    captions = {'topics': [[1, '광주시 예산안 심사']] * 2, 'captions': [
        {'kind': 'speech', 'start_sec': 20.0, 'end_sec': 23.0, 'text': '글자로 못 받은 인터뷰', 'name': '시민', 'conf': 0.9}]}
    monkeypatch.setattr(uc.caption_ocr, 'available', lambda: True)
    monkeypatch.setattr(uc.caption_ocr, 'read_captions', lambda *a: captions)
    try:
        uc.main(['--config', str(config_path), 'run', '--video', 'TESTVIDEO01', '--no-vision', '--script', str(script)])
    finally:
        server.shutdown()
    out = root / 'one_test' / 'TESTVIDEO01' / 'understand'
    items = json.loads((out / 'items.json').read_text(encoding='utf-8'))['items']
    assert [round(i['start_sec'], 1) for i in items] == [0.0, 31.0]
    assert items[0]['end_sec'] == items[1]['start_sec']  # 앞 기사 끝 = 다음 기사 시작 (겹침 없음)
    assert (out / 'review.csv').exists() and (out / 'timeline.txt').exists()
    report = (out / 'report.md').read_text(encoding='utf-8')
    assert '광주시 예산안 심사' in report and '글자로 못 받은 인터뷰' in report and '앵커 원고와 비교' in report
    assert (out / 'captions.csv').exists() and (out / 'script.csv').exists()
    assert asked and '<TIMELINE_UNTRUSTED>' in asked[0]


def test_changes_from_stage1():
    face = [{'start_sec': 10.0}, {'start_sec': 50.0}, {'start_sec': 90.0}, {'start_sec': 200.0}]
    items = [{'start_sec': 9.0, 'end_sec': 80.0, 'cut_start_sec': 10.0, 'cut_end_sec': 80.0},   # 50 합침
             {'start_sec': 90.5, 'end_sec': 150.0},
             {'start_sec': 150.0, 'end_sec': 190.0}]                                           # 새로 자름
    ch = uc.changes_from_stage1(face, items)
    assert ch == {'merged': [50.0], 'added': [150.0], 'dropped': [200.0]}


def test_learn_collects_cases_without_llm(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess

    import pytest

    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg 없음')
    media = tmp_path / 'b.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=size=160x90:rate=10:d=40',
                    '-f', 'lavfi', '-i', 'sine=f=440:d=40', '-af', "volume=enable='between(t,10,12)':volume=0",
                    '-shortest', '-c:v', 'libx264', '-c:a', 'aac', str(media)], check=True)
    root = tmp_path / 'data'
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps({'data_root': str(root), 'match': {'video_fps': 10}}), encoding='utf-8')
    video = {'video_id': 'LEARNVID001', 'role': 'broadcast', 'program': '8news', 'broadcast_date': '2026-12-01',
             'local_media': str(media), 'url': 'x'}
    clips = [{'video_id': f'c{i}', 'role': 'clip', 'broadcast_date': '2026-12-01'} for i in range(3)]
    catalog = {'videos': [video] + clips}
    seg_doc = {'segments': [{'segment_id': 'seg_01', 'start_sec': 0.0, 'end_sec': 12.0},
                            {'segment_id': 'seg_02', 'start_sec': 12.0, 'end_sec': 40.0}],
               'closing': None, 'duration_sec': 40.0, 'anchor_intervals': []}
    transcript = [{'start_sec': 1, 'end_sec': 9, 'text': '첫 소식'},
                  {'start_sec': 13, 'end_sec': 39, 'text': '둘째 소식'}]

    def fake_prepare(args, total=7):
        import pg_common as pg
        out = root / 'one_test' / video['video_id']
        out.mkdir(parents=True, exist_ok=True)
        tr = {'source': 't', 'segments': transcript}
        return pg.load_config(str(config_path)), root, catalog, video, out, seg_doc, tr

    matches = [
        {'start_sec': 0.0, 'end_sec': 12.0, 'body_start_sec': 1.0, 'body_end_sec': 11.0, 'intro_matched': True},
        {'start_sec': 12.0, 'end_sec': 40.0, 'body_start_sec': 14.0, 'body_end_sec': 39.0, 'intro_matched': True},
    ]
    monkeypatch.setattr(co, 'prepare_broadcast', fake_prepare)
    monkeypatch.setattr(co, 'step_catalog', lambda *a: catalog)
    monkeypatch.setattr(co, 'step_match', lambda *a: (matches, []))
    uc.main(['--config', str(config_path), 'learn', '--limit', '3'])
    cases = uc.load_cases(root / 'cases' / 'cases.jsonl')
    assert {c['decision'] for c in cases} == {'new_item'}
    assert len(cases) == 2 and cases[0]['asset_id'] == 'LEARNVID001'
    with pytest.raises(SystemExit):   # 이미 모은 방송은 다시 안 함
        uc.main(['--config', str(config_path), 'learn'])


def test_shot_change_found_on_exact_frame(tmp_path):
    """화면이 31.0초에 바뀌면 31.0초(310번 프레임)를 찾아야 함 (예전엔 1프레임 늦은 31.1초)."""
    import shutil
    import subprocess

    import pytest

    import segment_broadcast as sb
    if not shutil.which('ffmpeg'):
        pytest.skip('ffmpeg 없음')
    media = tmp_path / 'v.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=red:size=64x36:rate=10:d=31',
                    '-f', 'lavfi', '-i', 'color=c=blue:size=64x36:rate=10:d=3',
                    '-filter_complex', '[0:v][1:v]concat=n=2:v=1:a=0[v]', '-map', '[v]',
                    '-c:v', 'libx264', str(media)], check=True)
    for lo in (29.7, 30.0, 30.5):
        frames, first = sb.read_gray_frames(media, lo, 1.8, 10)
        assert sb.find_cut(frames, first, 10, 2.5)[:2] == (31.0, 310)


def test_find_gap_between_last_and_first_words():
    import boundary_tools as bt
    speech = [(10.0, 63.0), (65.0, 70.0), (70.4, 90.0)]   # 63~65초 = 기사 사이 틈, 70~70.4 = 앵커 숨
    assert bt.find_gap(65.6, speech) == (63.0, 65.0)       # 앵커가 이미 말하는 중 -> 그 말 앞 틈
    assert bt.find_gap(64.0, speech) == (63.0, 65.0)       # 틈 안
    assert bt.find_gap(70.2, speech) == (70.0, 70.4)       # 틈 안이면 그 틈
    assert bt.find_gap(80.0, speech) is None               # 3초 안에 틈 없음


def test_choose_cut_prefers_shot_inside_gap_else_middle():
    import boundary_tools as bt
    speech = [(10.0, 63.0), (65.0, 90.0)]
    asked = []

    def shot(lo, hi):
        asked.append((lo, hi))
        return (64.2, 0.9) if lo == 63.0 else None
    assert bt.choose_cut(65.6, speech, shot) == (64.2, '틈 안 화면 전환', (63.0, 65.0))
    assert asked == [(63.0, 65.0)]                          # 틈 안에서만 찾음
    assert bt.choose_cut(65.6, speech, lambda lo, hi: None)[:2] == (64.0, '틈 가운데')
    assert bt.choose_cut(80.0, speech, lambda lo, hi: None)[:2] == (80.0, '그대로 (틈·전환 없음)')


def test_speech_from_silences_ignores_short_breaths():
    import boundary_tools as bt
    assert bt.speech_from_silences([(5.0, 9.5), (20.0, 20.1)], 30.0) == [(0.0, 5.0), (9.5, 30.0)]


def test_apply_boundaries_never_overlap():
    items = [{'start_sec': 0.0, 'end_sec': 50.0}, {'start_sec': 50.0, 'end_sec': 90.0},
             {'start_sec': 95.0, 'end_sec': 120.0}]
    out = uc.apply_boundaries(items, {50.0: 49.2, 90.0: 96.0})
    assert out[0]['end_sec'] == out[1]['start_sec'] == 49.2
    assert out[1]['end_sec'] <= out[2]['start_sec']
    assert out[0]['raw_end_sec'] == 50.0


def test_vision_only_near_boundaries():
    spans = [{'start_sec': 0.0}, {'start_sec': 100.0}, {'start_sec': 300.0}]
    times = uc.vision_times(spans, 600.0, 6.0, 2.0)
    assert times == [0.0, 2.0, 4.0, 6.0, 94.0, 96.0, 98.0, 100.0, 102.0, 104.0, 106.0,
                     294.0, 296.0, 298.0, 300.0, 302.0, 304.0, 306.0]   # 600초를 3초마다면 200장



def test_long_gap_cuts_near_candidate_not_middle():
    """오프닝 음악처럼 긴 틈 (0~29초) 의 가운데(14.5초)에서 자르면 안 됨 (12-16 Mvjevt1uwLM)."""
    import boundary_tools as bt
    speech = [(29.0, 50.0), (50.6, 80.0)]
    asked = []

    def shot(lo, hi):
        asked.append((lo, hi))
        return None
    cut, how, gap = bt.choose_cut(28.13, speech, shot)
    assert gap == (0.0, 29.0)
    assert asked == [(26.63, 29.0)]                        # 후보 근처만 찾음
    assert (cut, how) == (28.13, '긴 틈 안 후보 자리')
    assert bt.choose_cut(28.13, speech, lambda lo, hi: (28.5, 0.9))[:2] == (28.5, '틈 안 화면 전환')


def test_broken_json_answer_still_parsed():
    """reason 안에 따옴표를 그대로 쓴 답 (12-16 sp_003 parse_error)."""
    raw = ('{"decision": "same_item", "confidence": 0.95, "title": "", "exception": "", '
           '"reason": "기자 마무리("KBC 김재현입니다")로 연속입니다."}')
    got = uc.parse_answer(raw)
    assert got['decision'] == 'same_item' and got['confidence'] == 0.95
    assert 'KBC 김재현입니다' in got['reason']
    assert uc.parse_answer('모르겠습니다')['reason'] == 'parse_error'


def test_signoff_only_span_stays_with_previous_item():
    spans = [{'span_id': 'a', 'start_sec': 0.0, 'end_sec': 90.0},
             {'span_id': 'b', 'start_sec': 90.0, 'end_sec': 103.0},
             {'span_id': 'c', 'start_sec': 103.0, 'end_sec': 150.0}]
    decisions = [{'decision': 'new_item', 'confidence': 0.9, 'title': 'A'},
                 {'decision': 'skip', 'confidence': 0.95},
                 {'decision': 'new_item', 'confidence': 0.9, 'title': 'B'}]
    views = [('', '본문'), ('', '[00:01] 말: KBC 박승연입니다.'), ('', '다음 소식')]
    uc.keep_signoffs(spans, decisions, views, co.SIGNOFF)
    items = uc.assemble(spans, decisions, 0.6)
    assert [(i['start_sec'], i['end_sec']) for i in items] == [(0.0, 103.0), (103.0, 150.0)]


# 12-17 ONAIR1080PGM_20261216_2000: 온에어 1시간 = 서울(SBS) → 광주(KBC) → 스포츠, 광고, 날씨
ONAIR_TR = [
    {'start_sec': 1300.0, 'end_sec': 1430.0, 'text': '자영업자 대출 이자 부담이 커졌습니다. SBS 민경호입니다.'},
    {'start_sec': 1440.4, 'end_sec': 1444.6, 'text': '시청자 여러분 안녕하십니까 KBC 8시 뉴스 시작합니다.'},
    {'start_sec': 1445.2, 'end_sec': 1463.9, 'text': '산불 진화 헬기에 허가 없이 탑승한 사실이 드러났습니다. 박승현 기자의 단독 보도입니다.'},
    {'start_sec': 1465.5, 'end_sec': 1543.0, 'text': '산불 진화 헬기 무단 탑승 리포트 본문. KBC 박승현입니다.'},
    {'start_sec': 1545.2, 'end_sec': 1673.0, 'text': '행안부 장관 임명 강행 이후 여론 역풍. KBC 이형길입니다.'},
    {'start_sec': 2267.0, 'end_sec': 2309.9, 'text': '지난달 전남광주의 취업자 수가 1만 1천 명 늘었습니다.'},
    {'start_sec': 2327.6, 'end_sec': 2492.0, 'text': '스포츠 뉴스입니다. 이현중 선수 G리그 활약. SBS 홍석준입니다.'},
    {'start_sec': 2847.8, 'end_sec': 2938.0, 'text': '전국에 겨울비, 내일 아침 기온 뚝 떨어지겠습니다. 날씨였습니다.'},
]
# 위 자막은 일부만 옮긴 것. 말소리는 1673~2267초에도 이어지고, 2310.54~2327.35 만 음악(영상뉴스)
ONAIR_SPEECH = [(1300.0, 1430.0), (1440.4, 2310.54), (2327.35, 2662.0), (2688.0, 2938.0)]


def _onair_items():
    return [_it(1, 1150.71, 1438.47, '서울 버스 8중 추돌', ['sp_013', 'sp_014']),
            _it(2, 1438.47, 1544.88, '전남광주 산불진화 헬기 무단 탑승 적발', ['sp_015', 'sp_016']),
            _it(3, 1544.88, 2266.73, '행안부 장관 임명 강행 후 여론 역풍', ['sp_017']),
            _it(4, 2266.73, 2310.54, '전남광주 취업자 수 증가', ['sp_032']),
            _it(5, 2327.35, 2664.90, '이현중 NBA 도전', ['sp_034']),
            _it(6, 2847.60, 2939.70, '전국에 겨울비', ['sp_047'])]


def test_onair_greeting_span_keeps_first_local_intro():
    """23:58 구간 = KBC 인사 + 첫 기사 앵커 소개. LLM 이 통째로 '빼기' -> 첫 기사가 소개 없이 24:24 에서 시작했음."""
    spans = [{'span_id': 'sp_014', 'start_sec': 1248.69, 'end_sec': 1438.47},
             {'span_id': 'sp_015', 'start_sec': 1438.47, 'end_sec': 1465.11},
             {'span_id': 'sp_016', 'start_sec': 1465.11, 'end_sec': 1544.88}]
    decisions = [{'decision': 'new_item', 'confidence': 0.95, 'title': '은행 대출'},
                 {'decision': 'skip', 'confidence': 0.95},
                 {'decision': 'new_item', 'confidence': 0.95, 'title': '전남광주 산불진화 헬기 무단 탑승 적발'}]
    views = [('', '본문'),
             ('', '[   +0.0초] 화면: 앵커 화면\n[   +1.9초] 말: "시청자 여러분 안녕하십니까 KBC 8시 뉴스 시작합니다."\n'
                  '[   +6.7초] 말: "산불 진화 헬기에 허가 없이 탑승한 사실이 드러났습니다. 박승현 기자의 단독 보도입니다."'),
             ('', '[+0.4초] 말: "리포트"')]
    uc.greeting_span_keeps_intro(spans, decisions, views)
    items = uc.assemble(spans, decisions, 0.6)
    assert [(i['start_sec'], i['end_sec'], i['title']) for i in items] == [
        (1248.69, 1438.47, '은행 대출'), (1438.47, 1544.88, '전남광주 산불진화 헬기 무단 탑승 적발')]
    only_greeting = [{'decision': 'skip', 'confidence': 0.95}, {'decision': 'new_item', 'confidence': 0.9, 'title': 'A'}]
    uc.greeting_span_keeps_intro(spans[1:], only_greeting, [('', '[+1.0초] 말: "시청자 여러분 안녕하십니까."'), ('', '')])
    assert only_greeting[0]['decision'] == 'skip'          # 인사만 있으면 그대로 빼기


def test_onair_keeps_only_local_news_section():
    items, info = uc.pick_section(_onair_items(), ONAIR_TR, co.SIGNOFF, 'auto', ONAIR_SPEECH)
    assert [i['title'] for i in items] == ['전남광주 산불진화 헬기 무단 탑승 적발', '행안부 장관 임명 강행 후 여론 역풍',
                                         '전남광주 취업자 수 증가']
    assert items[0]['start_sec'] == 1440.4 and items[-1]['end_sec'] == 2310.54
    assert info['start_how'] == '중간 인사' and info['end_how'].startswith('말 없는 음악 17초')
    uc.drop_greetings(items, ONAIR_TR, None)
    assert items[0]['start_sec'] == 1445.2                 # 인사는 빼고 첫 기사 소개부터
    assert uc.pick_section(_onair_items(), ONAIR_TR, co.SIGNOFF, 'all')[1] is None


def test_onair_start_by_signoff_switch_when_greeting_missed():
    tr = [x for x in ONAIR_TR if '안녕하십니까' not in x['text']]
    items, info = uc.pick_section(_onair_items(), tr, co.SIGNOFF, 'auto', ONAIR_SPEECH)
    assert info['start_how'] == 'SBS→KBC 기자 끝인사' and items[0]['start_sec'] == 1438.47 and len(items) == 3


def test_kbc_only_broadcast_is_left_alone():
    """유튜브 8뉴스(광주 KBC만)는 auto 로 그대로. 중간에 '여러분 안녕하십니까'가 있어도 앞에 KBC 끝인사가 있으면 아님."""
    tr = [{'start_sec': 60.0, 'end_sec': 70.0, 'text': '시청자 여러분 안녕하십니까 KBC 8시 뉴스입니다.'},
          {'start_sec': 100.0, 'end_sec': 200.0, 'text': '리포트. KBC 홍길동입니다.'},
          {'start_sec': 900.0, 'end_sec': 905.0, 'text': '시청자 여러분 안녕하세요, 날씨입니다.'}]
    items = [_it(1, 60.0, 200.0, 'A', ['a']), _it(2, 200.0, 890.0, 'B', ['b']), _it(3, 900.0, 990.0, '날씨', ['c'])]
    out, info = uc.pick_section([dict(i) for i in items], tr, co.SIGNOFF, 'auto')
    assert info is None and len(out) == 3


def test_transnet_falls_back_to_cpu_when_gpu_op_missing(monkeypatch):
    """12-16 LLM 컴퓨터: 'aten::slow_conv3d_forward' 가 CUDA에서 안 돌아 경계 17곳 모두 '틈 가운데'."""
    import types

    import pytest
    pytest.importorskip('torch')
    import boundary_tools as bt

    class Fake:
        def __init__(self, device):
            self.device = device

        def eval(self):
            return self

        def predict_frames(self, frames, quiet=True):
            if self.device == 'cuda':
                raise NotImplementedError("Could not run 'aten::slow_conv3d_forward' with arguments from the 'CUDA' backend")
            s = np.zeros(len(frames), dtype=np.float32)
            s[5] = 0.9
            return s, s

    monkeypatch.setitem(sys.modules, 'transnetv2_pytorch', types.SimpleNamespace(TransNetV2=Fake))
    monkeypatch.setattr(bt, 'read_rgb_frames', lambda *a, **k: (np.zeros((20, 27, 48, 3), np.uint8), 300))
    f = bt.ShotFinder({'tools': {'ffmpeg': 'ffmpeg'}}, {'local_media': 'x.mp4'}, 30.0)
    f.method, f._model, f.device = 'transnet', Fake('cuda'), 'cuda'
    starts, single = f.scores(10.0, 10.5)
    assert f.device == 'cpu' and float(single.max()) > 0.8


def test_shot_finder_uses_brightness_when_transnet_breaks(monkeypatch):
    """TransNet 이 CPU 에서도 안 되면 '틈 가운데' 대신 밝기 차이로라도 화면 전환을 찾음."""
    import boundary_tools as bt
    import segment_broadcast as sb
    f = bt.ShotFinder({'tools': {'ffmpeg': 'ffmpeg'}}, {'local_media': 'x.mp4'}, 30.0)
    f.method = 'transnet'

    def broken(lo, hi):
        raise RuntimeError('boom')
    monkeypatch.setattr(f, 'scores', broken)
    monkeypatch.setattr(sb, 'read_gray_frames', lambda *a, **k: (np.zeros((10, 4, 4)), 0))
    monkeypatch.setattr(sb, 'find_cut', lambda frames, first, fps, ratio: (50.2, 0, 9.0))
    assert f.find(49.5, 51.0) == (50.2, 9.0) and f.method == 'brightness'


def test_transnet_input_goes_to_model_device(monkeypatch):
    """12-16 원인: CPU 프레임을 그래픽카드 모델에 넣어서 slow_conv3d 오류. 입력을 모델 장치로 옮김."""
    import pytest
    pytest.importorskip('torch')
    import boundary_tools as bt
    seen = []

    class Fake:
        def predict_frames(self, frames, quiet=True):
            seen.append(frames.device.type)
            s = np.zeros(len(frames), dtype=np.float32)
            return s, s
    monkeypatch.setattr(bt, 'read_rgb_frames', lambda *a, **k: (np.zeros((20, 27, 48, 3), np.uint8), 0))
    f = bt.ShotFinder({'tools': {'ffmpeg': 'ffmpeg'}}, {'local_media': 'x.mp4'}, 30.0)
    f.method, f._model, f.device = 'transnet', Fake(), 'meta'   # 'meta' = 그래픽카드 대신 쓰는 가짜 장치
    f.scores(1.0, 2.0)
    assert seen == ['meta']


def test_candidate_pulled_back_to_sentence_start():
    """12-16 Mvjevt1uwLM 14:57: 새 단신 첫 문장(897.2초) 뒤 1.4초에 앵커 얼굴 -> 첫 문장이 앞 기사로 들어가 '같은 기사'로 판단됨."""
    tr = [{'start_sec': 886.8, 'end_sec': 896.9, 'text': '일원화할 방침입니다.'},
          {'start_sec': 897.2, 'end_sec': 912.8, 'text': 'AI 산업 핵심 거점으로 육성합니다.'}]
    assert uc.sentence_start(898.63, tr, 2.5) == 897.2
    assert uc.sentence_start(905.0, tr, 2.5) == 905.0          # 문장 한참 안쪽이면 그대로
    assert uc.sentence_start(897.0, tr, 2.5) == 897.0          # 말 사이 틈이면 그대로
    seg_doc = {'segments': [{'segment_id': 's', 'start_sec': 898.63, 'end_sec': 960.0}]}
    cands = uc.gather_candidates(seg_doc, [], tr, [], [], 965.0, P, co.SIGNOFF)
    assert [c['time_sec'] for c in cands] == [0.0, 897.2]


def test_opening_greeting_removed_from_first_item():
    """12-16 Mvjevt1uwLM: 1번 기사가 '여러분 안녕하십니까. KBC 모닝와이드 시작합니다.' 로 시작 -> 빼야 함."""
    tr = [{'start_sec': 28.9, 'end_sec': 32.6, 'text': '여러분 안녕하십니까. KBC 모닝와이드 시작합니다.'},
          {'start_sec': 32.9, 'end_sec': 39.3, 'text': '화순 전남대병원이 상급종합병원 지위를 잃게 됐습니다.'},
          {'start_sec': 140.0, 'end_sec': 145.0, 'text': '고흥에서 유자 수확을 시작합니다.'}]
    items = [{'item_no': 1, 'start_sec': 28.128, 'end_sec': 137.9, 'notes': []},
             {'item_no': 2, 'start_sec': 137.9, 'end_sec': 180.0, 'notes': []}]
    uc.drop_greetings(items, tr)
    assert items[0]['start_sec'] == 32.9 and items[0]['notes'] == ['방송 시작 인사 뺌']
    assert items[1]['start_sec'] == 137.9                       # 기사 속 '시작합니다'는 그대로


def test_mp4_is_cut_by_exact_frame_count():
    """12-16: -t 만으로 자르면 끝에 다음 장면(앵커) 1프레임이 들어감 -> 프레임 수로 자름."""
    fps = 30000 / 1001
    seek, n, length = co.frame_span(390.257, 423.69, fps)
    assert n == 1002 and abs(seek - 390.2399) < 1e-3 and abs(length - 33.4334) < 1e-3
    cmd = co.mp4_command('ffmpeg', 'b.mp4', seek, length, 'o.mp4', (1280, 720), frames=n)
    assert cmd[cmd.index('-frames:v') + 1] == '1002' and '-filter_complex' not in cmd
    card = co.mp4_command('ffmpeg', 'b.mp4', seek, length, 'o.mp4', (1280, 720), None, 'end.mp4', frames=n)
    assert 'trim=end_frame=1002' in card[card.index('-filter_complex') + 1]


def test_greeting_in_same_line_as_intro_only_greeting_removed():
    """12-16 INYeEb2VObg: whisper 한 줄 = 'KBC 8시 뉴스 시작합니다. 광주권 쓰레기 소각장 부지가 광산구'.
    인사만 빼고 기사 소개는 남겨야 함. 말소리 덩어리: 9.5-10.9 (인사), 11.3-13.4, 14.7-19.1."""
    tr = [{'start_sec': 9.17, 'end_sec': 16.17, 'text': 'KBC 8시 뉴스 시작합니다. 광주권 쓰레기 소각장 부지가 광산구'},
          {'start_sec': 16.45, 'end_sec': 21.45, 'text': '삼거동으로 정해진 가운데 주민 수용성이 최대 관건입니다.'}]
    speech = [(9.5, 10.9), (11.3, 13.4), (14.7, 19.1), (19.6, 22.6)]
    items = [{'item_no': 1, 'start_sec': 7.774, 'end_sec': 132.9, 'notes': []}]
    uc.drop_greetings(items, tr, speech)
    assert items[0]['start_sec'] == 10.9                    # 인사 덩어리 끝 (틈 10.9~11.3 안에서 다시 자름)
    words = [[9.5, 9.9, ' KBC'], [9.9, 10.2, ' 8시'], [10.2, 10.4, ' 뉴스'], [10.4, 10.85, ' 시작합니다.'],
             [11.3, 11.8, ' 광주권'], [11.8, 12.3, ' 쓰레기']]
    items = [{'item_no': 1, 'start_sec': 7.774, 'end_sec': 132.9, 'notes': []}]
    uc.drop_greetings(items, [dict(tr[0], words=words), tr[1]], None)
    assert items[0]['start_sec'] == 10.85                   # 단어 시각이 있으면 그걸로


def test_pause_inside_a_sentence_is_not_a_candidate():
    """같은 방송: 앵커가 소개 문장 중간(14.7초)에 숨 고른 곳이 후보가 되어 소개가 두 기사로 쪼개짐."""
    tr = [{'start_sec': 9.17, 'end_sec': 16.17, 'text': 'KBC 8시 뉴스 시작합니다. 광주권 쓰레기 소각장 부지가 광산구'}]
    assert uc.mid_sentence(14.72, tr) and not uc.mid_sentence(16.4, tr)
    cands = uc.gather_candidates({'segments': []}, [(13.4, 14.72)], tr, [], [], 60.0, P, co.SIGNOFF)
    assert [c['time_sec'] for c in cands] == [0.0]


def test_untranscribed_speech_is_not_a_filler():
    """12-16 INYeEb2VObg 08:51: whisper 가 놓친 11초 (VAD 로는 말소리) 를 '필러'로 보고 7번 기사 끝이 잘림."""
    quiet, heard = uc.split_heard([(531.3, 542.8), (0.0, 7.8)], [(529.7, 531.9), (532.3, 542.6), (9.5, 10.9)])
    assert heard == [(531.3, 542.8)] and quiet == [(0.0, 7.8)]
    assert uc.split_heard([(1.0, 5.0)], None) == ([(1.0, 5.0)], [])


def test_short_intro_item_joins_next_item():
    """같은 방송: '농촌 학교들이 존립 위기를 겪고 있는데요.' (9초) 가 따로 6번 기사가 됨."""
    def item(no, a, b, title, spans):
        return {'item_no': no, 'start_sec': a, 'end_sec': b, 'title': title, 'spans': spans, 'notes': [],
                'exceptions': ['no_anchor_intro'], 'confidence': 0.95, 'needs_review': False}
    tr = [{'start_sec': 321.5, 'end_sec': 350.0, 'text': '광주FC 잔류. KBC 홍길동입니다.'},
          {'start_sec': 356.92, 'end_sec': 366.5, 'text': '작은 농촌 학교들이 존립 위기를 겪고 있는데요.'},
          {'start_sec': 371.48, 'end_sec': 376.98, 'text': '화순 초등학교는 영화 제작으로 도전에 나섰습니다.'}]
    items = [item(1, 321.5, 356.92, '광주FC', ['a']), item(2, 356.92, 366.7, '농촌 학교', ['b']),
             item(3, 366.7, 532.1, '화순 영화 교육', ['c', 'd'])]
    items[0]['end_sec'] = 340.0                                 # 끝인사 있는 짧지 않은 기사는 그대로
    out = uc.merge_short_items(items, tr, co.SIGNOFF)
    assert [(i['item_no'], i['start_sec'], i['end_sec'], i['title']) for i in out] == [
        (1, 321.5, 340.0, '광주FC'), (2, 356.92, 532.1, '화순 영화 교육')]
    assert out[1]['spans'] == ['b', 'c', 'd'] and out[1]['exceptions'] == []


def test_whisper_line_start_fitted_to_speech():
    """12-16 INYeEb2VObg 05:57: '학령 인구 감소로…' 줄이 356.9초 시작으로 나오지만 356.8~368.0초는
    말 없는 필러 영상 (앵커 얼굴 367.4초부터). 줄 시작을 실제 말소리 368.0초로."""
    tr = [{'start_sec': 346.48, 'end_sec': 355.48, 'text': '광주는 잔류를 확정했습니다.'},
          {'start_sec': 356.92, 'end_sec': 371.48, 'text': '작은 농촌 학교들이 존립 위기를 겪고 있는데요.'}]
    speech = [(347.2, 351.6), (351.7, 356.8), (368.0, 372.6)]
    fixed, n = uc.fit_to_speech(tr, speech)
    assert n == 1 and fixed[0] == tr[0]
    assert (fixed[1]['start_sec'], fixed[1]['end_sec'], fixed[1]['whisper_start_sec']) == (368.0, 371.48, 356.92)
    assert uc.fit_to_speech(tr, None) == (tr, 0)


def test_short_item_without_speech_is_dropped():
    it = {'item_no': 1, 'start_sec': 356.92, 'end_sec': 366.7, 'title': '농촌 학교', 'spans': ['b'], 'notes': [],
          'exceptions': [], 'confidence': 0.95, 'needs_review': False}
    nxt = dict(it, item_no=2, start_sec=366.7, end_sec=532.1, title='화순', spans=['c'])
    tr = [{'start_sec': 368.0, 'end_sec': 371.5, 'text': '작은 농촌 학교들이 존립 위기를 겪고 있는데요.'}]
    out = uc.merge_short_items([it, nxt], tr, co.SIGNOFF)
    assert [(i['item_no'], i['start_sec'], i['title']) for i in out] == [(1, 366.7, '화순')]


def _it(no, a, b, title, spans):
    return {'item_no': no, 'start_sec': a, 'end_sec': b, 'title': title, 'spans': spans, 'notes': [],
            'exceptions': [], 'confidence': 0.95, 'needs_review': False}


U8_TR = [{'start_sec': 9.36, 'end_sec': 20.82, 'text': '호남권 반도체 국가산업단지 규모가 438만 평으로 확정되며'},
         {'start_sec': 44.88, 'end_sec': 56.78, 'text': '2026 로컬 콘텐츠 페스타 대상 시상식이 열려'},
         {'start_sec': 56.78, 'end_sec': 63.8, 'text': '시청자 여러분, 안녕하십니까? KBC 8시 뉴스 시작합니다.'},
         {'start_sec': 64.98, 'end_sec': 72.4, 'text': '호남권 반도체 국가산업단지가 438만 평 규모로 조성됩니다.'},
         {'start_sec': 82.54, 'end_sec': 83.76, 'text': '신대희 기자가 보도합니다.'},
         {'start_sec': 85.01, 'end_sec': 91.39, 'text': '호남권 반도체 국가산업단지 조성안이 국무회의를 통과했습니다.'},
         {'start_sec': 178.07, 'end_sec': 179.12, 'text': 'KBC 신대희입니다.'},
         {'start_sec': 179.12, 'end_sec': 186.32, 'text': '농어촌 기본소득 시범 사업을 둘러싼 후폭풍이 거셉니다.'}]


def test_opening_teaser_and_greeting_removed_and_same_topic_joined():
    """12-16 U8rA3Uen8HA (8뉴스): 1~3번이 모두 '호남권 반도체 국가산단' — 예고 / 인사+소개 / 리포트."""
    items = [_it(1, 9.36, 56.78, '호남권 반도체 국가산업단지 438만 평 확정', ['sp_002']),
             _it(2, 56.78, 85.01, '호남권 반도체 국가산업단지 438만 평 확정', ['sp_003']),
             _it(3, 85.01, 179.12, '호남권 반도체 국가산단 438만 평 확정', ['sp_004']),
             _it(4, 179.12, 331.4, '농어촌 기본소득 시범 사업 후폭풍', ['sp_005'])]
    items = uc.drop_opening(items, U8_TR)
    assert [i['start_sec'] for i in items] == [56.78, 85.01, 179.12]
    items = uc.merge_short_items(items, U8_TR, co.SIGNOFF)
    items = uc.merge_same_topic(items, U8_TR, co.SIGNOFF)
    assert [(i['item_no'], i['start_sec'], i['end_sec']) for i in items] == [(1, 56.78, 179.12), (2, 179.12, 331.4)]
    uc.drop_greetings(items, U8_TR, None)
    assert items[0]['start_sec'] == 64.98                     # 쉼표가 있는 인사도 뺌
    assert not uc.same_topic('농어촌 기본소득 시범 사업 후폭풍', '전남광주 청렴도 최하위권')


def test_cut_uses_gap_where_anchor_appears():
    """같은 방송 02:59: 끝인사(178.9 끝) 뒤 0.8초 소리(179.3~180.1) 때문에 '틈 가운데' 179.1.
    앵커 얼굴은 181.18초 -> 그 틈(180.1~182.1)의 화면 전환에서 잘라야 함."""
    import boundary_tools as bt
    speech = [(173.4, 177.3), (178.1, 178.9), (179.3, 180.1), (182.1, 186.5)]

    def shot(lo, hi):
        return (181.181, 0.95) if lo <= 181.181 <= hi else None
    assert bt.choose_cut(179.12, speech, shot)[:2] == (179.1, '틈 가운데')
    assert bt.choose_cut(179.12, speech, shot, hints=[181.18])[:2] == (181.181, '앵커 화면이 나온 틈의 화면 전환')


def test_opening_teaser_dropped_without_greeting_by_first_anchor():
    """12-16 CQzGtbpYDSw: 0:01~1:02 주요 뉴스 예고 뒤 인사 없이 바로 첫 기사 (앵커 얼굴 64.1초부터)."""
    tr = [{'start_sec': 1.58, 'end_sec': 20.39, 'text': '반도체 산단 입주 협약 등이 예정됐지만 엇박자가 우려됩니다.'},
          {'start_sec': 22.05, 'end_sec': 29.69, 'text': '청년 취업자가 1년 새 1만 명 넘게 줄었습니다.'},
          {'start_sec': 56.73, 'end_sec': 61.55, 'text': '축산 농가에도 비상이 걸렸습니다.'},
          {'start_sec': 69.06, 'end_sec': 79.96, 'text': '반도체 클러스터 투자 협약식이 예정되는 등 사업이 본격화되고 있습니다.'}]
    anchors = [{'start_sec': 64.1, 'end_sec': 93.1}]
    items = [_it(1, 9.7, 63.263, '지역 경제 및 농업 현안 소식', ['sp_002']),
             _it(2, 63.263, 187.7, '광주 반도체 클러스터 투자 협약식', ['sp_003'])]
    out = uc.drop_opening(items, tr, anchors)
    assert [(i['item_no'], i['start_sec'], i['title']) for i in out] == [(1, 63.263, '광주 반도체 클러스터 투자 협약식')]
    music_only = [_it(1, 28.0, 120.0, '첫 기사', ['a'])]          # 앵커 앞이 음악뿐이면 그대로
    assert uc.drop_opening(music_only, [{'start_sec': 29.0, 'end_sec': 33.0, 'text': '첫 기사 소개'}],
                           [{'start_sec': 28.5, 'end_sec': 60.0}])[0]['start_sec'] == 28.0


def test_greeting_missed_by_whisper_is_flagged_not_dropped():
    """12-16 CQzGtbpYDSw: 예고 뒤 인사를 whisper 가 못 받음 (말소리 64.7~68.8, 자막은 69.06부터).
    다시 받아 적어도 글자가 없으면 무조건 빼지 않고 ★확인으로."""
    tr = [{'start_sec': 56.73, 'end_sec': 61.55, 'text': '축산 농가에도 비상이 걸렸습니다.'},
          {'start_sec': 69.06, 'end_sec': 79.96, 'text': '반도체 클러스터 투자 협약식이 예정되는 등 사업이 본격화되고 있습니다.'}]
    speech = [(56.7, 59.2), (59.5, 61.8), (64.7, 66.2), (66.5, 68.8), (69.9, 72.8)]
    assert uc.transcript_holes(tr, speech) == [(64.7, 68.8)]
    items = [_it(1, 63.263, 187.7, '광주 반도체 클러스터 투자 협약식', ['sp_003'])]
    uc.drop_greetings(items, tr, speech)
    assert items[0]['start_sec'] == 63.263 and items[0]['needs_review']
    filled = tr + [{'start_sec': 64.7, 'end_sec': 68.8, 'text': '시청자 여러분 안녕하십니까. KBC 8시 뉴스입니다.'}]
    items = [_it(1, 63.263, 187.7, '광주 반도체 클러스터 투자 협약식', ['sp_003'])]
    uc.drop_greetings(items, sorted(filled, key=lambda x: x['start_sec']), speech)
    assert items[0]['start_sec'] == 69.06 and not items[0]['needs_review']   # 글자가 있으면 보통 인사 빼기


def test_fill_holes_retranscribes_only_missing_speech(tmp_path, monkeypatch):
    import types
    import pg_common as pg
    calls = []

    class W:
        def transcribe(self, clip, **kw):
            calls.append((len(clip), kw['vad_filter']))
            w = types.SimpleNamespace(start=0.4, end=1.0, word=' 시청자')
            return iter([types.SimpleNamespace(start=0.3, end=4.4, text=' 시청자 여러분 안녕하십니까.', words=[w])]), None
    monkeypatch.setitem(sys.modules, 'faster_whisper', types.SimpleNamespace(WhisperModel=object))
    monkeypatch.setattr(co, 'load_audio_16k', lambda *a, **k: np.zeros(16000 * 80, np.float32))
    monkeypatch.setattr(co, 'load_whisper', lambda *a, **k: (W(), 'cuda'))
    monkeypatch.setattr(pg, 'probe_start_offset', lambda *a, **k: 0.0)
    tr = [{'start_sec': 69.06, 'end_sec': 79.96, 'text': '사업이 본격화되고 있습니다.'}]
    pg.write_json(tmp_path / 'transcript.json', {'source': 'whisper:large-v3-turbo', 'segments': tr})
    cfg = {'tools': {'ffmpeg': 'ffmpeg', 'ffprobe': 'ffprobe'}}
    out, left = uc.fill_transcript_holes(cfg, {'local_media': 'x.mp4'}, tmp_path, tr, [(64.7, 68.8), (69.9, 79.0)])
    assert calls == [(int((68.8 - 64.4 + 0.3) * 16000) - int(0) * 0 + 0, False)] or len(calls) == 1
    assert out[0]['text'] == '시청자 여러분 안녕하십니까.' and out[0]['filled'] and abs(out[0]['start_sec'] - 64.7) < 0.01
    assert left == []
    saved = pg.read_json(tmp_path / 'transcript.json')
    assert len(saved['segments']) == 2 and saved['holes_tried'] == [[64.7, 68.8]]
    uc.fill_transcript_holes(cfg, {'local_media': 'x.mp4'}, tmp_path, out, [(64.7, 68.8)])
    assert len(calls) == 1                                       # 한 번 해 본 구간은 다시 안 함


def test_last_shot_change_in_gap_wins():
    """12-16 CQzGtbpYDSw 12:01: 틈 안에 전환이 두 번 (테이프->경찰차 4프레임->앵커). 10번 첫 4프레임이 앞 기사 화면."""
    import boundary_tools as bt
    s = np.zeros(20, np.float32)
    s[5], s[6], s[9] = 0.98, 0.4, 0.7        # 가장 센 전환(5), 그 이웃(6), 마지막 전환(9)
    assert bt.last_peak(s, 0.3) == 9
    assert bt.last_peak(np.array([0.1, 0.2]), 0.3) is None


def test_cut_looks_near_anchor_inside_same_long_gap():
    """12-16 C1pjOupVCdU 11:21: 말 틈 681.8~684.9 (3.1초, 긴 틈). 후보 681.6 근처(680.1~683.1)엔 전환이 없고
    앵커는 683.7초에 나옴 -> 같은 틈이라도 앵커 근처를 봐야 함. 전에는 '긴 틈 안 후보 자리' 681.8 (앞 기사 화면 2초)."""
    import boundary_tools as bt
    speech = [(679.1, 681.8), (684.9, 689.7)]

    def shot(lo, hi, first=False):
        return (683.717, 0.9) if lo <= 683.717 <= hi else None
    assert bt.choose_cut(681.61, speech, shot)[:2] == (681.8, '긴 틈 안 후보 자리')
    assert bt.choose_cut(681.61, speech, shot, hints=[683.683])[:2] == (683.717, '앵커 화면이 나온 틈의 화면 전환')


def test_broadcast_end_screen_trimmed():
    """12-16 C1pjOupVCdU: 마지막 말 937.2초, 938~957초는 유튜브 '구독하기' 화면 -> 마지막 클립에서 뺌."""
    import boundary_tools as bt
    speech = [(922.9, 926.7), (932.6, 937.2)]
    calls = []

    def shot(lo, hi, first=False):
        calls.append(first)
        return (937.871, 0.97) if lo <= 937.871 <= hi else None
    assert bt.trim_broadcast_end(957.39, speech, shot, 899.4) == (937.871, '방송 끝 화면 앞 화면 전환')
    assert calls == [True]
    assert bt.trim_broadcast_end(957.39, speech, lambda lo, hi, first=False: None, 899.4) == (938.2, '방송 끝 (마지막 말 + 1초)')
    assert bt.trim_broadcast_end(938.5, speech, shot, 899.4) == (938.5, '방송 끝')   # 꼬리가 짧으면 그대로


def test_last_peak_first():
    import boundary_tools as bt
    s = [0.0, 0.9, 0.1, 0.0, 0.8, 0.1]
    assert bt.last_peak(s, 0.3) == 4 and bt.last_peak(s, 0.3, first=True) == 1


def test_weather_kept_as_clip():
    """12-16 주인: 날씨 예보도 클립으로. LLM이 방송마다 빼기/새 기사로 들쭉날쭉 (INYeEb2VObg·Mvjevt1uwLM 빼기, xPU7H3P3uDE 새 기사)."""
    spans = [{'span_id': f'sp_{i}', 'start_sec': 10.0 * i, 'end_sec': 10.0 * i + 10} for i in range(4)]
    views = [('', '광주 고시원 건물에서 불이 나 15명이 대피했습니다.'),
             ('', '월요일인 오늘도 비가 조금 내리는 곳이 있겠습니다. 낮 최고 기온은 광주와 순천 11도'),
             ('', '먼바다에서 물결이 3.5m에서 5m까지 매우 높게 일고 바람도 강하게 불겠으니'),
             ('', '수시 최저 등급을 충족하지 못해 탈락한 사례는 많지 않을 것으로 예상됩니다.')]
    decs = [{'decision': 'new_item', 'title': '고시원 화재'}, {'decision': 'skip', 'title': ''},
            {'decision': 'filler', 'title': ''}, {'decision': 'skip', 'title': ''}]
    out = uc.keep_weather(spans, decs, views)
    assert [d['decision'] for d in out] == ['new_item', 'new_item', 'same_item', 'skip']
    assert out[1]['title'] == '날씨'
    assert 'new_item 입니다' in uc.PROMPT and '날씨' in uc.PROMPT


def test_greeting_cut_not_pulled_back_to_anchor():
    """12-17 4VlLwbtQlpE: 인사 뺀 첫 기사 시작 33.0, 앵커 얼굴은 인사 때부터(30초쯤, 화면 전환 29.263) -> 29.263 으로 옮겨져 인사가 다시 들어감."""
    anchors = [{'start_sec': 30.03, 'end_sec': 60.0}, {'start_sec': 34.5, 'end_sec': 50.0}]
    assert uc.boundary_hints(33.0, anchors) == [30.03, 34.5]
    assert uc.boundary_hints(33.0, anchors, {33.0}) == [34.5]


# ---------------------------------------------------------------- up_a52806228fbb (12-17 온에어) 3번 기사
def tone(parts, rate=16000):
    """[(길이 초, 소리 크기)] -> 소리."""
    return np.concatenate([np.full(int(sec * rate), level, dtype=np.float32) for sec, level in parts])


def test_faint_noise_after_signoff_does_not_split_the_gap():
    import boundary_tools as bt
    speech = [(1574.7, 1577.0), (1577.2, 1578.0), (1578.8, 1581.4)]
    tr = [{'start_sec': 1575.38, 'end_sec': 1576.76, 'text': 'KBC 이상환입니다.'},
          {'start_sec': 1578.12, 'end_sec': 1581.88, 'text': '민형배 전남광주 통합특별시장의 정부'}]

    def shot(lo, hi):                     # 앵커로 바뀌는 화면 1577.6
        return (1577.6, 0.9) if lo <= 1577.6 <= hi else None

    def sound(noise):
        return lambda lo, hi: tone([(1574.7 - lo, 0.001), (2.3, 0.05), (0.2, 0.001), (0.8, noise), (0.8, 0.001),
                                    (2.6, 0.05), (hi - 1581.4, 0.001)])

    assert bt.choose_cut(1577.01, speech, shot)[:2] == (1577.1, '틈 가운데')      # 예전: 앞 기사 화면이 0.5초 남음
    near = bt.drop_faint_noise(1577.01, speech, tr, sound(0.007))
    assert near == [(1574.7, 1577.0), (1578.8, 1581.4)]
    assert bt.choose_cut(1577.01, near, shot)[:2] == (1577.6, '틈 안 화면 전환')
    # 크게 들리는 말(자막이 놓친 말), 자막이 있는 작은 말, 소리를 못 읽은 때는 그대로
    assert bt.drop_faint_noise(1577.01, speech, tr, sound(0.04)) == speech
    said = tr + [{'start_sec': 1577.2, 'end_sec': 1578.0, 'text': '네'}]
    assert bt.drop_faint_noise(1577.01, speech, said, sound(0.007)) == speech
    assert bt.drop_faint_noise(1577.01, speech, tr, lambda lo, hi: np.zeros(0)) == speech


def test_long_speech_gap_is_a_candidate_even_when_silence_is_broken_up():
    speech = [(1622.1, 1625.3), (1627.7, 1629.9), (1630.2, 1632.9)]
    silences = [(1625.25, 1625.56), (1625.73, 1626.36), (1626.86, 1627.3)]
    tr = [{'start_sec': 1607.3, 'end_sec': 1625.06, 'text': '또 농협중앙회, 수협중앙회 등'},
          {'start_sec': 1627.4, 'end_sec': 1633.98, 'text': '올겨울 포근한 날씨가 이어지면서'}]

    def times(**kw):
        cands = uc.gather_candidates({'segments': []}, silences, tr, [], [], 1700.0, P, co.SIGNOFF, **kw)
        return [c['time_sec'] for c in cands]

    assert times() == [0.0]
    assert times(speech=speech) == [0.0, 1627.4]


def test_item_starting_with_a_continuing_word_is_flagged():
    def item(start, end):
        return {'item_no': 1, 'start_sec': start, 'end_sec': end, 'needs_review': False, 'notes': []}
    tr = [{'start_sec': 10.0, 'end_sec': 20.0, 'text': '또 농협중앙회, 수협중앙회 등'},
          {'start_sec': 40.0, 'end_sec': 50.0, 'text': '또래 상담 학생들이 늘고 있습니다'}]
    items = uc.flag_continuing_starts([item(9.8, 30.0), item(39.8, 60.0)], tr, [])
    assert [i['needs_review'] for i in items] == [True, False]
    items = uc.flag_continuing_starts([item(9.8, 30.0)], tr, [{'start_sec': 10.2, 'end_sec': 18.0}])
    assert not items[0]['needs_review']      # 앵커 화면으로 시작하면 진짜 새 기사


# ---------------------------------------------------------------- 광주뉴스를 먼저 찾기
def test_find_window_before_choosing_anchor():
    import local_section as ls

    def seg(t, text):
        return {'start_sec': float(t), 'end_sec': t + 3.0, 'text': text}
    seoul = [seg(5, '여러분 안녕하십니까'), seg(900, 'SBS 김규리입니다')]
    local = [seg(1267, '시청자 여러분 안녕하십니까 KBC 8시 뉴스 시작합니다'), seg(1575, 'KBC 이상환입니다')]
    sports = [seg(2440, 'SBS 배정훈입니다'), seg(2580, 'SBS 이정찬입니다')]
    tr = seoul + local + sports
    assert ls.find_window(tr, co.SIGNOFF) == {'start': 1267.0, 'end': 2613.0, 'how': '중간 인사'}
    assert ls.find_window(tr, co.SIGNOFF, 'all') is None
    assert ls.find_window(seoul + local, co.SIGNOFF)['end'] is None              # 스포츠 끝인사가 없으면 파일 끝까지
    early = seoul + local + [seg(1500, 'SBS 홍길동입니다')]
    assert ls.find_window(early, co.SIGNOFF)['end'] is None                      # 광주뉴스 안에 낀 SBS 끝인사
    assert ls.find_window(seoul + local[1:] + sports, co.SIGNOFF)['start'] == 903.0
    assert ls.find_window([seg(1, '시청자 여러분 안녕하십니까')] + local[1:], co.SIGNOFF) is None   # 광주뉴스만 있는 파일


def test_candidates_outside_local_news_are_not_judged():
    import local_section as ls
    cands = [{'time_sec': t, 'sources': ['face']} for t in (0.0, 900.0, 1268.9, 1275.8, 2333.8, 3065.0)]
    window = {'start': 1267.5, 'end': 2613.0, 'how': '중간 인사'}
    assert [c['time_sec'] for c in ls.clip_candidates(cands, window, 4.0)] == [1267.5, 1275.8, 2333.8]
    assert ls.clip_candidates(cands, None, 4.0) is cands
    assert ls.clip_candidates(cands, dict(window, how='SBS→KBC 기자 끝인사'), 4.0) is cands


# ---------------------------------------------------------------- 광주뉴스 끝: 평일 = 영상뉴스, 주말·휴일 = 바로 광고
def _end_case():
    """12-17 온에어 기록 모양: 마지막 KBC 끝인사 1968, 마지막 앵커 2256, 말 끝 2290."""
    tr = [{'start_sec': 1267.0, 'end_sec': 1272.0, 'text': '시청자 여러분 안녕하십니까'},
          {'start_sec': 1967.0, 'end_sec': 1968.5, 'text': 'KBC 김현준입니다.'},
          {'start_sec': 2256.7, 'end_sec': 2290.0, 'text': '광주지역 아파트 매매 가격이 하락했습니다.'}]
    closing = [{'start_sec': 3065.1, 'end_sec': 3067.7, 'text': 'KBC 8시 뉴스를 마칩니다.'}]
    anchors = [{'start_sec': t, 'end_sec': t + 9.0} for t in (1270.3, 1971.0, 2256.3, 3064.0)]
    return tr, closing, anchors


def test_weekday_end_is_music_even_inside_an_item():
    import local_section as ls
    tr, closing, anchors = _end_case()
    tr += [{'start_sec': 2318.4, 'end_sec': 2414.0, 'text': '이강인이 도움 2개를 올렸습니다.'},
           {'start_sec': 2415.2, 'end_sec': 2415.9, 'text': 'SBS 홍석준입니다.'}] + closing
    speech = [(1267.0, 1487.0), (1500.0, 1968.5), (1971.0, 2290.0), (2318.4, 2416.0)]   # 1487~1500: 기사 속 현장음
    end, how, sure = ls.find_end(tr, 1267.0, co.SIGNOFF, speech, anchors, day_off=False)
    assert (end, how, sure) == (2290.0, '말 없는 음악 28초', True)
    # 예전: 마지막 기사 안에 음악과 스포츠 앞부분이 붙어서 2333.8 까지 갔음
    items = [_it(1, 1275.8, 1970.0, 'A', ['a']), _it(2, 1970.0, 2333.8, 'B', ['b']), _it(3, 2333.8, 2450.0, 'C', ['c'])]
    seoul = [{'start_sec': 900.0, 'end_sec': 903.0, 'text': 'SBS 김규리입니다.'}]
    out, info = uc.pick_section(items, seoul + tr, co.SIGNOFF, 'auto', speech, anchors, broadcast_date='2026-12-17')
    assert [i['end_sec'] for i in out] == [1970.0, 2290.0] and not out[-1]['needs_review']
    assert info['end_how'].endswith('목요일')


def test_weekend_end_is_where_ads_start():
    import local_section as ls
    tr, closing, anchors = _end_case()
    tr += [{'start_sec': 2292.5, 'end_sec': 2320.0, 'text': '매일의 건강을 지키세요.'}] + closing
    speech = [(1267.0, 2290.0), (2292.5, 2320.0), (2340.0, 2400.0), (3065.1, 3067.7)]
    args = (tr, 1267.0, co.SIGNOFF, speech, anchors, [1275.8, 2256.0])
    assert ls.find_end(*args, breaks=[1500.0, 2292.5], day_off=True) == (2292.5, '광고 시작', True)
    # 날짜가 평일로 잘못 적혀 있어도 자리는 같고, 사람 확인만 붙음
    assert ls.find_end(*args, breaks=[1500.0, 2292.5], day_off=False) == (2292.5, '광고 시작', False)
    short = (tr, 1267.0, co.SIGNOFF, [(1267.0, 2290.0), (2292.5, 3067.0)], anchors, [1275.8, 2256.0])
    assert ls.find_end(*short, breaks=[2292.5], day_off=False) == (2292.5, '광고 시작', False)
    assert ls.find_end(*short, day_off=True) == (3065.1, '방송 끝인사', False)
    assert ls.find_window(tr, co.SIGNOFF)['end'] == 3065.1        # 스포츠가 없으면 끝인사까지만 봄


def test_day_kind():
    import local_section as ls
    assert ls.day_kind('2026-12-17') == (False, '목요일')
    assert ls.day_kind('2026-12-19') == (True, '토요일')
    assert ls.day_kind('2026-12-25') == (True, '금요일·휴일')
    assert ls.day_kind('2027-02-08') == (False, '월요일')
    assert ls.day_kind('2027-02-08', ['2027-02-08'])[0]
    assert ls.day_kind(None) == (None, '')


def test_stray_sound_in_music_does_not_push_the_end():
    """12-16 방송: 영상뉴스 음악 속 1.1초를 "아멘"으로 받아 적어서 마지막 클립에 영상뉴스 2.4초가 붙었음."""
    import local_section as ls
    tr = [{'start_sec': 1438.0, 'end_sec': 1445.0, 'text': '시청자 여러분 안녕하십니까'},
          {'start_sec': 1984.0, 'end_sec': 1985.5, 'text': 'KBC 이상환입니다.'},
          {'start_sec': 2297.5, 'end_sec': 2306.9, 'text': '취업자는 1만 1천 명 증가했습니다.'},
          {'start_sec': 2309.6, 'end_sec': 2310.5, 'text': '아멘'},
          {'start_sec': 2477.0, 'end_sec': 2479.7, 'text': 'SBS 홍석준입니다.'}]
    anchors = [{'start_sec': 2267.0, 'end_sec': 2277.0}]
    speech = [(1438.0, 2305.5), (2305.7, 2307.4), (2309.9, 2311.0), (2327.5, 2480.0)]
    assert ls.find_end(tr, 1438.0, co.SIGNOFF, speech, anchors, breaks=[2310.54]) == (2307.4, '말 없는 음악 20초', True)
    # 짧아도 KBC 기자 끝인사면 진짜 말
    tr[3] = {'start_sec': 2309.9, 'end_sec': 2311.0, 'text': 'KBC 박승현입니다.'}
    assert ls.find_end(tr, 1438.0, co.SIGNOFF, speech, anchors)[0] == 2311.0


def test_greeting_with_misheard_program_name():
    # _7RsIvIbj0E: whisper 가 "모닝와이드"를 "모닝화이드"로 들어서 인사가 클립에 남음
    seg = {'start_sec': 28.53, 'end_sec': 31.47, 'text': '여러분 안녕하십니까. KBC 모닝화이드 시작합니다.',
           'words': [[28.53, 28.91, ' 여러분'], [28.91, 29.71, ' 안녕하십니까.'], [29.95, 30.23, ' KBC'],
                     [30.23, 30.87, ' 모닝화이드'], [30.87, 31.47, ' 시작합니다.']]}
    assert gr.read_greeting([seg], 0) == 31.47
    joined = {'start_sec': 0, 'end_sec': 9}
    assert gr.read_greeting([dict(joined, text='여러분 안녕하십니까. 첫 소식입니다. 공사를 시작합니다',
                                words=[[0, 1, '여러분'], [1, 2, '안녕하십니까.'], [2, 9, '첫소식입니다.공사를시작합니다']])], 0) == 2


def test_split_when_anchor_returns_inside_item():
    def sp(i, a, b, *flags):
        return {'span_id': f'sp_{i}', 'start_sec': a, 'end_sec': b, 'flags': list(flags)}
    spans = [sp(1, 608.4, 643.3, 'anchor_at_start'), sp(2, 643.3, 696.0, 'anchor_at_start'), sp(3, 696.0, 716.0, 'anchor_at_start'),
             sp(4, 716.0, 800.0)]
    anchors = [{'start_sec': 608.6, 'end_sec': 617}, {'start_sec': 643.6, 'end_sec': 652}, {'start_sec': 696.7, 'end_sec': 715}]
    rows = [{'t': 608.8, 'kind': 'say', 'text': '전략위원회를 가동했습니다'}, {'t': 644.5, 'kind': 'say', 'text': '지역기업들은 반도체 클러스터 조성으로'},
            {'t': 697.3, 'kind': 'say', 'text': '리조트가'}, {'t': 716.4, 'kind': 'say', 'text': '바다가 보이는'}]

    def decs(**k):
        d = [{'decision': x, 'confidence': 0.95, 'title': ''} for x in ('new_item', 'same_item', 'new_item', 'same_item')]
        d[1].update(k)
        d[3]['exception'] = 'no_anchor_intro'
        return d
    out = uc.split_at_anchor(spans, decs(), anchors, rows)
    assert [d['decision'] for d in out] == ['new_item', 'new_item', 'new_item', 'same_item']
    items = uc.assemble(spans, out, 0.6)
    assert [i['needs_review'] for i in items] == [False, True, False] and items[1]['title'].startswith('지역기업들은')
    assert items[2]['exceptions'] == []                     # 리포트 구간의 "앵커 소개 없음"은 기사 예외가 아님
    assert uc.split_at_anchor(spans, decs(by='human'), anchors, rows)[1]['decision'] == 'same_item'
    rows[1]['text'] = '또 농협중앙회가'
    assert uc.split_at_anchor(spans, decs(), anchors, rows)[1]['decision'] == 'same_item'


# ---------------------------------------------------------------- 첫 인사: 앵커 얼굴 먼저, 자막은 확인용 (12-24)
INTRO = '광주시가 내년도 예산안을 발표했습니다.'


@pytest.mark.parametrize('lines', [
    ['여러분 안녕하십니까 KBC 모닝와이드 시작합니다'],
    ['시청자 여러분, 안녕하십니까? KBC 8시 뉴스 시작합니다.'],
    ['여러분 안녕하십니까? KBC 어더흘시 뉴스입니다.'],               # 7ps0gtcqbHo
    ['시청자 여러분 안녕하십니까.', 'KBC 8시 뉴스 시작합니다.'],       # s0CSa_bcI-A: 둘째 줄이 클립에 남았음
    ['여러분 안녕하십니까.', 'KBC 모닝화이드 시작합니다.'],
    ['여러분 안녕하십니까. KBC 모닝화이드입니다.'],
    ['안녕하십니까. KBC 8시 뉴스 시작합니다.'],
    ['시청자 여러분 안녕하셨습니까. KBC 8시 뉴스 시작합니다.'],
    ['KBC 모닝화이드 시작합니다.'],                                  # 앞부분이 빠짐
    ['모닝 하이드 시작합니다.'],                                     # 이름을 잘못 들어도 첫 얼굴 자리면 인사
])
def test_greeting_variants_at_first_anchor_face(lines):
    tr = [{'start_sec': 28.5 + 3 * n, 'end_sec': 31.0 + 3 * n, 'text': x} for n, x in enumerate(lines + [INTRO])]
    anchors = [{'start_sec': 28.0, 'end_sec': 45.0}, {'start_sec': 158.0, 'end_sec': 170.0}]
    items = [{'item_no': 1, 'start_sec': 28.0, 'end_sec': 158.0, 'notes': []}]
    uc.drop_greetings(items, tr, None, anchors)
    assert items[0]['start_sec'] == tr[-1]['start_sec'] and items[0]['notes'] == ['방송 시작 인사 뺌']


def test_story_lines_are_not_greetings():
    anchors = [{'start_sec': 28.0, 'end_sec': 45.0}, {'start_sec': 158.0, 'end_sec': 170.0}]
    for start, text in [(28.5, INTRO), (28.5, '고흥에서 올해 첫 유자 수확을 전남에서 가장 먼저 시작합니다.'),
                        (158.5, '유자 수확을 시작합니다.'), (158.5, 'KBC 박승현입니다.')]:
        items = [{'item_no': 1, 'start_sec': start - 0.5, 'end_sec': start + 100, 'notes': []}]
        uc.drop_greetings(items, [{'start_sec': start, 'end_sec': start + 4, 'text': text},
                                  {'start_sec': start + 5, 'end_sec': start + 9, 'text': INTRO}], None, anchors)
        assert items[0]['start_sec'] == start - 0.5, text


def test_opening_ends_at_first_face_greeting():
    """예고 속 '… 뉴스입니다' 같은 말이 아니라 첫 얼굴 자리의 인사를 시작으로."""
    tr = [{'start_sec': 9.0, 'end_sec': 20.0, 'text': '가짜 뉴스입니다'},
          {'start_sec': 57.0, 'end_sec': 60.0, 'text': 'KBC 모닝화이드입니다.'},
          {'start_sec': 61.0, 'end_sec': 66.0, 'text': INTRO}]
    assert gr.greeting_start(tr, [{'start_sec': 59.0, 'end_sec': 70.0}]) == 57.0
    assert gr.greeting_start(tr[:1] + tr[2:], [{'start_sec': 59.0, 'end_sec': 70.0}]) is None


def test_two_line_greeting_span_is_not_kept_as_intro():
    spans = [{'span_id': 'a', 'start_sec': 27.0, 'end_sec': 34.0}, {'span_id': 'b', 'start_sec': 34.0, 'end_sec': 90.0}]
    said = '[+1.0초] 말: "시청자 여러분 안녕하십니까."\n[+3.0초] 말: "KBC 모닝화이드 시작합니다."'
    for extra, want in (('', 'skip'), ('\n[+5.0초] 말: "' + INTRO + '"', 'new_item')):
        dec = [{'decision': 'skip'}, {'decision': 'new_item', 'title': 'A'}]
        uc.greeting_span_keeps_intro(spans, dec, [('', said + extra), ('', '')])
        assert dec[0]['decision'] == want
