# -*- coding: utf-8 -*-
# ruff: noqa: E501  (한글 안내 문장은 화면 폭 계산상 길게 잡힘)
"""앵커 원고(프롬프터 .txt)를 방송에서 들린 말과 맞춰 봅니다. 원고는 기사마다 '@@@@@@' 로 나뉘어 있습니다.

알 수 있는 것
  - 원고의 각 기사가 방송 어디에서 나왔는지 → 우리가 자른 기사 시작과 맞는지
  - 음성 글자가 잘못 들은 낱말 (원고는 사람이 쓴 글이라 이름·지명이 정확함)
참고 자료로만 씁니다. 자르는 자리와 음성 글자는 바꾸지 않습니다.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import text_match as tm

SPLIT = re.compile(r'@{4,}')
MIN_CHARS = 15                # 이보다 짧은 조각(번호·표시만 있는 것)은 기사로 안 봄
FOUND = 0.45                  # 원고 글자 중 이만큼 방송 말에서 찾으면 "나왔음"
NEAR_SEC = 6.0                # 원고 시작과 클립 시작이 이만큼 안이면 "맞음"
CSV_FIELDS = ['확인', '번호', '방송 시각', '시각초', '기사', '비슷함', '판정', '음성 글자 → 원고', '원고 앞부분']
VERDICT_KO = {'start': '클립 시작과 맞음', 'inside': '클립 중간에서 시작', 'outside': '클립 밖', 'absent': '방송에서 못 찾음'}


def read_text(path):
    """메모장이 저장하는 여러 글자 방식(UTF-8, 유니코드, 한글 ANSI)을 모두 읽습니다."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        return raw.decode('utf-16')
    for enc in ('utf-8-sig', 'cp949'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    raise ValueError('원고 파일의 글자를 읽지 못했습니다. 메모장에서 "다른 이름으로 저장 → 인코딩 UTF-8"로 저장해 주세요.')


def stories(text):
    """원고 글 -> 기사별 글 목록 (@@@@@@ 로 나눔)."""
    parts = [re.sub(r'[ \t]+', ' ', p.replace('\r\n', '\n').replace('\r', '\n')).strip() for p in SPLIT.split(text)]
    return [p for p in parts if len(tm.norm(p)) >= MIN_CHARS]


def grams(text, n=3):
    return [text[i:i + n] for i in range(len(text) - n + 1)]


def locate(story, words):
    """기사 원고 하나가 방송 어디에서 읽혔는지. {'start_sec', 'end_sec', 'share', 'heard'} 또는 None."""
    want = tm.norm(story)
    hay, at = [], []                      # 방송 말을 한 줄로 잇고 글자마다 낱말 번호를 기억
    for i, (_, _, w) in enumerate(words):
        for ch in tm.norm(w):
            hay.append(ch)
            at.append(i)
    hay = ''.join(hay)
    where = {}
    for i, g in enumerate(grams(hay)):
        where.setdefault(g, []).append(i)
    # 세 글자 조각이 겹치는 자리마다 "원고 처음이 있을 곳"에 한 표 (20글자 칸)
    votes = Counter()
    for i, g in enumerate(grams(want)):
        spots = where.get(g, [])
        if len(spots) <= 20:              # 어디에나 나오는 조각은 도움이 안 됨
            for j in spots:
                votes[(j - i) // 20] += 1
    if not votes:
        return None
    base = max(votes, key=lambda k: votes[k] + votes[k + 1]) * 20
    lo, hi = max(0, base - 40), min(len(hay), base + int(len(want) * 1.2) + 80)
    blocks = [m for m in SequenceMatcher(None, want, hay[lo:hi], autojunk=False).get_matching_blocks() if m.size >= 3]
    if not blocks:
        return None
    first, last = blocks[0], blocks[-1]
    # 첫 낱말을 잘못 들었으면 첫 일치보다 그만큼 앞이 진짜 시작. 원고 머리에 제목·이름표가 있으면 당기지 않음
    lead = first.a if first.a <= 6 else 0
    a = at[max(0, lo + first.b - lead)]
    b = at[lo + last.b + last.size - 1]
    heard = ' '.join(w for _, _, w in words[a:b + 1])
    return {'start_sec': round(words[a][0], 2), 'end_sec': round(words[b][1], 2),
            'share': tm.coverage(story, heard), 'heard': heard}


def match(script, transcript, items):
    """원고 기사마다 방송 위치·클립과의 관계."""
    words = tm.timed_words(transcript)
    rows = []
    for n, story in enumerate(script, 1):
        row = {'no': n, 'story': story, 'start_sec': None, 'share': 0.0, 'item_no': None, 'diffs': [], 'verdict': 'absent'}
        hit = locate(story, words) if words else None
        if hit and hit['share'] >= FOUND:
            t = hit['start_sec']
            near = min(items, key=lambda it: abs(it['start_sec'] - t), default=None)
            inside = next((it for it in items if it['start_sec'] <= t < it['end_sec']), None)
            row.update(start_sec=t, end_sec=hit['end_sec'], share=hit['share'], diffs=tm.word_diffs(story, hit['heard']))
            if near and abs(near['start_sec'] - t) <= NEAR_SEC:
                row.update(verdict='start', item_no=near['item_no'])
            elif inside:
                row.update(verdict='inside', item_no=inside['item_no'])
            else:
                row['verdict'] = 'outside'
        elif hit:
            row['share'] = hit['share']
        rows.append(row)
    return rows


def items_without_script(rows, items):
    have = {r['item_no'] for r in rows if r['verdict'] in ('start', 'inside')}
    return [it['item_no'] for it in items if it['item_no'] not in have]


def diff_text(row):
    return ', '.join(f'{a} → {b}' for a, b in row['diffs'])


def write_csv(path, rows, fmt_time):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            seen = r['start_sec'] is not None
            w.writerow({'확인': '★' if r['verdict'] == 'inside' else '', '번호': r['no'],
                        '방송 시각': fmt_time(r['start_sec']) if seen else '',
                        '시각초': f'{r["start_sec"]:.1f}' if seen else '', '기사': r['item_no'] or '',
                        '비슷함': f'{r["share"]:.0%}', '판정': VERDICT_KO[r['verdict']],
                        '음성 글자 → 원고': diff_text(r), '원고 앞부분': re.sub(r'\s+', ' ', r['story'])[:80]})


def report_lines(rows, items, fmt_time):
    c = Counter(r['verdict'] for r in rows)
    lines = ['', '## 앵커 원고와 비교 (참고)', '',
             f'- 원고 기사 {len(rows)}개: 클립 시작과 맞음 {c["start"]}, 클립 중간에서 시작 {c["inside"]}, '
             f'클립 밖 {c["outside"]}, 방송에서 못 찾음 {c["absent"]}. 전체는 script.csv']
    if c['start'] or c['inside']:
        alone = items_without_script(rows, items)
        if alone:
            lines.append('- 원고가 없는 클립: ' + ', '.join(f'{n}번' for n in alone))
    for r in rows:
        if r['verdict'] == 'inside':
            lines.append(f'- ★ 원고 {r["no"]}번이 {r["item_no"]}번 클립 중간({fmt_time(r["start_sec"])})에서 시작합니다. 두 기사가 붙었는지 봐 주세요.')
    diffs = [r for r in rows if r['diffs']]
    if diffs:
        lines += ['', '| 원고 | 클립 | 음성 글자 → 원고 |', '|---|---|---|']
        lines += [f'| {r["no"]} | {r["item_no"] or ""} | {diff_text(r).replace("|", "/")} |' for r in diffs]
    return lines
