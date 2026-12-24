# -*- coding: utf-8 -*-
# ruff: noqa: E501
"""글자 맞춰 보기 도구: 화면 자막(OCR)·앵커 원고를 음성 글자(STT)와 비교할 때 같이 씁니다.

기계가 읽은 글은 "논란"을 "논관"처럼 받침 하나만 틀리는 일이 많아서, 한글을 자음·모음으로 풀어서 비교합니다.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

_DROP = re.compile(r'[^0-9A-Za-z가-힣%]+')


def norm(text):
    """띄어쓰기·문장부호를 뺀 글자만."""
    return _DROP.sub('', unicodedata.normalize('NFC', str(text or ''))).lower()


def jamo(text):
    """'논란' -> 'ㄴㅗㄴㄹㅏㄴ' (자음·모음으로 풀기)."""
    return unicodedata.normalize('NFD', norm(text))


def coverage(needle, hay, min_run=5):
    """needle 의 자모 가운데 hay 안에서 순서대로 찾은 비율 0~1. min_run 보다 짧게 우연히 겹친 것은 안 셉니다."""
    a, b = jamo(needle), jamo(hay)
    if not a or not b:
        return 0.0
    run = min(min_run, len(a))
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return round(sum(m.size for m in blocks if m.size >= run) / len(a), 3)


def ratio(a, b):
    a, b = jamo(a), jamo(b)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def timed_words(transcript):
    """자막 -> [(시작, 끝, 낱말)]. 낱말 시각이 없으면 줄 길이를 글자 수로 나눠 어림합니다."""
    out = []
    for seg in transcript:
        words = seg.get('words') or []
        if words:
            out += [(float(w[0]), float(w[1]), str(w[2]).strip()) for w in words if str(w[2]).strip()]
            continue
        parts = str(seg.get('text') or '').split()
        total = sum(map(len, parts))
        t = seg['start_sec']
        for p in parts:
            d = (seg['end_sec'] - seg['start_sec']) * len(p) / total
            out.append((t, t + d, p))
            t += d
    return sorted(out, key=lambda w: w[0])


def heard_between(words, start, end):
    return ' '.join(w for a, b, w in words if b > start and a < end)


def word_diffs(want, heard, limit=8, min_ratio=0.5):
    """맞는 글(want)과 들린 글(heard)에서 비슷하지만 다른 낱말 [(들린 말, 맞는 말)]. 예: ('무당', '무단').
    띄어쓰기만 다르거나 아예 다른 말은 뺍니다."""
    a, b = str(want or '').split(), str(heard or '').split()
    na, nb = [norm(x) for x in a], [norm(x) for x in b]
    out = []
    for op, i0, i1, j0, j1 in SequenceMatcher(None, na, nb, autojunk=False).get_opcodes():
        if op != 'replace':
            continue
        # 같은 자리에서 바뀐 낱말끼리, 앞에서부터 가장 비슷한 짝을 찾습니다 (붙여 쓴 낱말은 2개까지 이어서 봄)
        j = j0
        for i in range(i0, i1):
            best = None
            for k in range(j, j1):
                for n in (1, 2):
                    if k + n > j1:
                        continue
                    r = ratio(na[i], ''.join(nb[k:k + n]))
                    if best is None or r > best[0]:
                        best = (r, k, n)
            if best and best[0] >= min_ratio:
                r, k, n = best
                j = k + n
                pair = (' '.join(b[k:k + n]).strip('.,?!'), a[i].strip('.,?!\'"“”‘’'))
                if r < 1.0 and pair not in out and len(norm(pair[1])) >= 2:
                    out.append(pair)
    return out[:limit]
