# -*- coding: utf-8 -*-
"""방송 첫 인사("시청자 여러분 안녕하십니까. KBC 8시 뉴스 시작합니다.")가 어디서 어디까지인지 찾습니다.

자막 글자는 방송마다 다르게 적힙니다 (저장된 17편: 두 줄로 나뉨 3, 프로그램 이름 잘못 들음 2, 앞부분 빠짐 1, 아예 없음 1).
앵커 얼굴이 처음 나온 때는 인사가 적힌 16편 모두 인사 시작과 3초 안쪽이었습니다.
그래서 얼굴이 처음 나온 곳을 먼저 보고, 그 자리의 자막은 "인사가 어디서 끝나는지"를 정하는 데 씁니다.
"""

from __future__ import annotations

import re

NEAR_FACE_SEC = 4.0      # 첫 얼굴과 인사 자막 시작의 차이 (저장된 방송에서 가장 큰 값 2.8초)
NEXT_LINE_SEC = 4.0      # 인사 다음 줄은 이 안에 이어짐
MAX_LINES = 3
SHORT_LINE = 20          # 글자 수. 얼굴 자리의 이보다 짧은 "… 시작합니다"는 프로그램 이름을 잘못 들어도 인사로 봄
LEAD_CHARS = 15          # 인사말 앞에 올 수 있는 글자 ("KBC 8시 …", "시청자 …")

_START = r'시작(?:합니다|하겠습니다)'
_PROGRAM = r'(?:KBC|뉴스|[와화]이드)'
HELLO = re.compile(r'안녕하(?:십니까|세요|셨습니까)')
OPENER = re.compile(rf'[\s,.?!]*[^,.?!]{{0,30}}?{_PROGRAM}[^,.?!]{{0,12}}?(?:{_START}|입니다)', re.I)
PROGRAM_START = re.compile(rf'[\s,.?!]*[^,.?!]{{0,12}}?{_PROGRAM}[^,.?!]{{0,12}}?{_START}', re.I)
ANY_START = re.compile(rf'[\s,.?!]*[^,.?!]{{0,20}}?{_START}')


def letters(text):
    return len(re.sub(r'\s', '', text))


def greeting_chars(text, after_hello=False, near_face=False):
    """자막 한 줄의 앞에서부터 몇 글자가 인사인가. 0 = 인사 아님.
    after_hello: 바로 앞 줄이 "안녕하십니까". near_face: 앵커 얼굴이 처음 나온 자리."""
    m = HELLO.search(text)
    if m and m.start() <= LEAD_CHARS:
        tail = OPENER.match(text, m.end()) or ANY_START.match(text, m.end())
        return tail.end() if tail else m.end()
    m = PROGRAM_START.match(text)
    if m is None and (after_hello or near_face):
        m = OPENER.match(text)
        if m is None and letters(text) <= SHORT_LINE:
            m = ANY_START.match(text)
            if m and text[m.end():].strip(' .?!,'):
                m = None
    return m.end() if m else 0


def time_at(seg, chars, speech=None):
    """자막 한 줄에서 앞 chars 글자를 다 말한 시각. 알 수 없으면 None.
    단어 시각(whisper word_timestamps)이 있으면 그걸로, 없으면 말소리 덩어리(Silero VAD)에 글자 수를 나눠 맞춤."""
    text = seg['text']
    if not text[chars:].strip(' .?!,'):
        return seg['end_sec']                        # 줄 전체가 인사
    want = letters(text[:chars])
    if seg.get('words'):
        n = 0
        for _, w1, word in seg['words']:
            n += letters(word)
            if n >= want:
                return w1
        return None
    chunks = [(max(a, seg['start_sec']), min(b, seg['end_sec'])) for a, b in speech or ()
              if b > seg['start_sec'] and a < seg['end_sec']]
    total = sum(b - a for a, b in chunks)
    if len(chunks) < 2 or total <= 0:
        return None
    goal = total * want / letters(text)
    acc, best = 0.0, None
    for a, b in chunks[:-1]:                         # 덩어리 끝(=말 사이 틈) 중 가장 가까운 곳
        acc += b - a
        if best is None or abs(acc - goal) < abs(best[0] - goal):
            best = (acc, b)
    return best[1]


def first_face(anchors):
    return min((a['start_sec'] for a in anchors), default=None)


def is_near_face(seg, face):
    return face is not None and abs(seg['start_sec'] - face) <= NEAR_FACE_SEC


def read_greeting(segs, i, face=None, speech=None):
    """segs[i] 부터 시작하는 인사를 끝까지 읽습니다 (여러 줄이면 이어서).
    돌려줌: 인사 뒤 첫 말이 시작하는 시각. 인사가 아니면 None."""
    after_hello = i > 0 and bool(HELLO.search(segs[i - 1]['text'])) \
        and segs[i]['start_sec'] - segs[i - 1]['end_sec'] <= NEXT_LINE_SEC
    end = None
    for k in range(i, min(i + MAX_LINES, len(segs))):
        seg = segs[k]
        if k > i and seg['start_sec'] - segs[k - 1]['end_sec'] > NEXT_LINE_SEC:
            break
        chars = greeting_chars(seg['text'], after_hello, k == i and is_near_face(seg, face))
        if not chars:
            break
        t = time_at(seg, chars, speech)
        if t is None:
            break
        if t < seg['end_sec'] - 0.05:                # 같은 줄에 기사 소개가 이어짐
            return t
        end = seg['end_sec'] if k + 1 >= len(segs) else segs[k + 1]['start_sec']
        after_hello = bool(HELLO.search(seg['text']))
        if not after_hello:                          # "… 시작합니다"까지 읽음
            break
    return end


def greeting_start(transcript, anchors=(), look=240.0):
    """방송 첫 인사가 시작하는 시각 (인사 자막이 있을 때). 없으면 None.
    1) 앵커 얼굴이 처음 나온 자리의 인사  2) 얼굴과 떨어져 있으면 "안녕하십니까"  3) "… 뉴스 시작합니다" """
    segs = [x for x in sorted(transcript, key=lambda x: x['start_sec']) if x['start_sec'] < look]
    face = first_face(anchors)
    tests = (lambda x: is_near_face(x, face) and greeting_chars(x['text'], near_face=True),
             lambda x: '여러분' in x['text'] and HELLO.search(x['text']) and greeting_chars(x['text']),
             lambda x: PROGRAM_START.match(x['text']))
    for test in tests:
        hit = next((x for x in segs if test(x)), None)
        if hit:
            return hit['start_sec']
    return None
