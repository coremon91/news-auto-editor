# -*- coding: utf-8 -*-
"""온에어 전체 파일에서 광주(KBC) 뉴스가 어디부터 어디까지인지 자막만으로 먼저 찾습니다.

순서: 자막 -> 광주뉴스 처음·끝 -> 그 안에서만 앵커 얼굴 고르기 -> 그 안에서만 자르기 후보.
서울 뉴스에 오래 나온 손님이 앵커로 뽑히는 일을 막고, LLM 이 볼 곳도 줄어듭니다.
여기서 찾는 끝(find_window)은 넉넉합니다. 정확한 끝은 find_end 가 정하고 understand_cut.pick_section 이 씁니다.

12-23 주인: 광주뉴스 시작은 거의 늘 같지만 끝은 요일·휴일마다 다름. 그래서 시각이나 "영상뉴스 다음 스포츠" 같은
정해진 순서를 믿지 않고, "마지막 광주 기사가 어디인가"를 먼저 찾은 뒤 그다음에 처음 끊기는 곳을 끝으로 봅니다.
- 평일: 영상뉴스(말 없이 음악만)로 이어짐
- 주말·휴일: 영상뉴스 없이 바로 광고(CM)로 이어짐
"""

from __future__ import annotations

import re
from datetime import date

LOCAL_GREETING = re.compile(r'여러분[\s,.]*안녕하(?:십니까|세요)')
OTHER_SIGNOFF = re.compile(r'(?:SBS|sbs|에스비에스)\s*(?:뉴스\s*)?([가-힣]{2,4})\s*(?:기자\s*)?입니다')
SPORTS = re.compile(r'스포츠\s*뉴스')
CLOSING = re.compile(r'뉴스.{0,8}마(?:칩니다|치겠습니다)|시청해\s*주신')
MUSIC_SEC = 12.0       # 말 없이 음악만 이만큼 = 영상뉴스 (기사 속 현장음보다 김)
ANCHOR_MIN_SEC = 4.0   # 이보다 짧은 앵커 얼굴은 비슷한 다른 사람일 수 있음
STRAY_SEC = 1.5        # 음악 속 짧은 소리를 말로 잘못 들은 것 (앞이 STRAY_GAP_SEC 넘게 비고 뒤에 긴 음악)
STRAY_GAP_SEC = 2.0
BEFORE_CLOSING_SEC = 10.0   # 끝인사 하러 나온 앵커를 새 기사로 보지 않게
WEEKDAY_KO = '월화수목금토일'
# 날짜가 늘 같은 공휴일. 설·추석·부처님오신날·대체공휴일은 config 의 understand.holidays 에 "2027-02-08" 처럼 적음
FIXED_HOLIDAYS = {(1, 1), (3, 1), (5, 5), (6, 6), (8, 15), (10, 3), (10, 9), (12, 25)}
GREETING_HOW = '중간 인사'
END_MARGIN_SEC = 30.0
MIN_LENGTH_SEC = 600.0   # 이보다 일찍 나온 SBS 끝인사는 광주뉴스 안에 낀 것일 수 있어서 끝으로 믿지 않음


def local_greeting_start(segs, signoff_re, min_start=180.0):
    """방송 중간의 "여러분 안녕하십니까" 시각. 앞에 KBC 기자 끝인사가 있으면 (앞부분이 서울 뉴스가 아니면) None."""
    for seg in segs:
        if seg['start_sec'] < min_start or 'SBS' in seg['text'].upper():
            continue
        m = LOCAL_GREETING.search(seg['text'])
        if m and m.start() <= 15:
            before = ' '.join(x['text'] for x in segs if x['end_sec'] <= seg['start_sec'] + 0.5)
            return None if signoff_re.search(before) else seg['start_sec']
    return None


def find_window(transcript, signoff_re, mode='auto'):
    """광주뉴스가 들어 있는 범위 {'start', 'end', 'how'}. 광주뉴스만 자르는 게 아니거나 못 찾으면 None.
    end 가 None 이면 파일 끝까지 (SBS 기자 끝인사가 뒤에 없음)."""
    if mode == 'all':
        return None
    segs = sorted(transcript, key=lambda x: x['start_sec'])
    start, how = local_greeting_start(segs, signoff_re), GREETING_HOW
    if start is None:
        # 인사가 자막에 없으면: 첫 KBC 기자 끝인사 앞의 마지막 SBS 기자 끝인사 뒤부터
        first = next((x for x in segs if signoff_re.search(x['text'])), None)
        others = [x['end_sec'] for x in segs if first and x['start_sec'] < first['start_sec']
                  and OTHER_SIGNOFF.search(x['text'])]
        if not others:
            return None
        start, how = others[-1], 'SBS→KBC 기자 끝인사'
    after = [x['end_sec'] for x in segs if x['start_sec'] > start + MIN_LENGTH_SEC and OTHER_SIGNOFF.search(x['text'])]
    close = closing_time(segs, start)
    end = after[-1] + END_MARGIN_SEC if after else close   # 스포츠가 없는 날은 끝인사까지
    return {'start': round(start, 3), 'end': None if end is None else round(end, 3), 'how': how}


def closing_time(segs, start):
    """start 뒤 첫 방송 끝인사 ("KBC 8시 뉴스를 마칩니다") 시각. 없으면 None."""
    return next((x['start_sec'] for x in segs if x['start_sec'] > start + 60.0 and CLOSING.search(x['text'])), None)


def day_kind(broadcast_date, holidays=()):
    """(쉬는 날인가, '목요일' 같은 이름). 날짜를 모르면 (None, '')."""
    try:
        d = date.fromisoformat(str(broadcast_date))
    except ValueError:
        return None, ''
    name = WEEKDAY_KO[d.weekday()] + '요일'
    if d.isoformat() in set(holidays) or (d.month, d.day) in FIXED_HOLIDAYS:
        return True, name + '·휴일'
    return d.weekday() >= 5, name


def find_end(transcript, start, signoff_re, speech=None, anchors=(), item_starts=(), breaks=(), day_off=None,
             music_sec=MUSIC_SEC):
    """광주뉴스 끝 (시각, 찾은 방법, 확실한가). 못 찾으면 (None, '', False).
    1) 마지막 광주 기사 찾기: KBC 기자 끝인사와 KBC 앵커 얼굴이 마지막으로 나온 곳
    2) 그 뒤 처음으로 말 없이 음악만 music_sec 넘게 나오는 곳(평일 영상뉴스)과
       LLM 이 처음 광고·필러라고 한 곳(breaks, 주말·휴일 광고) 중 먼저 나온 곳
    3) 둘 다 없으면 다음 기사 경계나 방송 끝인사 (덜 확실 -> 사람 확인)
    날짜는 어디서 자를지에 쓰지 않습니다. 파일 이름이 올린 날짜일 때가 있어서 (12-16, 12-17 방송이 12-18 로 적힘).
    광고에서 끝났는데 쉬는 날(day_off)이 아니면 사람 확인으로만 남깁니다.
    말소리(speech)가 없으면 자막 시각으로 셉니다."""
    segs = sorted((x for x in transcript if x['start_sec'] >= start), key=lambda x: x['start_sec'])
    close = closing_time(segs, start)
    limit = float('inf') if close is None else close
    last = max((x['end_sec'] for x in segs if x['start_sec'] < limit and signoff_re.search(x['text'])), default=start)
    other = next((x for x in segs if last <= x['start_sec'] < limit
                  and (OTHER_SIGNOFF.search(x['text']) or SPORTS.search(x['text']))), None)
    stop = other['start_sec'] if other else limit
    last = max([last] + [a['start_sec'] for a in anchors
                         if last < a['start_sec'] < stop - BEFORE_CLOSING_SEC and a['end_sec'] - a['start_sec'] >= ANCHOR_MIN_SEC])

    talk = sorted(speech or [(x['start_sec'], x['end_sec']) for x in segs])
    music, prev = None, None
    for i, (a, b) in enumerate(talk):
        if prev is not None and last <= prev < stop:
            after = talk[i + 1][0] if i + 1 < len(talk) else None
            # 예: 12-16 방송 "아멘" 1.1초 (2309.9). 진짜 말은 2307.4 에 끝났고 영상뉴스는 2308.6 부터
            stray = (b - a <= STRAY_SEC and a - prev >= STRAY_GAP_SEC and after is not None
                     and after - b >= music_sec)
            if a - prev >= music_sec or stray:
                music = (prev, (after if stray else a) - prev)
                break
        prev = b if prev is None else max(prev, b)
    ad = next((t for t in sorted(breaks) if last + 1.0 < t < stop), None)
    if music and (ad is None or ad >= music[0] - 3.0):
        return round(music[0], 3), f'말 없는 음악 {music[1]:.0f}초', True
    if ad is not None:
        return round(ad, 3), '광고 시작', bool(day_off)
    cut = next((t for t in sorted(item_starts) if last + 5.0 < t <= (other['end_sec'] if other else limit)), None)
    if cut is not None:
        return round(cut, 3), '마지막 광주 기사 다음 경계', False
    if close is not None:
        return round(close, 3), '방송 끝인사', False
    return None, '', False


def inside(t, window):
    return window is None or (t >= window['start'] and (window['end'] is None or t < window['end']))


def clip_candidates(candidates, window, merge_sec):
    """자르기 후보를 광주뉴스 안으로 줄입니다. 시작은 광주뉴스 인사.
    인사를 못 찾아 대략 잡은 범위면 줄이지 않습니다 (뒤에서 기사 목록으로 처음을 찾아야 해서)."""
    if window is None or window['how'] != GREETING_HOW:
        return candidates
    kept = [c for c in candidates if inside(c['time_sec'], window) and c['time_sec'] >= window['start'] + merge_sec]
    return [{'time_sec': window['start'], 'sources': ['start']}] + kept
