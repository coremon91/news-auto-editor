# -*- coding: utf-8 -*-
"""온에어 전체 파일에서 광주(KBC) 뉴스가 어디부터 어디까지인지 자막만으로 먼저 찾습니다.

순서: 자막 -> 광주뉴스 처음·끝 -> 그 안에서만 앵커 얼굴 고르기 -> 그 안에서만 자르기 후보.
서울 뉴스에 오래 나온 손님이 앵커로 뽑히는 일을 막고, LLM 이 볼 곳도 줄어듭니다.
여기서 찾는 끝은 넉넉합니다 (스포츠의 마지막 SBS 기자 끝인사까지). 정확한 끝은 기사를 묶은 뒤
understand_cut.pick_section 이 정합니다.
"""

from __future__ import annotations

import re

LOCAL_GREETING = re.compile(r'여러분[\s,.]*안녕하(?:십니까|세요)')
OTHER_SIGNOFF = re.compile(r'(?:SBS|sbs|에스비에스)\s*(?:뉴스\s*)?([가-힣]{2,4})\s*(?:기자\s*)?입니다')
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
    return {'start': round(start, 3), 'end': round(after[-1] + END_MARGIN_SEC, 3) if after else None, 'how': how}


def inside(t, window):
    return window is None or (t >= window['start'] and (window['end'] is None or t < window['end']))


def clip_candidates(candidates, window, merge_sec):
    """자르기 후보를 광주뉴스 안으로 줄입니다. 시작은 광주뉴스 인사.
    인사를 못 찾아 대략 잡은 범위면 줄이지 않습니다 (뒤에서 기사 목록으로 처음을 찾아야 해서)."""
    if window is None or window['how'] != GREETING_HOW:
        return candidates
    kept = [c for c in candidates if inside(c['time_sec'], window) and c['time_sec'] >= window['start'] + merge_sec]
    return [{'time_sec': window['start'], 'sources': ['start']}] + kept
