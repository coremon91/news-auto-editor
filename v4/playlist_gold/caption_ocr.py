# -*- coding: utf-8 -*-
# ruff: noqa: E501  (한글 안내 문장은 화면 폭 계산상 길게 잡힘)
"""화면 자막 읽기(OCR): 인터뷰 자막을 음성 글자(STT)와 비교하는 참고 자료를 만듭니다.

KBC 8뉴스 화면에서 자막이 나오는 자리는 늘 같습니다 (1920x1080 기준).
  - 화면 아래 흰 상자: 큰 한 줄 = 기사 제목 자막, 작은 한두 줄 = 인터뷰·녹취 말 자막 (바로 위에 이름표)
  - 왼쪽 위 하늘색 띠: 지금 나오는 기사의 짧은 제목
그래서 화면 전체가 아니라 이 두 자리만, 광주뉴스 안에서만, 1초에 한 장씩 봅니다.
흰 상자가 없는 장면은 읽지 않습니다 (현장 화면 속 간판·서류 글자가 섞이지 않게).

읽은 글자도 틀릴 수 있어서 음성 글자를 바꾸지는 않습니다. 사람이 볼 곳만 알려 줍니다.
"""

from __future__ import annotations

import csv
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pg_common as pg
import text_match as tm

SCHEMA = 'kbc.captions/1'
WIDTH, HEIGHT = 1920, 1080
BOX = (90, 800, 1700, 1040)       # 아래 자막 자리 (왼쪽, 위, 오른쪽, 아래)
TOPIC = (60, 32, 660, 120)        # 왼쪽 위 기사 제목 띠
WHITE = 235                       # 자막 상자 바탕은 거의 완전한 흰색
STEP_SEC = 1.0
TOPIC_EVERY = 5                   # 왼쪽 위 제목은 오래 떠 있어서 5초에 한 번만
SAME_TEXT = 0.6                   # 이만큼 비슷하면 같은 자막이 계속 떠 있는 것
SLACK_SEC = 4.0                   # 자막은 말보다 조금 먼저·늦게 뜸
SAID, PARTLY = 0.65, 0.4          # 자막 글자 중 음성 글자에서 찾은 비율
IGNORE = re.compile(r'영상취재|영상편집|@|ikbc|^\W*(?:8|9)?\s*NEWS\W*$', re.I)
CSV_FIELDS = ['확인', '시각', '시각초', '기사', '이름', '화면 자막', '음성 글자', '비슷함', '판정']


def available():
    try:
        import easyocr  # noqa: F401
    except Exception:  # noqa: BLE001  (설치가 덜 됐거나 torch 와 안 맞아도 자르기는 계속)
        return False
    return True


class Reader:
    """EasyOCR. 그래픽카드가 있으면 쓰고, 안 되면 CPU 로."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        import torch
        self.gpu = bool(torch.cuda.is_available())
        self.engine = self._load()

    def _load(self):
        import easyocr
        return easyocr.Reader(['ko', 'en'], gpu=self.gpu, verbose=False, model_storage_directory=str(self.folder))

    def read(self, image):
        """[{'text', 'conf', 'box': (x0, y0, x1, y1)}]"""
        try:
            found = self.engine.readtext(image)
        except RuntimeError:              # 그래픽카드 메모리 부족 등
            if not self.gpu:
                raise
            print('  그래픽카드로 자막을 읽지 못해서 CPU 로 바꿉니다 (느려짐).', flush=True)
            self.gpu = False
            self.engine = self._load()
            found = self.engine.readtext(image)
        out = []
        for box, text, conf in found:
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            out.append({'text': text.strip(), 'conf': float(conf),
                        'box': (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))})
        return out


def frames(ffmpeg, media, start, end, step=STEP_SEC):
    """(시각, 화면) 을 step 초마다 하나씩."""
    cmd = [ffmpeg, '-nostdin', '-v', 'error', '-ss', f'{start:.3f}', '-t', f'{end - start:.3f}', '-i', str(media),
           '-an', '-vf', f'fps={1 / step:g}:start_time=0,scale={WIDTH}:{HEIGHT}', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size, k = WIDTH * HEIGHT * 3, 0
    try:
        while True:
            raw = proc.stdout.read(size)
            if len(raw) < size:
                break
            yield round(start + k * step, 3), np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, 3)
            k += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def crop(frame, area):
    x0, y0, x1, y1 = area
    return frame[y0:y1, x0:x1]


def white_mask(box_image):
    return box_image[::4, ::4].min(axis=2) >= WHITE


def has_caption_box(mask):
    """아래 자막 자리의 왼쪽(글이 시작하는 곳)이 대부분 흰색인가. 한 줄짜리는 아랫부분만 흰색."""
    left = mask[:, 19:90]
    rows = left.mean(axis=1) >= 0.45
    return int(rows.sum()) >= 12        # 약 48픽셀 넘는 높이


def sort_lines(found, image):
    """읽은 글자 조각 -> {'kind': 'speech'|'headline', 'text', 'name', 'conf'} 또는 None."""
    lines, names = [], []
    for f in found:
        x0, y0, x1, y1 = f['box']
        text, h = f['text'], y1 - y0
        patch = image[max(0, y0):y1, max(0, x0):x1]
        if not tm.norm(text) or IGNORE.search(text) or patch.size == 0:
            continue
        if x0 < 120 or np.median(patch.max(axis=2)) < 225:   # 왼쪽 "8 NEWS" 표시, 흰 바탕이 아닌 현장 글자
            continue
        if y1 <= 105 and h <= 56:
            if f['conf'] >= 0.3 and x0 < 1100:
                names.append(f)
        elif h >= 50 and y1 >= 110:
            lines.append(f)
    if not lines:
        return None
    # 상자 왼쪽 끝에서 시작하는 줄이 하나는 있어야 자막 (오른쪽에 따로 뜬 글자 제외)
    if min(f['box'][0] for f in lines) > 330:
        return None
    big = [f for f in lines if f['box'][3] - f['box'][1] >= 100]
    kind = 'headline' if big else 'speech'
    use = big or lines
    name = ' '.join(f['text'] for f in sorted(names, key=lambda f: f['box'][0]))
    if kind == 'speech' and not names and min(f['box'][1] for f in use) >= 125:
        return None                       # 이름표 없이 맨 아래 작은 한 줄 = 장소 자막
    use = sorted(use, key=lambda f: (round((f['box'][1] + f['box'][3]) / 2 / 45), f['box'][0]))
    if kind == 'speech' and len({round((f['box'][1] + f['box'][3]) / 2 / 45) for f in lines}) > 2:
        return None                       # 말 자막은 많아야 두 줄. 더 많으면 화면에 띄운 서류
    chars = sum(len(tm.norm(f['text'])) for f in use)
    conf = sum(f['conf'] * len(tm.norm(f['text'])) for f in use) / chars
    if chars < 5:
        return None
    return {'kind': kind, 'text': ' '.join(f['text'] for f in use), 'name': name, 'conf': round(conf, 3)}


def topic_text(found):
    text = ' '.join(f['text'] for f in sorted(found, key=lambda f: f['box'][0]) if f['conf'] >= 0.1)
    return text if len(re.findall(r'[가-힣]', text)) >= 5 else ''


def group(samples, step=STEP_SEC):
    """장면마다 읽은 자막 -> 자막 한 개씩 {'start_sec', 'end_sec', ...}. 글은 가장 또렷하게 읽힌 것으로."""
    out = []
    for t, cap in samples:
        last = out[-1] if out else None
        if cap is None:
            continue
        if last and last['kind'] == cap['kind'] and t - last['end_sec'] <= step * 1.5 \
                and tm.ratio(last['text'], cap['text']) >= SAME_TEXT:
            last['end_sec'] = round(t + step, 3)
            if cap['conf'] > last['conf']:
                last.update(text=cap['text'], conf=cap['conf'])
            last['name'] = max(last['name'], cap['name'], key=len)
            continue
        out.append({'start_sec': t, 'end_sec': round(t + step, 3), **cap})
    return out


def read_captions(config, video, out, start, end, reader=None):
    """광주뉴스 [start, end) 의 화면 자막. 한 번 읽으면 captions.json 에 남겨 다시 돌릴 때 건너뜁니다."""
    path = Path(out) / 'captions.json'
    key = [SCHEMA, round(start, 1), round(end, 1)]
    if path.exists():
        old = pg.read_json(path)
        if old.get('key') == key:
            return old
    if reader is None:
        reader = Reader(pg.data_root(config) / 'models' / 'easyocr')
    print(f'[+] 화면 자막 읽기 ({"그래픽카드" if getattr(reader, "gpu", False) else "CPU"})', flush=True)
    samples, topics, prev_mask, prev_cap, n = [], [], None, None, 0
    for k, (t, frame) in enumerate(frames(pg.find_tool(config['tools']['ffmpeg']), video['local_media'], start, end)):
        image = crop(frame, BOX)
        mask, cap = white_mask(image), None
        if has_caption_box(mask):
            zone = mask[12:48, 16:360]
            if prev_mask is not None and np.mean(zone != prev_mask) < 0.004:
                cap = prev_cap            # 자막이 그대로면 다시 읽지 않음
            else:
                cap = sort_lines(reader.read(image), image)
                n += 1
            prev_mask, prev_cap = zone, cap
        else:
            prev_mask = prev_cap = None
        samples.append((t, cap))
        if k % TOPIC_EVERY == 0:
            text = topic_text(reader.read(crop(frame, TOPIC)))
            if text:
                topics.append([t, text])
        if k and k % 120 == 0:
            print(f'[+] 화면 자막 읽는 중: {k / max(1.0, end - start) * 100:.0f}%', flush=True)
    doc = {'schema_version': SCHEMA, 'key': key, 'captions': group(samples), 'topics': topics, 'read_count': n}
    pg.write_json(path, doc)
    return doc


def topic_of(topics, start, end):
    """기사 [start, end) 동안 왼쪽 위에 떠 있던 짧은 제목. 여러 번 읽은 것 중 서로 가장 닮은 것."""
    seen = [text for t, text in topics if start <= t < end]
    if not seen:
        return ''
    counts = Counter(seen)
    best = max(counts, key=lambda x: sum(tm.ratio(x, y) * c for y, c in counts.items()))
    near = sum(c for y, c in counts.items() if tm.ratio(best, y) >= SAME_TEXT)
    return best if near >= 2 else ''      # 한 번만 보인 글자는 현장 화면일 수 있음


def screen_title(doc, start, end):
    """기사의 화면 제목: 왼쪽 위 제목, 없으면 아래 첫 제목 자막."""
    return topic_of(doc['topics'], start, end) or next(
        (c['text'] for c in doc['captions'] if c['kind'] == 'headline' and start <= c['start_sec'] < end), '')


def compare(captions, transcript):
    """인터뷰 자막마다 같은 때 들린 말과 비교. verdict: same / differs / missing."""
    words = tm.timed_words(transcript)
    rows = []
    for c in captions:
        if c['kind'] != 'speech':
            continue                      # 제목 자막은 말한 그대로가 아님
        heard = tm.heard_between(words, c['start_sec'] - SLACK_SEC, c['end_sec'] + SLACK_SEC)
        spoken = re.sub(r'\([^)]*\)', ' ', c['text'])     # 괄호는 편집자가 덧붙인 설명이라 말에는 없음
        share = tm.coverage(spoken if tm.norm(spoken) else c['text'], heard)
        verdict = 'same' if share >= SAID else 'differs' if share >= PARTLY else 'missing'
        rows.append(dict(c, heard=tm.heard_between(words, c['start_sec'], c['end_sec']), share=share, verdict=verdict))
    return rows


VERDICT_KO = {'same': '같음', 'differs': '조금 다름', 'missing': '음성 글자에 없음'}


def count_text(rows, start, end):
    """[start, end) 의 비교 결과 한 줄. 예: '자막 3개: 없음 1, 다름 1'"""
    mine = [r for r in rows if start <= r['start_sec'] < end]
    if not mine:
        return ''
    c = Counter(r['verdict'] for r in mine)
    bad = [f'{ko} {c[v]}' for v, ko in (('missing', '없음'), ('differs', '다름')) if c[v]]
    return f'자막 {len(mine)}개: ' + (', '.join(bad) or '모두 같음')


def write_csv(path, rows, items, fmt_time):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            item = next((it['item_no'] for it in items if it['start_sec'] <= r['start_sec'] < it['end_sec']), '')
            w.writerow({'확인': '' if r['verdict'] == 'same' else '★', '시각': fmt_time(r['start_sec']),
                        '시각초': f'{r["start_sec"]:.1f}', '기사': item, '이름': r['name'], '화면 자막': r['text'],
                        '음성 글자': r['heard'], '비슷함': f'{r["share"]:.0%}', '판정': VERDICT_KO[r['verdict']]})


def report_lines(rows, fmt_time):
    c = Counter(r['verdict'] for r in rows)
    lines = ['', '## 화면 자막과 음성 글자 비교 (참고)', '',
             f'- 인터뷰·녹취 자막 {len(rows)}개: 같음 {c["same"]}, 조금 다름 {c["differs"]}, 음성 글자에 없음 {c["missing"]}. 전체는 captions.csv',
             '- 화면 글자도 기계가 읽은 것이라 받침이 틀릴 수 있습니다. 음성 글자는 바꾸지 않았습니다.', '']
    bad = [r for r in rows if r['verdict'] != 'same']
    if bad:
        lines += ['| 시각 | 이름 | 화면 자막 | 음성 글자 | 판정 |', '|---|---|---|---|---|']
        for r in bad:
            cells = [fmt_time(r['start_sec']), r['name'], r['text'], r['heard'] or '(없음)', VERDICT_KO[r['verdict']]]
            lines.append('| ' + ' | '.join(x.replace('|', '/') for x in cells) + ' |')
    return lines
