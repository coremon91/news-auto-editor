"""Convert (label, evidence) into model-agnostic chat-message training records.

Each JSONL record::

    {"id": ..., "messages": [{"role": "system"|"user"|"assistant", "content": str}],
     "metadata": {...}}

``messages`` is the plain role/content list that both Qwen and NVIDIA Nemotron
tokenizers accept through ``tokenizer.apply_chat_template``; the assistant turn is a
JSON answer with no model-specific tokens or thinking traces. ``metadata`` is for
bookkeeping/evaluation and must not be fed to the model.
"""
import json

PROMPT_VERSION = 'kbc.segment-prompt/1'
ANCHOR_KO = {'female': '여성 앵커', 'male': '남성 앵커', None: '미분류'}

SYSTEM_PROMPT = (
    '당신은 지역 방송 뉴스 전체본을 기사 단위로 나누는 편집 보조입니다. '
    '주어진 분석 구간의 Whisper 전사, 장면 전환, 얼굴 위치, 앵커(여성/남성) 근거만 보고 '
    '그 구간과 겹치는 모든 기사를 시간 순서대로 찾으세요.\n'
    '편집 규칙: 각 기사는 그 기사를 소개하는 앵커 멘트부터 기자 마무리 인사 또는 단신의 마지막 문장까지 포함합니다. '
    '헤드라인 예고, 방송 인사, 끝인사는 기사에 넣지 않습니다. 기사 수를 미리 정하지 마세요.\n'
    '시간은 원본 영상 첫 프레임 기준 초(소수점 3자리)입니다. 경계는 가능한 한 장면 전환 시각에 맞추세요. '
    '기사가 분석 구간 앞에서 시작했거나 뒤에서 끝나면 starts_before_window/ends_after_window를 true로 하고 '
    '시간은 구간 경계로 자르세요.\n'
    '답은 JSON 하나만 출력합니다: {"articles":[{"title":str,"start_sec":float,"end_sec":float,'
    '"anchor":"female"|"male"|null,"starts_before_window":bool,"ends_after_window":bool}]}'
)


def _f(x):
    return f'{x:.3f}'


def _anchor_runs(anchors, gap=2.5):
    """Collapse per-sample anchor classifications into [start, end, anchor] runs."""
    runs = []
    for a in anchors:
        if runs and runs[-1][2] == a['anchor'] and a['time_sec'] - runs[-1][1] <= gap:
            runs[-1][1] = a['time_sec']
        else:
            runs.append([a['time_sec'], a['time_sec'], a['anchor']])
    return runs


def render_user(label, ev, start, end):
    lines = [f"[방송] 방송일 {label['broadcast_date']} · 영상 {label['asset_id']} · "
             f"전체 길이 {_f(ev.duration_sec)}초",
             f'[분석 구간] {_f(start)} ~ {_f(end)}초', '', '[전사 Whisper · 시작-끝 | 문장]']
    sentences = ev.sentences_in(start, end)
    lines += [f"{_f(s['start_sec'])}-{_f(s['end_sec'])} | {s['text']}" for s in sentences] or ['(없음)']
    lines += ['', '[장면 전환 · 초(프레임)]']
    cuts = ev.cuts_in(start, end)
    lines.append(', '.join(f"{_f(c['time_sec'])}(f{c['frame_index']})" for c in cuts) or '(없음)')
    lines += ['', '[앵커 얼굴 분류 · 시작-끝 | 앵커]']
    runs = _anchor_runs(ev.anchors_in(start, end))
    lines += [f'{_f(s)}-{_f(e)} | {ANCHOR_KO[a]}' for s, e, a in runs] or ['(분류 자료 없음)']
    lines += ['', '[얼굴 위치 YuNet · 초 | 중심x,y 높이]']
    for row in ev.faces_in(start, end):
        faces = '; '.join(f"{f['center'][0]:.2f},{f['center'][1]:.2f} h{f['size'][1]:.2f}"
                          for f in row['faces'])
        lines.append(f"{_f(row['time_sec'])} | {faces}")
    if not ev.faces_in(start, end):
        lines.append('(검출 없음)')
    return '\n'.join(lines)


def article_anchor(article, ev):
    if article.get('anchor'):
        return article['anchor'], 'label'
    found = ev.anchor_near(article['start_sec'])
    return found, ('evidence' if found else 'unknown')


def target_articles(label, ev, start, end):
    out = []
    for a in label['articles']:
        if a['end_sec'] <= start or a['start_sec'] >= end:
            continue
        anchor, _ = article_anchor(a, ev)
        out.append({'title': a['title'],
                    'start_sec': round(max(a['start_sec'], start), 3),
                    'end_sec': round(min(a['end_sec'], end), 3),
                    'anchor': anchor,
                    'starts_before_window': a['start_sec'] < start,
                    'ends_after_window': a['end_sec'] > end})
    return out


def windows(duration, window_sec, stride_sec):
    if window_sec is None:
        return [(0.0, duration)]
    if window_sec <= 0 or stride_sec <= 0 or stride_sec > window_sec:
        raise ValueError('need 0 < stride_sec <= window_sec')
    out, start = [], 0.0
    while True:
        end = min(start + window_sec, duration)
        out.append((round(start, 3), round(end, 3)))
        if end >= duration:
            return out
        start += stride_sec


def build_records(label, ev, split, window_sec=360.0, stride_sec=240.0):
    if label['source_sha256'] != ev.source_sha256:
        raise ValueError(f"{label['asset_id']}: label and evidence source_sha256 differ")
    records = []
    for n, (start, end) in enumerate(windows(ev.duration_sec, window_sec, stride_sec)):
        targets = target_articles(label, ev, start, end)
        answer = json.dumps({'articles': targets}, ensure_ascii=False)
        records.append({
            'id': f"{label['broadcast_date']}_{label['asset_id']}_w{n:03d}",
            'messages': [{'role': 'system', 'content': SYSTEM_PROMPT},
                         {'role': 'user', 'content': render_user(label, ev, start, end)},
                         {'role': 'assistant', 'content': answer}],
            'metadata': {
                'prompt_version': PROMPT_VERSION, 'split': split,
                'broadcast_date': label['broadcast_date'], 'asset_id': label['asset_id'],
                'source_url': label['source_url'], 'source_sha256': label['source_sha256'],
                'label_source': label['label_source'], 'human_verified': label['human_verified'],
                'window': {'index': n, 'start_sec': start, 'end_sec': end},
                'article_ids': [a['article_id'] for a in label['articles']
                                if a['end_sec'] > start and a['start_sec'] < end],
            },
        })
    return records
