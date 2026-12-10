# -*- coding: utf-8 -*-
r"""Compare the automatic cuts with the 2026-10-28 human-reviewed edit (15 articles).

    python validate_against_human.py --config config.json
    python validate_against_human.py --labels D:\...\labels\l8kl_k2YpoY.json \
        --gold ..\records\2026-10-28\final\human_review_simple.json

Two stages are compared when their files exist:
    step 1  segments/<id>.json  cuts from the anchor shots only (segment_broadcast.py)
    step 2  labels/<id>.json    the same cuts after the clip check (match_clips.py)

Writes <data_root>/validation/<broadcast_id>.json and .md. The human edit is model-assisted,
so this measures agreement with the accepted edit, not independent accuracy.
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import pg_common as pg


def load_gold(path):
    data = pg.read_json(path)
    segments = data['modules']['articles']['segments'] if 'modules' in data else data['segments']
    fps = (data.get('timeaxis') or {}).get('actual_fps') or 30000 / 1001
    asset = (data.get('source_identity') or {}).get('asset_id')
    return [{'article_id': s['article_id'], 'title': s.get('title'),
             'start_sec': float(s['start_sec']), 'end_sec': float(s['end_sec'])}
            for s in segments], fps, asset


def iou(a, b):
    inter = min(a['end_sec'], b['end_sec']) - max(a['start_sec'], b['start_sec'])
    union = max(a['end_sec'], b['end_sec']) - min(a['start_sec'], b['start_sec'])
    return max(0.0, inter) / union if union > 0 else 0.0


def pair_up(gold, pred, min_iou=0.3):
    pairs = sorted(((iou(g, p), gi, pi) for gi, g in enumerate(gold) for pi, p in enumerate(pred)),
                   reverse=True)
    used_g, used_p, result = set(), set(), {}
    for score, gi, pi in pairs:
        if score < min_iou or gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        result[gi] = (pi, score)
    return result, [i for i in range(len(pred)) if i not in used_p]


def compare(gold, pred, fps, tolerances):
    pairs, extra = pair_up(gold, pred)
    rows = []
    for gi, g in enumerate(gold):
        row = {'article_id': g['article_id'], 'gold_title': g['title'],
               'gold_start_sec': g['start_sec'], 'gold_end_sec': g['end_sec']}
        if gi in pairs:
            pi, score = pairs[gi]
            p = pred[pi]
            ds, de = p['start_sec'] - g['start_sec'], p['end_sec'] - g['end_sec']
            row.update({'clip_video_id': p.get('clip_video_id'), 'clip_title': p.get('title'),
                        'clip_check': p.get('clip_check'),
                        'pred_start_sec': p['start_sec'], 'pred_end_sec': p['end_sec'],
                        'start_error_sec': round(ds, 3), 'end_error_sec': round(de, 3),
                        'start_error_frames': round(ds * fps), 'end_error_frames': round(de * fps),
                        'iou': round(score, 4), 'confidence': p.get('confidence'),
                        'needs_review': p.get('needs_review'),
                        'match_flags': p.get('match_flags', [])})
        else:
            row['missing'] = True
        rows.append(row)
    found = [r for r in rows if not r.get('missing')]

    def within(key, tol):
        return sum(abs(r[key]) <= tol for r in found)

    big = [r for r in found
           if max(abs(r['start_error_sec']), abs(r['end_error_sec'])) > 1.0]
    summary = {
        'gold_articles': len(gold),
        'matched': len(found),
        'missing': [r['article_id'] for r in rows if r.get('missing')],
        'extra_predictions': [pred[i].get('clip_video_id') or pred[i].get('article_id')
                              or pred[i].get('segment_id') for i in extra],
        'extra_needs_review': sum(bool(pred[i].get('needs_review')) for i in extra),
        'within_tolerance': {f'{tol}s': {'start': within('start_error_sec', tol),
                                         'end': within('end_error_sec', tol)}
                             for tol in tolerances},
        'median_abs_start_error_sec': round(statistics.median(
            abs(r['start_error_sec']) for r in found), 3) if found else None,
        'median_abs_end_error_sec': round(statistics.median(
            abs(r['end_error_sec']) for r in found), 3) if found else None,
        'errors_over_1s': len(big),
        'errors_over_1s_flagged_for_review': sum(bool(r['needs_review']) for r in big),
        'needs_review_total': sum(bool(r['needs_review']) for r in found),
        'clip_check': {k: sum(r.get('clip_check') == k for r in found)
                       for k in ('confirmed', 'partly_confirmed', 'no_clip', 'conflict')},
    }
    return rows, summary


STAGE_TITLES = {'segments': '1단계: 앵커 화면으로 자른 결과 (클립 사용 전)',
                'labels': '2단계: 클립과 비교해 확인한 최종 결과'}


def markdown(broadcast_id, rows, summary, stage='labels'):
    lines = [f'## {STAGE_TITLES.get(stage, stage)} ({broadcast_id})', '',
             f"- 검수 기사 {summary['gold_articles']}개 중 찾음 {summary['matched']}개, "
             f"누락 {len(summary['missing'])}개, 검수본에 없는 기사 "
             f"{len(summary['extra_predictions'])}개 (그중 검수 대상 표시 "
             f"{summary['extra_needs_review']}개)",
             f"- 시작 오차 중앙값 {summary['median_abs_start_error_sec']}초, "
             f"끝 오차 중앙값 {summary['median_abs_end_error_sec']}초",
             f"- 1초 넘게 어긋난 기사 {summary['errors_over_1s']}개 중 검수 대상 표시 "
             f"{summary['errors_over_1s_flagged_for_review']}개",
             "- 클립 확인: " + ', '.join(f'{k} {v}' for k, v in summary['clip_check'].items())
             if stage == 'labels' else '- 클립 확인: 아직 안 함', '',
             '| 허용 오차 | 시작 일치 | 끝 일치 |', '|---|---|---|']
    for tol, v in summary['within_tolerance'].items():
        lines.append(f"| ±{tol} | {v['start']} | {v['end']} |")
    lines += ['', '| 기사 | 검수본 제목 | 시작 오차(초) | 끝 오차(초) | IoU | 신뢰도 | 클립 확인 '
              '| 검수 대상 |', '|---|---|---|---|---|---|---|---|']
    for r in rows:
        if r.get('missing'):
            lines.append(f"| {r['article_id']} | {r['gold_title']} | 누락 | 누락 | | | | |")
        else:
            lines.append(f"| {r['article_id']} | {r['gold_title']} | {r['start_error_sec']:+.3f} | "
                         f"{r['end_error_sec']:+.3f} | {r['iou']} | {r['confidence']} | "
                         f"{r.get('clip_check') or ''} | {'예' if r['needs_review'] else ''} |")
    lines += ['', '검수본은 모델 보조 후 사람이 확정한 편집본이므로 독립 정확도가 아니라 '
              '확정 편집과의 일치도입니다. 유튜브 클립이 방송 인사·마무리 멘트를 다르게 '
              '포함하면 그만큼 오차로 나타납니다.']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(pg.HERE / 'config.json'))
    parser.add_argument('--labels', help='labels/<broadcast_id>.json from match_clips.py')
    parser.add_argument('--gold', help='human_review_simple.json')
    parser.add_argument('--out-dir')
    args = parser.parse_args(argv)
    config = pg.load_config(args.config if Path(args.config).exists() else None)
    val = config['validation']
    gold_path = Path(args.gold) if args.gold else pg.HERE / val['gold']
    gold, fps, gold_asset = load_gold(gold_path)
    broadcast_id = val['broadcast_id'] or gold_asset
    root = pg.data_root(config)
    inputs = {'segments': root / 'segments' / f'{broadcast_id}.json',
              'labels': Path(args.labels) if args.labels else
              root / 'labels' / f'{broadcast_id}.json'}
    inputs = {k: v for k, v in inputs.items() if v.exists()}
    if not inputs:
        raise SystemExit(f'No segments/ or labels/ file for {broadcast_id}. Run '
                         'segment_broadcast.py run and match_clips.py run first.')
    stages, texts = {}, [f'# 자동 자르기 vs 사람 검수본 ({broadcast_id})', '']
    for stage, path in inputs.items():
        doc = pg.read_json(path)
        pred = doc['articles'] if stage == 'labels' else doc['segments']
        rows, summary = compare(gold, pred, fps, val['tolerances_sec'])
        stages[stage] = {'input': str(path), 'summary': summary, 'articles': rows}
        texts.append(markdown(broadcast_id, rows, summary, stage))
    out_dir = Path(args.out_dir) if args.out_dir else root / 'validation'
    pg.write_json(out_dir / f'{broadcast_id}.json', {
        'schema_version': 'kbc.gold-validation/2', 'generated_at': pg.now(),
        'gold': str(gold_path), 'stages': stages})
    text = '\n'.join(texts)
    (out_dir / f'{broadcast_id}.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
