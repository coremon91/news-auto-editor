#!/usr/bin/env python3
"""Human-reference, scope-limited evaluation; no baseline labels are ever read.

CLI:
  python evaluate_refinement.py --run-dir newrun
  python evaluate_refinement.py --run-dir newrun --annotations HUMAN.json
  python evaluate_refinement.py --print-schema
  python evaluate_refinement.py --self-test

Writes only newrun/evaluation.json at runtime. Missing annotations produce
blocked_human_review with NO accuracy values. An annotation file is read ONLY
when explicitly passed, never discovered from old review/gold/baseline paths.
--print-schema prints the machine-readable annotation contract below. All frame
ranges are analysis-native [start_frame_index,end_frame_index_exclusive).
Every module requires complete:true within its explicit scope, and provenance.
Model-seeded annotations may support CONDITIONAL agreement, not independent
accuracy. STT additionally REQUIRES independently corrected same-coverage text.
No recognition, model invocation, training, scheduling or final media output.
"""
import argparse
import copy
import datetime
import json
from collections import deque
from pathlib import Path
from refine_review import load_run, validate_intervals, integer, number, strict_json

MODULES = ('scenes', 'faces', 'stt', 'articles')
RANGE_SCHEMA = {'type': 'object', 'required': ['start_frame_index', 'end_frame_index_exclusive'], 'properties': {'start_frame_index': {'type': 'integer', 'minimum': 0}, 'end_frame_index_exclusive': {'type': 'integer', 'minimum': 1}}}
PROVENANCE_SCHEMA = {'type': 'object', 'required': ['method', 'independent_reference'], 'properties': {'method': {'enum': ['human_from_scratch', 'model_assisted']}, 'independent_reference': {'type': 'boolean'}, 'independence_evidence': {'type': 'string', 'description': 'Required nonempty human account when independent_reference is true; never inferred from file existence.'}}}
SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    'title': 'KBC explicitly human-reviewed annotations v1', 'type': 'object',
    'required': ['schema_version', 'source_sha256', 'human_review', 'timeaxis', 'modules'],
    'properties': {
        'schema_version': {'const': 'kbc.human_annotations.v1'},
        'source_sha256': {'type': 'string', 'pattern': '^[a-fA-F0-9]{64}$'},
        'human_review': {'type': 'object', 'required': ['review_status', 'reviewer', 'reviewed_at', 'direct_original_video_audio_confirmed'], 'properties': {'review_status': {'const': 'reviewed'}, 'reviewer': {'type': 'string', 'minLength': 1}, 'reviewed_at': {'type': 'string', 'format': 'date-time'}, 'direct_original_video_audio_confirmed': {'const': True}}},
        'timeaxis': {'type': 'object', 'required': ['unit', 'frame_count', 'video_origin_sec', 'analysis_duration_sec'], 'properties': {'unit': {'const': 'native_frame'}, 'frame_count': {'type': 'integer', 'minimum': 1}, 'video_origin_sec': {'type': 'number', 'minimum': 0}, 'analysis_duration_sec': {'type': 'number', 'exclusiveMinimum': 0}}},
        'modules': {'type': 'object', 'properties': {}}
    },
    '$comment': 'Runtime validation also enforces valid sorted non-overlapping scopes, source SHA identity, timeline bounds, full item containment, boxes within [0,1], and explicit completeness. Omit unreviewed modules, never substitute empty lists for missing review.'
}
for _name in MODULES:
    _spec = {'type': 'object', 'required': ['complete', 'scope', 'seed_provenance'], 'properties': {'complete': {'const': True}, 'scope': {'type': 'array', 'minItems': 1, 'items': copy.deepcopy(RANGE_SCHEMA)}, 'seed_provenance': PROVENANCE_SCHEMA}}
    if _name == 'scenes':
        _spec['required'].append('transition_frame_indices')
        _spec['properties']['transition_frame_indices'] = {'type': 'array', 'uniqueItems': True, 'items': {'type': 'integer', 'minimum': 1}, 'description': 'All true transitions strictly inside complete scope ranges. Exclude frame zero and scope-start boundaries.'}
    elif _name == 'faces':
        _spec['required'].append('frames')
        _spec['properties']['frames'] = {'type': 'array', 'minItems': 1, 'items': {'type': 'object', 'required': ['frame_index', 'complete', 'boxes'], 'properties': {'frame_index': {'type': 'integer', 'minimum': 0}, 'complete': {'const': True}, 'confirmed_empty': {'type': 'boolean', 'description': 'Must be true when boxes is empty.'}, 'boxes': {'type': 'array', 'items': {'type': 'array', 'minItems': 4, 'maxItems': 4, 'items': {'type': 'number'}}, 'description': 'Location/size only: normalized [x,y,width,height], no identities.'}}}}
    elif _name == 'articles':
        _spec['required'].append('segments')
        _spec['properties']['segments'] = {'type': 'array', 'items': {'allOf': [RANGE_SCHEMA], 'properties': {'type': {'type': 'string', 'description': 'Optional human article type; not scored.'}}}}
    else:
        _spec['required'] += ['corrected_independently', 'coverage']
        _spec['properties']['corrected_independently'] = {'const': True}
        _spec['properties']['coverage'] = {'type': 'array', 'minItems': 1, 'items': {'allOf': [RANGE_SCHEMA], 'required': ['coverage_id', 'corrected_text', 'prediction_text_confirmed_same_coverage'], 'properties': {'coverage_id': {'type': 'string', 'minLength': 1}, 'corrected_text': {'type': 'string'}, 'prediction_text_confirmed_same_coverage': {'const': True}}}, 'description': 'Exactly matches stt_predictions.json coverage IDs and frame bounds; independent correction required. No automatic STT segment concatenation.'}
    SCHEMA['properties']['modules']['properties'][_name] = _spec
SCHEMA['x-stt-prediction-contract'] = {'file': 'stt_predictions.json', 'schema': {'source_sha256': 'same source digest', 'timeaxis': {'unit': 'native_frame', 'frame_count': 'same count', 'video_origin_sec': 'same origin', 'analysis_duration_sec': 'same duration'}, 'coverage': [{'coverage_id': 'stable ID', 'start_frame_index': 0, 'end_frame_index_exclusive': 10, 'text': 'existing Whisper output over EXACTLY this coverage'}]}, 'note': 'Optional explicit adapter input from existing Whisper, not a new transcription. If absent STT is blocked. Extra coverage may exist; only exact explicitly annotated IDs/bounds are scored.'}


def blocked(reason, status='blocked_human_review'):
    return {'status': status, 'reason': reason}


def match_one_to_one(pred, truth, quality):
    """Maximum-cardinality bipartite matching; quality >= 0 means admissible.
    Deterministic descending quality preferences, not globally optimal cost.
    Returns unique (prediction index, truth index) pairs.
    """
    edges = []
    for p in pred:
        candidates = [(quality(p, t), j) for j, t in enumerate(truth)]
        edges.append([j for score, j in sorted((x for x in candidates if x[0] is not None), key=lambda x: (-x[0], x[1]))])
    p_match, t_match = {}, {}
    for root in range(len(pred)):
        queue, seen_p, parent_t = deque([root]), {root}, {}
        free = None
        while queue and free is None:
            i = queue.popleft()
            for j in edges[i]:
                if j in parent_t:
                    continue
                parent_t[j] = i
                if j not in t_match:
                    free = j
                    break
                other = t_match[j]
                if other not in seen_p:
                    seen_p.add(other)
                    queue.append(other)
        if free is not None:
            j = free
            while True:
                i = parent_t[j]
                old = p_match.get(i)
                p_match[i], t_match[j] = j, i
                if old is None:
                    break
                j = old
    return sorted(p_match.items())


def detection_counts(npred, ntruth, pairs):
    tp = len(pairs)
    p = tp / npred if npred else None
    r = tp / ntruth if ntruth else None
    out = {'true_positives': tp, 'false_positives': npred - tp, 'false_negatives': ntruth - tp,
           'prediction_count': npred, 'reference_count': ntruth}
    if p is not None:
        out['precision'] = p
    if r is not None:
        out['recall'] = r
    if p is not None and r is not None:
        out['f1'] = 2*p*r/(p+r) if p+r else 0.0
    if not ntruth:
        out['empty_reference'] = True
        out['note'] = 'Recall undefined with zero reference positives; never reported as perfect.'
    return out


def in_scope(frame, ranges, transition=False):
    return any((r['start_frame_index'] < frame if transition else r['start_frame_index'] <= frame) and frame < r['end_frame_index_exclusive'] for r in ranges)


def contained(item, ranges):
    return any(r['start_frame_index'] <= item['start_frame_index'] < item['end_frame_index_exclusive'] <= r['end_frame_index_exclusive'] for r in ranges)


def intersect(item, ranges):
    return any(max(r['start_frame_index'], item['start_frame_index']) < min(r['end_frame_index_exclusive'], item['end_frame_index_exclusive']) for r in ranges)


def check_axis(axis, asset, count):
    if not isinstance(axis, dict) or axis.get('unit') != 'native_frame' or integer(axis.get('frame_count'), 'frame_count') != count:
        raise ValueError('native-frame timeaxis/count mismatch')
    for key, expected in [('video_origin_sec', asset['video_origin_sec']), ('analysis_duration_sec', asset['duration_sec'])]:
        if abs(number(axis.get(key), key) - expected) > 1e-6:
            raise ValueError('timeaxis mismatch: ' + key)


def check_human(annotation, asset, count):
    if not isinstance(annotation, dict) or annotation.get('schema_version') != 'kbc.human_annotations.v1':
        raise ValueError('explicit human annotation schema required; old review downloads are not automatically reference annotations')
    if not isinstance(annotation.get('source_sha256'), str) or annotation['source_sha256'].lower() != asset['source_sha256'].lower():
        raise ValueError('human source SHA256 mismatch')
    h = annotation.get('human_review')
    if not isinstance(h, dict) or h.get('review_status') != 'reviewed' or h.get('direct_original_video_audio_confirmed') is not True:
        raise ValueError('explicit HUMAN reviewed original-video/audio metadata required')
    if not isinstance(h.get('reviewer'), str) or not h['reviewer'].strip():
        raise ValueError('human reviewer required')
    stamp = h.get('reviewed_at')
    if not isinstance(stamp, str):
        raise ValueError('human reviewed_at required')
    dt = datetime.datetime.fromisoformat(stamp.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('reviewed_at must include timezone')
    check_axis(annotation.get('timeaxis'), asset, count)
    if not isinstance(annotation.get('modules'), dict):
        raise ValueError('human modules object required')


def check_module(module, count):
    if not isinstance(module, dict) or module.get('complete') is not True:
        raise ValueError('explicit complete human labels required for the stated scope')
    scope = module.get('scope')
    validate_intervals(scope, count, 'scope')
    if not scope:
        raise ValueError('nonempty explicit reviewed scope required')
    prov = module.get('seed_provenance')
    if not isinstance(prov, dict) or prov.get('method') not in ('human_from_scratch', 'model_assisted') or not isinstance(prov.get('independent_reference'), bool):
        raise ValueError('explicit module seed provenance and independence flag required')
    if prov['independent_reference'] and (not isinstance(prov.get('independence_evidence'), str) or not prov['independence_evidence'].strip()):
        raise ValueError('independence must be explicitly established with human evidence')
    return scope, prov


def interval_iou(a, b):
    s, e = max(a['start_frame_index'], b['start_frame_index']), min(a['end_frame_index_exclusive'], b['end_frame_index_exclusive'])
    intersection = max(0, e-s)
    return intersection / (a['end_frame_index_exclusive']-a['start_frame_index'] + b['end_frame_index_exclusive']-b['start_frame_index']-intersection)


def box(value):
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError('face boxes require normalized [x,y,w,h]')
    x, y, w, h = [number(v, 'bbox') for v in value]
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > 1+1e-9 or y+h > 1+1e-9:
        raise ValueError('face box outside normalized image bounds')
    return x, y, w, h


def box_iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    w, h = max(0, min(a[0]+a[2], b[0]+b[2])-x), max(0, min(a[1]+a[3], b[1]+b[3])-y)
    intersection = w*h
    return intersection/(a[2]*a[3]+b[2]*b[3]-intersection)


def scene_metrics(module, signals, count, scope, tolerances):
    truth = module.get('transition_frame_indices')
    if not isinstance(truth, list):
        raise ValueError('complete transition_frame_indices required, including [] for confirmed no transitions')
    for f in truth:
        integer(f, 'transition_frame_index')
        if not in_scope(f, scope, True):
            raise ValueError('true transition outside interior of reviewed scope')
    if truth != sorted(set(truth)):
        raise ValueError('true transitions must be sorted and unique')
    cuts = signals.get('cuts')
    if not isinstance(cuts, list):
        raise ValueError('predicted cuts unavailable')
    pred, seen = [], set()
    for cut in cuts:
        if not isinstance(cut, dict):
            raise ValueError('malformed cut')
        f = integer(cut.get('frame_index'), 'cut.frame_index')
        if not 0 <= f < count or f in seen:
            raise ValueError('duplicate/out-of-range predicted cut')
        seen.add(f)
        if in_scope(f, scope, True):
            pred.append(f)
    pred.sort()
    result = []
    for tolerance in tolerances:
        pairs = match_one_to_one(pred, truth, lambda a,b: -abs(a-b) if abs(a-b) <= tolerance else None)
        record = {'tolerance_frames': tolerance, **detection_counts(len(pred), len(truth), pairs)}
        if pairs:
            record['matched_boundary_mae_frames'] = sum(abs(pred[i]-truth[j]) for i,j in pairs)/len(pairs)
        result.append(record)
    return {'tolerances': result, 'scope_boundary_transitions_excluded': True}


def face_metrics(module, signals, count, scope):
    truth = module.get('frames')
    if not isinstance(truth, list) or not truth:
        raise ValueError('explicit labeled sample frames required; empty list is not empty-face ground truth')
    samples = signals.get('samples')
    if not isinstance(samples, list):
        raise ValueError('predicted face samples unavailable')
    predictions = {}
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError('malformed sample')
        f = integer(sample.get('frame_index'), 'sample.frame_index')
        if not 0 <= f < count or f in predictions:
            raise ValueError('duplicate/out-of-range sample')
        predictions[f] = sample
    seen, total_p, total_t, total_tp = set(), 0, 0, 0
    for label in truth:
        if not isinstance(label, dict):
            raise ValueError('malformed face label')
        f = integer(label.get('frame_index'), 'face.frame_index')
        if f in seen or not in_scope(f, scope) or label.get('complete') is not True:
            raise ValueError('duplicate, incomplete or out-of-scope face label')
        seen.add(f)
        boxes = label.get('boxes')
        if not isinstance(boxes, list) or (not boxes and label.get('confirmed_empty') is not True):
            raise ValueError('empty-face frames must explicitly confirm confirmed_empty:true')
        if boxes and label.get('confirmed_empty') is True:
            raise ValueError('nonempty face frame cannot be confirmed empty')
        if f not in predictions:
            raise ValueError('no actual prediction sample for labeled frame ' + str(f))
        faces = predictions[f].get('faces')
        if not isinstance(faces, list):
            raise ValueError('missing faces array is not an empty detection')
        pb = [box(face.get('bbox_normalized')) for face in faces if isinstance(face, dict)]
        if len(pb) != len(faces):
            raise ValueError('malformed predicted face')
        tb = [box(b) for b in boxes]
        pairs = match_one_to_one(pb, tb, lambda a,b: box_iou(a,b) if box_iou(a,b) >= .5 else None)
        total_p += len(pb)
        total_t += len(tb)
        total_tp += len(pairs)
    return {'iou_threshold': .5, 'labeled_frame_count': len(seen), 'labeled_frame_indices': sorted(seen), 'scope_note': 'ONLY explicitly labeled sample frames; unlabeled frames excluded', **detection_counts(total_p, total_t, [(i,i) for i in range(total_tp)])}


def article_metrics(module, proposals, count, scope, times):
    # Review UI can display conflicting seeds, but invalid prediction intervals
    # must not earn a deceptively perfect scoped detection score.
    validate_intervals(proposals.get('articles'), count, 'predicted articles')
    truth = module.get('segments')
    validate_intervals(truth, count, 'human articles')
    if any(not contained(a, scope) for a in truth):
        raise ValueError('human article crosses/outside reviewed scope')
    pred = []
    for a in proposals['articles']:
        if intersect(a, scope):
            if not contained(a, scope):
                raise ValueError('prediction crosses scope edge; explicitly review complete intervals instead of silently clipping')
            pred.append(a)
    pairs = match_one_to_one(pred, truth, lambda a,b: interval_iou(a,b) if interval_iou(a,b) >= .5 else None)
    result = {'interval_iou_threshold': .5, 'interval_unit': 'native_frames', **detection_counts(len(pred), len(truth), pairs)}
    if pairs:
        errors, seconds = [], []
        for i, j in pairs:
            for field in ('start_frame_index', 'end_frame_index_exclusive'):
                errors.append(abs(pred[i][field]-truth[j][field]))
                seconds.append(abs(times[pred[i][field]]-times[truth[j][field]]))
        result.update(matched_boundary_mae_frames=sum(errors)/len(errors), matched_boundary_mae_seconds=sum(seconds)/len(seconds), matched_mean_interval_iou=sum(interval_iou(pred[i], truth[j]) for i,j in pairs)/len(pairs))
    result['boundary_error_scope'] = 'Matched pairs only; unmatched articles remain false positives/negatives, never zero-error matches.'
    return result


def edit_distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1]+1, row[j]+1, row[j-1]+(x != y)))
        row = new
    return row[-1]


def stt_metrics(module, predictions, asset, count, scope, provenance):
    if module.get('corrected_independently') is not True or provenance['independent_reference'] is not True:
        raise ValueError('STT requires independently corrected human transcript and established independent reference')
    if not isinstance(predictions, dict):
        raise ValueError('stt_predictions.json exact-coverage adapter unavailable; no inferred STT coverage')
    if predictions.get('source_sha256', '').lower() != asset['source_sha256'].lower():
        raise ValueError('STT prediction SHA256 mismatch')
    check_axis(predictions.get('timeaxis'), asset, count)
    truth, pred = module.get('coverage'), predictions.get('coverage')
    validate_intervals(truth, count, 'corrected STT coverage')
    validate_intervals(pred, count, 'predicted STT coverage')
    if not truth:
        raise ValueError('explicit corrected STT coverage required')
    def indexed(records):
        out = {}
        for r in records:
            identity = r.get('coverage_id')
            if not isinstance(identity, str) or not identity.strip() or identity in out:
                raise ValueError('STT coverage IDs must be unique nonempty strings')
            out[identity] = r
        return out
    indexed(truth)
    by_id = indexed(pred)
    chars = words = ce = we = 0
    ids = []
    for t in truth:
        if not contained(t, scope) or t.get('prediction_text_confirmed_same_coverage') is not True:
            raise ValueError('explicit same-text coverage confirmation required')
        p = by_id.get(t['coverage_id'])
        if p is None or any(p[k] != t[k] for k in ('start_frame_index', 'end_frame_index_exclusive')):
            raise ValueError('STT prediction/reference exact coverage mismatch')
        target, hypothesis = t.get('corrected_text'), p.get('text')
        if not isinstance(target, str) or not isinstance(hypothesis, str):
            raise ValueError('STT texts must be strings')
        # Deterministic whitespace normalization only; case/punctuation retained.
        target, hypothesis = ' '.join(target.split()), ' '.join(hypothesis.split())
        tc, pc = target.replace(' ', ''), hypothesis.replace(' ', '')
        tw, pw = target.split(), hypothesis.split()
        chars += len(tc)
        words += len(tw)
        ce += edit_distance(tc, pc)
        we += edit_distance(tw, pw)
        ids.append(t['coverage_id'])
    result = {'coverage_ids': ids, 'reference_characters': chars, 'reference_words': words, 'character_edits': ce, 'word_edits': we, 'normalization': 'Whitespace collapsed; CER excludes whitespace; WER whitespace tokens; case and punctuation retained. Edits summed per explicit coverage, never across scope gaps.'}
    if chars:
        result['cer'] = ce/chars
    if words:
        result['wer'] = we/words
    if not chars or not words:
        result['empty_reference_note'] = 'Rates with zero denominator omitted, never assumed zero/perfect.'
    return result


def evaluate(signals, frames, proposals, annotation=None, stt_predictions=None, tolerances=(0,1,2)):
    result = {'schema_version': 'kbc.evaluation.v1', 'status': 'blocked_human_review', 'source_identity': signals['asset'], 'modules': {m: blocked('No explicitly supplied human annotation module') for m in MODULES}, 'policy': {'no_auto_reference': True, 'old_baseline_labels_read': False, 'matching': 'Maximum cardinality one-to-one augmenting paths with deterministic local quality preference; not globally minimum boundary cost', 'missing_metrics': 'Omitted, never zero', 'independence': 'Seeded agreement is conditional, not independent accuracy'}}
    if annotation is None:
        return result
    try:
        check_human(annotation, signals['asset'], len(frames))
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        result['reason'] = str(exc)
        result['modules'] = {m: blocked(str(exc)) for m in MODULES}
        return result
    times = [f['time_sec'] for f in frames]+[signals['asset']['duration_sec']]
    for name in MODULES:
        module = annotation['modules'].get(name)
        if module is None:
            continue
        try:
            scope, provenance = check_module(module, len(frames))
            base = {'reviewed_scope': scope, 'seed_provenance': provenance, 'reference_kind': 'independent_human' if provenance['independent_reference'] else 'conditional_model_seeded_or_nonindependent', 'caveat': 'These metrics apply only to explicitly reviewed scope. Nonindependent references measure conditional agreement, not independent accuracy.'}
            if name in ('scenes', 'faces'):
                records = signals.get('cuts' if name == 'scenes' else 'samples')
                if not isinstance(records, list):
                    raise ValueError('missing prediction records')
                for record in records:
                    if not isinstance(record, dict):
                        raise ValueError('prediction record must be an object')
                    f = integer(record.get('frame_index'), 'prediction.frame_index')
                    if not 0 <= f < len(frames):
                        raise ValueError('negative/out-of-range predicted frame')
                    if 'time_sec' in record and abs(number(record['time_sec'], 'prediction.time_sec') - times[f]) > .002:
                        raise ValueError('prediction timestamp disagrees with native-frame timeline')
            if name == 'scenes':
                metrics = scene_metrics(module, signals, len(frames), scope, tolerances)
            elif name == 'faces':
                metrics = face_metrics(module, signals, len(frames), scope)
            elif name == 'articles':
                metrics = article_metrics(module, proposals, len(frames), scope, times)
            else:
                metrics = stt_metrics(module, stt_predictions, signals['asset'], len(frames), scope, provenance)
            result['modules'][name] = {'status': 'evaluated_scoped' if provenance['independent_reference'] else 'evaluated_conditional_agreement', **base, 'metrics': metrics}
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            # Scope/provenance are still reported for blocked modules, without metrics.
            result['modules'][name] = {**blocked(str(exc)), 'reviewed_scope': module.get('scope') if isinstance(module, dict) else None, 'seed_provenance': module.get('seed_provenance') if isinstance(module, dict) else None}
    done = sum(v['status'].startswith('evaluated') for v in result['modules'].values())
    result['status'] = 'evaluated_scoped' if done == len(MODULES) else 'partially_evaluated' if done else 'blocked_human_review'
    return result


def self_test():
    # In-memory only: never read old labels, write fixtures, or invoke a pipeline.
    assert len(match_one_to_one([0,0], [0], lambda a,b: 1)) == 1
    assert len(match_one_to_one([0], [0,0], lambda a,b: 1)) == 1
    # Augmenting path needed for maximum cardinality.
    assert len(match_one_to_one([0,1], [0,1], lambda a,b: 1 if a == 0 or b == 0 else None)) == 2
    empty = detection_counts(0, 0, [])
    assert 'precision' not in empty and 'recall' not in empty and 'f1' not in empty
    assert detection_counts(2, 0, [])['precision'] == 0
    asset = {'asset_id':'synthetic', 'source_path':'not-read', 'source_sha256':'a'*64, 'video_fps':25, 'video_origin_sec':0, 'duration_sec':.4}
    frames = [{'frame_index':i, 'time_sec':i/25} for i in range(10)]
    signals = {'asset':asset, 'cuts':[], 'samples':[{'frame_index':0, 'faces':[]}]}
    proposals = {'articles':[]}
    result = evaluate(signals, frames, proposals)
    assert result['status'] == 'blocked_human_review'
    assert all('metrics' not in m for m in result['modules'].values())
    ann = {'schema_version':'kbc.human_annotations.v1', 'source_sha256':'a'*64, 'human_review':{'review_status':'reviewed','reviewer':'synthetic test','reviewed_at':'2026-01-01T00:00:00Z','direct_original_video_audio_confirmed':True}, 'timeaxis':{'unit':'native_frame','frame_count':10,'video_origin_sec':0,'analysis_duration_sec':.4}, 'modules':{}}
    provenance = {'method':'model_assisted','independent_reference':False}
    scope = [{'start_frame_index':0,'end_frame_index_exclusive':10}]
    ann['modules']['faces'] = {'complete':True,'scope':scope,'seed_provenance':provenance,'frames':[{'frame_index':0,'complete':True,'confirmed_empty':True,'boxes':[]}]}
    r = evaluate(signals,frames,proposals,ann)
    assert r['modules']['faces']['metrics']['reference_count'] == 0
    assert 'recall' not in r['modules']['faces']['metrics']
    # This is the exact article-module contract emitted by human_review.json:
    # human completeness is explicit but independence remains FALSE.
    ann['modules']['articles'] = {'complete':True,'scope':scope,'seed_provenance':provenance,'segments':[]}
    ann['source_identity'] = asset
    r = evaluate(signals,frames,proposals,ann)
    assert r['modules']['articles']['status'] == 'evaluated_conditional_agreement'
    assert r['modules']['articles']['seed_provenance']['independent_reference'] is False
    overlap = {'articles':[{'start_frame_index':0,'end_frame_index_exclusive':6},{'start_frame_index':5,'end_frame_index_exclusive':10}]}
    r = evaluate(signals,frames,overlap,ann)
    assert r['modules']['articles']['status'] == 'blocked_human_review'
    assert 'metrics' not in r['modules']['articles']
    ann['source_sha256'] = 'b'*64
    assert evaluate(signals,frames,proposals,ann)['status'] == 'blocked_human_review'
    for bad in ([{'start_frame_index':-1,'end_frame_index_exclusive':2}], [{'start_frame_index':0,'end_frame_index_exclusive':5},{'start_frame_index':4,'end_frame_index_exclusive':6}]):
        try:
            validate_intervals(bad,10)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid intervals accepted')
    assert edit_distance('abc','adc') == 1
    print('Self-tests passed (in-memory only).')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, epilog='Machine-readable annotation and exact-coverage STT adapter schemas: --print-schema. New human_review.json exports include the explicit article annotation module after full-range completeness confirmation. They can measure conditional agreement, never automatic independent accuracy.')
    p.add_argument('--run-dir', type=Path)
    p.add_argument('--annotations', type=Path, help='Explicit HUMAN reviewed annotation JSON only; no automatic label discovery')
    p.add_argument('--scene-tolerance-frames', type=int, nargs='+', default=[0,1,2])
    p.add_argument('--print-schema', action='store_true')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args(argv)
    if args.print_schema:
        print(json.dumps(SCHEMA, ensure_ascii=False, indent=2))
        return
    if args.self_test:
        self_test()
        return
    if args.run_dir is None:
        p.error('--run-dir required unless --self-test or --print-schema')
    if any(t < 0 for t in args.scene_tolerance_frames):
        p.error('scene tolerances must be nonnegative frame counts')
    root = args.run_dir.resolve()
    if not root.is_dir():
        p.error('--run-dir must be an existing run directory')
    try:
        signals, frames, proposals, _ = load_run(root)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        output = {'schema_version':'kbc.evaluation.v1', 'status':'blocked_invalid_input', 'reason':str(exc), 'modules':{m:blocked('Invalid source/timeline/prediction input; '+str(exc), 'blocked_invalid_input') for m in MODULES}}
    else:
        annotation = None
        error = None
        if args.annotations:
            try:
                annotation_path = args.annotations.resolve()
                if any('baseline' in part.lower() for part in annotation_path.parts) or annotation_path.stem.lower().startswith('gold'):
                    raise ValueError('Legacy baseline/gold references are prohibited; supply new explicitly human-reviewed annotations')
                annotation = strict_json(annotation_path.read_text(encoding='utf-8-sig'))
                if annotation is None:
                    raise ValueError('annotation cannot be null')
            except (OSError, ValueError) as exc:
                error = str(exc)
        stt = None
        # Only the NEW run's explicit exact-coverage Whisper adapter, never any old label.
        if isinstance(annotation, dict) and isinstance(annotation.get('modules'), dict) and 'stt' in annotation['modules']:
            try:
                stt = strict_json((root/'stt_predictions.json').read_text(encoding='utf-8-sig'))
            except (OSError, ValueError):
                pass
        output = evaluate(signals, frames, proposals, annotation, stt, sorted(set(args.scene_tolerance_frames)))
        if error:
            output['reason'] = 'Explicit annotation unreadable: '+error
    output['generated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    destination = root/'evaluation.json'
    destination.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(str(destination)+' | '+output['status'])


if __name__ == '__main__':
    main()
