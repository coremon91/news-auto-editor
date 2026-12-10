"""Load article-boundary ground truth into one normalized form.

Accepted inputs
- ``kbc.boundary-labels/1``: stage-1 automatic labels (one file per broadcast) and
  human-review labels written by :mod:`kbc_dataset.feedback`.
- ``kbc.human_annotations.v1``: the existing review-UI final export
  (e.g. records/2026-10-28/final/human_review_simple.json). It carries no video id,
  date or URL, so an ``asset`` dict (signals.json ``asset``) must be supplied.

Normalized label (``kbc.broadcast-label/1``)::

    {asset_id, broadcast_date, source_url, source_sha256, label_source, human_verified,
     frame_count, label_path, label_sha256, trainable, exclusion_reasons, articles:[...]}

Each article has article_id, title, start_frame_index, end_frame_index_exclusive,
start_sec, end_sec, anchor (female/male/None), confidence, needs_review, clip_video_id.
"""
from pathlib import Path

from .common import DATE_RE, check_frame, check_number, check_sha256, read_json, sha256_file

BOUNDARY_SCHEMA = 'kbc.boundary-labels/1'
HUMAN_SCHEMA = 'kbc.human_annotations.v1'
NORMALIZED_SCHEMA = 'kbc.broadcast-label/1'
ANCHORS = ('female', 'male')
LABEL_SOURCES = ('audio_match', 'human_review')


def _anchor(value, name):
    """female/male pass through; unnamed clusters (e.g. "anchor_A") count as unknown."""
    if value is None or value in ANCHORS:
        return value
    if isinstance(value, str):
        return None
    raise ValueError(f'{name}: anchor must be a string or null')


def _article(raw, i, frame_count):
    name = f'articles[{i}]'
    if not isinstance(raw, dict):
        raise ValueError(name + ': object required')
    article_id = raw.get('article_id')
    if not isinstance(article_id, str) or not article_id.strip():
        raise ValueError(name + '.article_id required')
    title = raw.get('title', '')
    if not isinstance(title, str):
        raise ValueError(name + '.title must be a string')
    s = check_frame(raw.get('start_frame_index'), name + '.start_frame_index')
    e = check_frame(raw.get('end_frame_index_exclusive'), name + '.end_frame_index_exclusive')
    if s >= e:
        raise ValueError(name + ': start must be before exclusive end')
    if frame_count is not None and e > frame_count:
        raise ValueError(name + ': end beyond timeaxis.frame_count')
    start_sec = check_number(raw.get('start_sec'), name + '.start_sec', 0)
    end_sec = check_number(raw.get('end_sec'), name + '.end_sec', 0)
    if start_sec >= end_sec:
        raise ValueError(name + ': start_sec must be before end_sec')
    confidence = raw.get('confidence')
    if confidence is not None:
        confidence = check_number(confidence, name + '.confidence', 0)
        if confidence > 1:
            raise ValueError(name + '.confidence must be within 0..1')
    needs_review = raw.get('needs_review', False)
    if not isinstance(needs_review, bool):
        raise ValueError(name + '.needs_review must be boolean')
    flags = raw.get('match_flags', [])
    if not isinstance(flags, list) or not all(isinstance(x, str) for x in flags):
        raise ValueError(name + '.match_flags must be a list of strings')
    return {
        'article_id': article_id,
        'title': title,
        'start_frame_index': s,
        'end_frame_index_exclusive': e,
        'start_sec': start_sec,
        'end_sec': end_sec,
        'anchor': _anchor(raw.get('anchor'), name + '.anchor'),
        'confidence': confidence,
        'needs_review': needs_review,
        'match_flags': flags,
        'clip_video_id': raw.get('clip_video_id'),
        'clip_title': raw.get('clip_title'),
    }


def _check_order(articles):
    previous_end = -1
    seen = set()
    for a in articles:
        if a['article_id'] in seen:
            raise ValueError('duplicate article_id ' + a['article_id'])
        seen.add(a['article_id'])
        if a['start_frame_index'] < previous_end:
            raise ValueError(a['article_id'] + ': overlaps previous article or out of order')
        previous_end = a['end_frame_index_exclusive']


def _finish(label, path):
    _check_order(label['articles'])
    reasons = []
    if not label['articles']:
        reasons.append('no articles')
    pending = [a['article_id'] for a in label['articles'] if a['needs_review']]
    if pending:
        reasons.append('articles need human review: ' + ', '.join(pending))
    label['trainable'] = not reasons
    label['exclusion_reasons'] = reasons
    label['label_path'] = str(path)
    label['label_sha256'] = sha256_file(path)
    label['schema_version'] = NORMALIZED_SCHEMA
    return label


def _from_boundary(doc, path):
    for key in ('asset_id', 'broadcast_date', 'source_url', 'label_source'):
        if not isinstance(doc.get(key), str) or not doc[key].strip():
            raise ValueError(key + ' required')
    if not DATE_RE.fullmatch(doc['broadcast_date']):
        raise ValueError('broadcast_date must be YYYY-MM-DD')
    if doc['label_source'] not in LABEL_SOURCES:
        raise ValueError('label_source must be one of ' + ', '.join(LABEL_SOURCES))
    if not isinstance(doc.get('human_verified'), bool):
        raise ValueError('human_verified must be boolean')
    timeaxis = doc.get('timeaxis') or {}
    frame_count = timeaxis.get('frame_count')
    if frame_count is not None:
        frame_count = check_frame(frame_count, 'timeaxis.frame_count')
        if timeaxis.get('frame_count_estimated'):
            frame_count = None  # estimated from duration × fps: not a hard bound
    raw = doc.get('articles')
    if not isinstance(raw, list):
        raise ValueError('articles list required')
    return _finish({
        'asset_id': doc['asset_id'],
        'broadcast_date': doc['broadcast_date'],
        'source_url': doc['source_url'],
        'source_sha256': check_sha256(doc.get('source_sha256'), 'source_sha256'),
        'label_source': doc['label_source'],
        'human_verified': doc['human_verified'],
        'frame_count': timeaxis.get('frame_count'),
        'articles': [_article(a, i, frame_count) for i, a in enumerate(raw)],
    }, path)


def _from_human(doc, path, asset):
    if asset is None:
        raise ValueError(HUMAN_SCHEMA + ' needs asset metadata (signals.json asset)')
    if doc.get('human_verified') is not True or doc.get('reviewer_type') != 'human':
        raise ValueError('human annotations must be human_verified final exports')
    review = doc.get('human_review') or {}
    if review.get('review_status') != 'reviewed':
        raise ValueError('human_review.review_status must be reviewed')
    sha = check_sha256(doc.get('source_sha256'), 'source_sha256')
    if check_sha256(asset.get('source_sha256'), 'asset.source_sha256') != sha:
        raise ValueError('asset source_sha256 does not match annotations')
    module = (doc.get('modules') or {}).get('articles') or {}
    if module.get('complete') is not True:
        raise ValueError('articles module must be complete')
    segments = module.get('segments')
    if not isinstance(segments, list):
        raise ValueError('modules.articles.segments required')
    for i, seg in enumerate(segments):
        if seg.get('status') != 'reviewed':
            raise ValueError(f'segments[{i}] not reviewed')
    timeaxis = doc.get('timeaxis') or {}
    frame_count = timeaxis.get('frame_count')
    url = asset.get('source_url') or f"https://www.youtube.com/watch?v={asset['asset_id']}"
    return _finish({
        'asset_id': asset['asset_id'],
        'broadcast_date': asset['broadcast_date'],
        'source_url': url,
        'source_sha256': sha,
        'label_source': 'human_review',
        'human_verified': True,
        'frame_count': frame_count,
        'articles': [_article(a, i, frame_count) for i, a in enumerate(segments)],
    }, path)


def load_label(path, asset=None):
    path = Path(path)
    doc = read_json(path)
    if not isinstance(doc, dict):
        raise ValueError(f'{path}: JSON object required')
    schema = doc.get('schema_version')
    try:
        if schema == BOUNDARY_SCHEMA:
            return _from_boundary(doc, path)
        if schema == HUMAN_SCHEMA:
            return _from_human(doc, path, asset)
    except ValueError as exc:
        raise ValueError(f'{path}: {exc}') from None
    raise ValueError(f'{path}: unsupported schema_version {schema!r}')
