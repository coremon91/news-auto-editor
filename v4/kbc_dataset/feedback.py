"""Disk store for review-UI human edits.

Layout under the feedback root (git-ignored, local only)::

    <root>/<source_sha256>/events.jsonl        append-only edit events (deduplicated)
    <root>/<source_sha256>/finals/<sha>.json   byte-exact human final exports
    <root>/<source_sha256>/labels/<asset>_<reviewed_at>.json
                                               the same final converted to
                                               kbc.boundary-labels/1 (label_source=human_review)

Drafts and edit events are history, never training labels. Only a complete
human final export becomes a label, in the same format stage 1 writes, so the dataset
builder consumes both through one loader.
"""
import datetime as _dt
import json
import os
import re
import threading
from pathlib import Path

from .common import (
    DATE_RE,
    canonical_json,
    check_frame,
    check_sha256,
    json_bytes,
    sha256_bytes,
    write_once,
)
from .labels import BOUNDARY_SCHEMA, HUMAN_SCHEMA

EVENT_SCHEMA = 'kbc.review-event/1'
EVENT_KINDS = ('bounds', 'title', 'notes', 'status', 'ai_apply_title', 'ai_apply_bounds',
               'final_submit')
EVENT_ID_RE = re.compile(r'[A-Za-z0-9_.:-]{8,80}')
MAX_TEXT = 20000


def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='milliseconds')


def validate_event(event, expected_sha=None):
    if not isinstance(event, dict) or event.get('schema_version') != EVENT_SCHEMA:
        raise ValueError('schema_version must be ' + EVENT_SCHEMA)
    if not isinstance(event.get('event_id'), str) or not EVENT_ID_RE.fullmatch(event['event_id']):
        raise ValueError('event_id: 8-80 chars [A-Za-z0-9_.:-] required')
    sha = check_sha256(event.get('source_sha256'), 'source_sha256')
    if expected_sha and sha != expected_sha:
        raise ValueError('event belongs to another source video')
    if event.get('kind') not in EVENT_KINDS:
        raise ValueError('kind must be one of ' + ', '.join(EVENT_KINDS))
    if event['kind'] != 'final_submit' and not isinstance(event.get('article_id'), str):
        raise ValueError('article_id required')
    if not isinstance(event.get('client_time'), str):
        raise ValueError('client_time required')
    if len(canonical_json(event)) > MAX_TEXT:
        raise ValueError('event too large')
    return sha


class FeedbackStore:
    def __init__(self, root):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._seen = {}

    def _dir(self, sha):
        return self.root / sha

    def _ids(self, sha):
        if sha not in self._seen:
            ids = set()
            path = self._dir(sha) / 'events.jsonl'
            if path.exists():
                for line in path.read_text(encoding='utf-8').splitlines():
                    if line.strip():
                        ids.add(json.loads(line)['event_id'])
            self._seen[sha] = ids
        return self._seen[sha]

    def append_events(self, events, expected_sha=None):
        """Validate all, then append new ones durably. Returns (acked_ids, new_count).

        Re-sent events (same event_id) are acknowledged but not written twice.
        """
        checked = [(validate_event(e, expected_sha), e) for e in events]
        acked, new = [], 0
        with self._lock:
            by_sha = {}
            for sha, e in checked:
                ids = self._ids(sha)
                if e['event_id'] not in ids:
                    row = dict(e, received_at=_now())
                    by_sha.setdefault(sha, []).append(row)
                    ids.add(e['event_id'])
                acked.append(e['event_id'])
            for sha, rows in by_sha.items():
                path = self._dir(sha) / 'events.jsonl'
                path.parent.mkdir(parents=True, exist_ok=True)
                data = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows)
                with open(path, 'a', encoding='utf-8') as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                new += len(rows)
        return acked, new

    def events(self, sha):
        path = self._dir(check_sha256(sha, 'sha')) / 'events.jsonl'
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

    def save_final(self, final, asset):
        """Store a human final export and its kbc.boundary-labels/1 conversion."""
        label = final_to_label(final, asset)
        sha = label['source_sha256']
        raw = json_bytes(final)
        final_path = self._dir(sha) / 'finals' / (sha256_bytes(canonical_json(final)) + '.json')
        stamp = re.sub(r'[^0-9A-Za-z]', '', label['reviewed_at'])
        label_path = self._dir(sha) / 'labels' / f"{label['asset_id']}_{stamp}.json"
        with self._lock:
            write_once(final_path, raw)
            write_once(label_path, json_bytes(label))
        return final_path, label_path


def final_to_label(final, asset):
    """kbc.human_annotations.v1 (UI final export) -> kbc.boundary-labels/1."""
    if not isinstance(final, dict) or final.get('schema_version') != HUMAN_SCHEMA:
        raise ValueError('final must be ' + HUMAN_SCHEMA)
    if final.get('human_verified') is not True or final.get('reviewer_type') != 'human':
        raise ValueError('only human-verified final exports become labels')
    review = final.get('human_review') or {}
    if review.get('review_status') != 'reviewed' or not review.get('reviewer'):
        raise ValueError('human_review must be reviewed with a reviewer')
    sha = check_sha256(final.get('source_sha256'), 'source_sha256')
    if check_sha256(asset.get('source_sha256'), 'asset.source_sha256') != sha:
        raise ValueError('final export is for another source video')
    if not DATE_RE.fullmatch(str(asset.get('broadcast_date', ''))):
        raise ValueError('asset.broadcast_date required')
    module = (final.get('modules') or {}).get('articles') or {}
    segments = module.get('segments')
    if module.get('complete') is not True or not isinstance(segments, list) or not segments:
        raise ValueError('complete articles module required')
    articles = []
    for i, s in enumerate(segments):
        if s.get('status') != 'reviewed':
            raise ValueError(f'segment {i} not reviewed')
        articles.append({
            'article_id': s['article_id'], 'title': s.get('title', ''),
            'start_frame_index': check_frame(s.get('start_frame_index'), 'start'),
            'end_frame_index_exclusive': check_frame(s.get('end_frame_index_exclusive'), 'end'),
            'start_sec': s['start_sec'], 'end_sec': s['end_sec'],
            'confidence': None, 'needs_review': False, 'anchor': s.get('anchor'),
            'notes': s.get('notes', ''),
        })
    timeaxis = final.get('timeaxis') or {}
    return {
        'schema_version': BOUNDARY_SCHEMA,
        'asset_id': asset['asset_id'],
        'broadcast_date': asset['broadcast_date'],
        'source_url': asset.get('source_url') or f"https://www.youtube.com/watch?v={asset['asset_id']}",
        'source_sha256': sha,
        'label_source': 'human_review',
        'human_verified': True,
        'reviewer': review['reviewer'],
        'reviewed_at': review.get('reviewed_at') or _now(),
        'independent_reference': False,
        'timeaxis': {'frame_count': timeaxis.get('frame_count'),
                     'video_origin_sec': timeaxis.get('video_origin_sec', 0),
                     'analysis_duration_sec': timeaxis.get('analysis_duration_sec')},
        'final_sha256': sha256_bytes(canonical_json(final)),
        'articles': articles,
    }
