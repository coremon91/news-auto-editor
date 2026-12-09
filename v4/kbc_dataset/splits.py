"""Broadcast-date splits that never move once assigned.

The split file is append-only: a date assigned to train/val/test keeps that split
forever, so an evaluation (test) broadcast can never drift into training or into the
case-retrieval pool. Every video of the same broadcast date shares the date's split.
New dates are placed by a seeded hash (stable, order-independent) unless pinned.
"""
import datetime as _dt

from .common import DATE_RE, atomic_write_bytes, json_bytes, read_json, sha256_bytes

SCHEMA = 'kbc.broadcast-splits/1'
SPLITS = ('train', 'val', 'test')


class LeakError(ValueError):
    """An evaluation broadcast (or its source) appears where it must not."""


def new_split_file(seed='kbc-v4', val_ratio=0.1, test_ratio=0.1):
    if not (0 <= val_ratio < 1 and 0 <= test_ratio < 1 and val_ratio + test_ratio < 1):
        raise ValueError('ratios must be in [0,1) and sum below 1')
    return {'schema_version': SCHEMA, 'seed': seed, 'val_ratio': val_ratio,
            'test_ratio': test_ratio, 'assignments': {}}


def load_split_file(path):
    doc = read_json(path)
    if doc.get('schema_version') != SCHEMA or not isinstance(doc.get('assignments'), dict):
        raise ValueError(f'{path}: not a {SCHEMA} file')
    for date, row in doc['assignments'].items():
        if not DATE_RE.fullmatch(date) or row.get('split') not in SPLITS:
            raise ValueError(f'{path}: invalid assignment for {date!r}')
    return doc


def save_split_file(path, doc):
    atomic_write_bytes(path, json_bytes(doc))


def hash_split(seed, date, val_ratio, test_ratio):
    u = int(sha256_bytes(f'{seed}:{date}'.encode()), 16) / float(1 << 256)
    if u < test_ratio:
        return 'test'
    if u < test_ratio + val_ratio:
        return 'val'
    return 'train'


def assign(doc, labels, pins=None, now=None):
    """Assign every label's broadcast date; returns {date: split}. Mutates ``doc``.

    ``pins`` ({date: split}) may set a split only for dates not yet assigned; trying to
    change an existing assignment raises (append-only policy).
    """
    pins = dict(pins or {})
    for date, split in pins.items():
        if not DATE_RE.fullmatch(date) or split not in SPLITS:
            raise ValueError(f'invalid pin {date}={split}')
    stamp = now or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')
    table = doc['assignments']
    for date, split in pins.items():
        if date in table and table[date]['split'] != split:
            raise ValueError(f'{date} is already {table[date]["split"]}; splits never move')
    for label in sorted(labels, key=lambda x: x['broadcast_date']):
        date = label['broadcast_date']
        if date not in table:
            split = pins.get(date) or hash_split(doc['seed'], date, doc['val_ratio'],
                                                  doc['test_ratio'])
            table[date] = {'split': split, 'assigned_at': stamp,
                           'method': 'pinned' if date in pins else 'seeded_hash',
                           'asset_ids': [], 'source_sha256': [], 'clip_video_ids': []}
        row = table[date]
        clips = {a['clip_video_id'] for a in label['articles'] if a.get('clip_video_id')}
        row['clip_video_ids'] = sorted(set(row.get('clip_video_ids', [])) | clips)
        if label['asset_id'] not in row['asset_ids']:
            row['asset_ids'] = sorted(row['asset_ids'] + [label['asset_id']])
        if label['source_sha256'] not in row['source_sha256']:
            row['source_sha256'] = sorted(row['source_sha256'] + [label['source_sha256']])
    return {date: row['split'] for date, row in table.items()}


def protected_identity(doc):
    """Dates, video ids (full + clips) and source hashes of every test broadcast ever assigned."""
    dates, ids, hashes = set(), set(), set()
    for date, row in doc['assignments'].items():
        if row['split'] == 'test':
            dates.add(date)
            ids.update(row.get('asset_ids', []))
            ids.update(row.get('clip_video_ids', []))
            hashes.update(row.get('source_sha256', []))
    return dates, ids, hashes


def _identities(label):
    ids = {label['asset_id']}
    ids.update(a['clip_video_id'] for a in label['articles'] if a.get('clip_video_id'))
    return ids


def check_no_leak(doc, labels_by_split):
    """Raise LeakError if any non-test label shares a date, video id or source hash
    with a test broadcast (recorded in the split file or present in this build)."""
    dates, ids, hashes = protected_identity(doc)
    for label in labels_by_split.get('test', []):
        dates.add(label['broadcast_date'])
        ids.update(_identities(label))
        hashes.add(label['source_sha256'])
    for split in ('train', 'val'):
        for label in labels_by_split.get(split, []):
            where = f"{split} broadcast {label['broadcast_date']}/{label['asset_id']}"
            if label['broadcast_date'] in dates:
                raise LeakError(where + ' shares a date with an evaluation broadcast')
            if label['source_sha256'] in hashes:
                raise LeakError(where + ' shares a source sha256 with an evaluation broadcast')
            overlap = _identities(label) & ids
            if overlap:
                raise LeakError(where + ' shares video ids with evaluation: ' +
                                ', '.join(sorted(overlap)))


def retrieval_pool(doc, labels, target=None):
    """Labels allowed in the past-case retrieval index (train only).

    Test and val broadcasts are always excluded; with ``target`` (a label being
    edited/evaluated) its date, source hash and video ids are excluded too.
    """
    dates, ids, hashes = protected_identity(doc)
    if target is not None:
        dates.add(target['broadcast_date'])
        ids.update(_identities(target))
        hashes.add(target['source_sha256'])
    pool = []
    for label in labels:
        row = doc['assignments'].get(label['broadcast_date'])
        if row is None or row['split'] != 'train' or not label.get('trainable', True):
            continue
        if (label['broadcast_date'] in dates or label['source_sha256'] in hashes
                or _identities(label) & ids):
            continue
        pool.append(label)
    return pool
