"""Build a pinned, versioned training dataset.

    python -m kbc_dataset.build --inputs inputs.json --splits splits/broadcast_splits.json \
        --out datasets [--pin 2026-10-28=val] [--window-sec 360 --stride-sec 240]

inputs.json (paths relative to the file)::

    {"broadcasts": [{"label": "labels/l8kl_k2YpoY.json", "signals": ".../signals.json",
                     "stt": ".../stt_aligned.json", "anchors": ".../anchors.json"}]}

Output: <out>/<version_id>/{train,val,test}.jsonl, retrieval_pool.json, manifest.json.
version_id is derived from content hashes only (labels, evidence, code, settings), so
the same inputs always give the same version and an existing version is never rewritten.
"""
import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

from . import examples, splits
from .common import canonical_json, json_bytes, read_json, sha256_bytes, sha256_file, write_once
from .evidence import load_evidence
from .labels import load_label

MANIFEST_SCHEMA = 'kbc.dataset-manifest/1'
PACKAGE_DIR = Path(__file__).resolve().parent
PRIORITY = {'human_review': 2, 'audio_match': 1}


def code_fingerprint():
    files = sorted(PACKAGE_DIR.glob('*.py'))
    return sha256_bytes(b''.join(f.name.encode() + b'\0' + f.read_bytes() for f in files))


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PACKAGE_DIR, capture_output=True,
                               text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_inputs(path):
    path = Path(path)
    doc = read_json(path)
    base = path.parent
    entries = []
    for i, row in enumerate(doc.get('broadcasts', [])):
        def p(key, required=True):
            value = row.get(key)
            if not value:
                if required:
                    raise ValueError(f'{path}: broadcasts[{i}].{key} required')
                return None
            return (base / value).resolve()
        entries.append({'label': p('label'), 'signals': p('signals'), 'stt': p('stt'),
                        'anchors': p('anchors', required=False)})
    return entries


def collect(entries):
    """Load labels+evidence, keep the best label per source, report the rest."""
    chosen, skipped = {}, []
    for entry in entries:
        ev = load_evidence(entry['signals'], entry['stt'], entry['anchors'])
        label = load_label(entry['label'], asset=ev.asset)
        if label['source_sha256'] != ev.source_sha256:
            raise ValueError(f"{entry['label']}: label source_sha256 differs from evidence")
        key = label['source_sha256']
        if key in chosen:
            old = chosen[key][0]
            if PRIORITY[label['label_source']] == PRIORITY[old['label_source']]:
                raise ValueError(f"two {label['label_source']} labels for {label['asset_id']}")
            if PRIORITY[label['label_source']] < PRIORITY[old['label_source']]:
                skipped.append(_summary(label, None, 0) | {'superseded_by': old['label_sha256']})
                continue
            skipped.append(_summary(old, None, 0) | {'superseded_by': label['label_sha256']})
        chosen[key] = (label, ev)
    return list(chosen.values()), skipped


def _summary(label, ev, count, split=None):
    return {
        'broadcast_date': label['broadcast_date'], 'asset_id': label['asset_id'],
        'source_url': label['source_url'], 'source_sha256': label['source_sha256'],
        'split': split,
        'label': {'file': Path(label['label_path']).name, 'sha256': label['label_sha256'],
                  'label_source': label['label_source'],
                  'human_verified': label['human_verified']},
        'evidence': [{'role': f['role'], 'file': Path(f['path']).name, 'sha256': f['sha256']}
                     for f in (ev.files if ev else [])],
        'articles': len(label['articles']),
        'clip_video_ids': sorted({a['clip_video_id'] for a in label['articles']
                                  if a.get('clip_video_id')}),
        'trainable': label['trainable'], 'exclusion_reasons': label['exclusion_reasons'],
        'records': count,
    }


def build(entries, split_doc, out_root, pins=None, window_sec=360.0, stride_sec=240.0, now=None):
    pairs, superseded = collect(entries)
    usable = [(lb, ev) for lb, ev in pairs if lb['trainable']]
    excluded = [_summary(lb, ev, 0) for lb, ev in pairs if not lb['trainable']]
    table = splits.assign(split_doc, [lb for lb, _ in usable], pins=pins, now=now)
    by_split = {name: [] for name in splits.SPLITS}
    for lb, ev in usable:
        by_split[table[lb['broadcast_date']]].append((lb, ev))
    splits.check_no_leak(split_doc, {k: [lb for lb, _ in v] for k, v in by_split.items()})

    files, broadcasts, payloads = {}, [], {}
    for name in splits.SPLITS:
        lines = []
        for lb, ev in sorted(by_split[name], key=lambda x: (x[0]['broadcast_date'], x[0]['asset_id'])):
            recs = examples.build_records(lb, ev, name, window_sec, stride_sec)
            lines += [json.dumps(r, ensure_ascii=False, allow_nan=False) for r in recs]
            broadcasts.append(_summary(lb, ev, len(recs), name))
        data = ('\n'.join(lines) + '\n').encode('utf-8') if lines else b''
        payloads[f'{name}.jsonl'] = data
        files[f'{name}.jsonl'] = {'sha256': sha256_bytes(data), 'records': len(lines)}

    pool = splits.retrieval_pool(split_doc, [lb for lb, _ in usable])
    retrieval = {'schema_version': 'kbc.retrieval-pool/1',
                 'policy': 'train broadcasts only; val/test dates, video ids and source hashes excluded',
                 'broadcasts': [{'broadcast_date': lb['broadcast_date'], 'asset_id': lb['asset_id'],
                                 'source_sha256': lb['source_sha256'],
                                 'label_sha256': lb['label_sha256']} for lb in pool]}
    payloads['retrieval_pool.json'] = json_bytes(retrieval)
    files['retrieval_pool.json'] = {'sha256': sha256_bytes(payloads['retrieval_pool.json'])}

    content = {
        'schema_version': MANIFEST_SCHEMA,
        'format': 'chat_messages_jsonl',
        'compatible_models': ['Qwen', 'NVIDIA Nemotron'],
        'prompt_version': examples.PROMPT_VERSION,
        'builder_code_sha256': code_fingerprint(),
        'settings': {'window_sec': window_sec, 'stride_sec': stride_sec},
        'split_policy': {'seed': split_doc['seed'], 'val_ratio': split_doc['val_ratio'],
                         'test_ratio': split_doc['test_ratio'], 'unit': 'broadcast_date',
                         'append_only': True},
        'broadcasts': broadcasts, 'excluded': excluded, 'superseded': superseded,
        'files': files,
    }
    version = 'kbcds-' + sha256_bytes(canonical_json(content))[:12]
    manifest = dict(content, dataset_version=version,
                    created_at=now or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds'),
                    git_commit=git_commit())
    out_dir = Path(out_root) / version
    existing = out_dir / 'manifest.json'
    if existing.exists():
        old = read_json(existing)
        if old.get('dataset_version') != version:
            raise FileExistsError(f'{existing} belongs to another version')
        for name, meta in files.items():
            if sha256_file(out_dir / name) != meta['sha256']:
                raise FileExistsError(f'{out_dir / name} was modified after version {version}')
        return version, out_dir, old, False
    for name, data in payloads.items():
        write_once(out_dir / name, data)
    write_once(existing, json_bytes(manifest))
    return version, out_dir, manifest, True


def parse_pins(values):
    pins = {}
    for v in values or []:
        date, _, split = v.partition('=')
        pins[date] = split
    return pins


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', required=True, type=Path)
    ap.add_argument('--splits', required=True, type=Path, help='append-only split file (created if missing)')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--pin', action='append', help='DATE=train|val|test for a not-yet-assigned date')
    ap.add_argument('--seed', default='kbc-v4')
    ap.add_argument('--val-ratio', type=float, default=0.1)
    ap.add_argument('--test-ratio', type=float, default=0.1)
    ap.add_argument('--window-sec', type=float, default=360.0)
    ap.add_argument('--stride-sec', type=float, default=240.0)
    ap.add_argument('--whole-broadcast', action='store_true', help='one record per broadcast')
    a = ap.parse_args(argv)
    if a.splits.exists():
        doc = splits.load_split_file(a.splits)
    else:
        doc = splits.new_split_file(a.seed, a.val_ratio, a.test_ratio)
    window = None if a.whole_broadcast else a.window_sec
    version, out_dir, manifest, created = build(load_inputs(a.inputs), doc, a.out,
                                                parse_pins(a.pin), window, a.stride_sec)
    splits.save_split_file(a.splits, doc)
    counts = {k: v.get('records') for k, v in manifest['files'].items() if k.endswith('.jsonl')}
    print(json.dumps({'dataset_version': version, 'path': str(out_dir), 'created': created,
                      'records': counts, 'excluded': len(manifest['excluded'])}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
