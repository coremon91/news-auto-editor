"""Machine evidence for one broadcast on the original PTS time axis.

Sources (all must carry the same source_sha256 as the label):
- signals.json (kbc.refined-signals/1): PySceneDetect cuts, YuNet face locations.
- stt json (kbc.stt/1, e.g. stt_aligned.json): Whisper sentences.
- anchors json (kbc.anchor-faces/1, optional, from stage 1): faces classified as the
  female or male anchor. Without it every anchor value is ``None`` (unknown).
All of this is unreviewed model output and is only used as model *input*, never as label.
"""
from bisect import bisect_left, bisect_right
from pathlib import Path

from .common import check_number, check_sha256, read_json, sha256_file

ANCHOR_SCHEMA = 'kbc.anchor-faces/1'


def _round(x, nd=3):
    return round(float(x), nd)


class Evidence:
    def __init__(self, asset, sentences, cuts, faces, anchors, files):
        self.asset = asset
        self.sentences = sorted(sentences, key=lambda s: s['start_sec'])
        self.cuts = sorted(cuts, key=lambda c: c['time_sec'])
        self.faces = sorted(faces, key=lambda f: f['time_sec'])
        self.anchors = sorted(anchors, key=lambda a: a['time_sec'])
        self.files = files  # [{role, path, sha256}]
        self._cut_t = [c['time_sec'] for c in self.cuts]
        self._face_t = [f['time_sec'] for f in self.faces]
        self._anchor_t = [a['time_sec'] for a in self.anchors]

    @property
    def source_sha256(self):
        return self.asset['source_sha256']

    @property
    def duration_sec(self):
        return float(self.asset['duration_sec'])

    def sentences_in(self, start, end):
        """Sentences overlapping [start, end)."""
        return [s for s in self.sentences if s['end_sec'] > start and s['start_sec'] < end]

    def cuts_in(self, start, end):
        return self.cuts[bisect_left(self._cut_t, start):bisect_left(self._cut_t, end)]

    def faces_in(self, start, end):
        return self.faces[bisect_left(self._face_t, start):bisect_left(self._face_t, end)]

    def anchors_in(self, start, end):
        return self.anchors[bisect_left(self._anchor_t, start):bisect_left(self._anchor_t, end)]

    def anchor_near(self, t, before=0.0, after=10.0):
        """Majority anchor among classified faces within [t-before, t+after]; None if none."""
        lo = bisect_left(self._anchor_t, t - before)
        hi = bisect_right(self._anchor_t, t + after)
        votes = {}
        for a in self.anchors[lo:hi]:
            if a['anchor']:
                votes[a['anchor']] = votes.get(a['anchor'], 0) + 1
        if not votes:
            return None
        best = max(votes.values())
        winners = sorted(k for k, v in votes.items() if v == best)
        return winners[0] if len(winners) == 1 else None


def _sentences(stt):
    rows = stt.get('sentences') or stt.get('raw_segments') or stt.get('segments')
    if not isinstance(rows, list):
        raise ValueError('stt: sentences/raw_segments list required')
    offset = float(stt.get('stt_to_video_offset_sec') or 0.0)
    out = []
    for i, r in enumerate(rows):
        text = (r.get('text') or '').strip()
        if not text:
            continue
        s = check_number(r.get('start_sec', r.get('start')), f'stt[{i}].start') + offset
        e = check_number(r.get('end_sec', r.get('end')), f'stt[{i}].end') + offset
        out.append({'start_sec': _round(s), 'end_sec': _round(max(s, e)), 'text': text})
    return out


def _faces(signals):
    out = []
    for sample in signals.get('samples', []):
        faces = sample.get('faces') or []
        if not faces:
            continue
        out.append({
            'frame_index': sample.get('frame_index'),
            'time_sec': _round(sample['time_sec']),
            'faces': [{'center': [_round(v) for v in f['center_normalized']],
                       'size': [_round(v) for v in f['size_normalized']],
                       'score': _round(f.get('score', 0.0))} for f in faces],
        })
    return out


def _anchors(doc, sha):
    if doc.get('schema_version') != ANCHOR_SCHEMA:
        raise ValueError('anchors: schema_version must be ' + ANCHOR_SCHEMA)
    if check_sha256(doc.get('source_sha256'), 'anchors.source_sha256') != sha:
        raise ValueError('anchors: source_sha256 does not match')
    out = []
    for i, f in enumerate(doc.get('faces', [])):
        anchor = f.get('anchor')
        if anchor is not None and not isinstance(anchor, str):
            raise ValueError(f'anchors.faces[{i}].anchor must be a string or null')
        if anchor not in ('female', 'male'):
            anchor = None  # unnamed clusters ("anchor_A") or non-anchor faces
        row = {'time_sec': _round(check_number(f.get('time_sec'), f'anchors.faces[{i}].time_sec', 0)),
               'anchor': anchor}
        bbox = f.get('bbox_normalized')
        if bbox and len(bbox) == 4:
            x, y, w, h = (float(v) for v in bbox)
            row['center'] = [_round(x + w / 2), _round(y + h / 2)]
            row['size'] = [_round(w), _round(h)]
        out.append(row)
    return out


def load_evidence(signals_path, stt_path, anchors_path=None):
    signals = read_json(signals_path)
    asset = signals.get('asset')
    if not isinstance(asset, dict):
        raise ValueError(f'{signals_path}: signals.asset required')
    sha = check_sha256(asset.get('source_sha256'), 'signals.asset.source_sha256')
    asset = dict(asset, source_sha256=sha)
    check_number(asset.get('duration_sec'), 'asset.duration_sec', 0)
    stt = read_json(stt_path)
    if check_sha256(stt.get('source_sha256'), 'stt.source_sha256') != sha:
        raise ValueError(f'{stt_path}: source_sha256 does not match signals')
    cuts = [{'frame_index': c['frame_index'], 'time_sec': _round(c['time_sec'])}
            for c in signals.get('cuts', [])]
    files = [{'role': 'signals', 'path': str(Path(signals_path)), 'sha256': sha256_file(signals_path)},
             {'role': 'stt', 'path': str(Path(stt_path)), 'sha256': sha256_file(stt_path)}]
    anchors = []
    if anchors_path:
        anchors = _anchors(read_json(anchors_path), sha)
        files.append({'role': 'anchors', 'path': str(Path(anchors_path)),
                      'sha256': sha256_file(anchors_path)})
    return Evidence(asset, _sentences(stt), cuts, _faces(signals), anchors, files)
