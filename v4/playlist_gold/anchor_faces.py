# -*- coding: utf-8 -*-
r"""Split anchor faces into the two news anchors (female / male) with YuNet + SFace embeddings.

    python anchor_faces.py extract --config config.json    # sample frames, detect, embed
    python anchor_faces.py cluster --config config.json    # find the 2 anchors, contact sheets
    python anchor_faces.py assign  --config config.json    # per-face labels, on-screen intervals,
                                                           # fill labels/<id>.json articles[].anchor
Models (OpenCV Zoo, place them in v4/playlist_gold/models/ or set faces.* in the config):
    face_detection_yunet_2023mar.onnx, face_recognition_sface_2021dec.onnx

Which cluster is female/male cannot be inferred from embeddings. After `cluster`, open
faces/anchor_A.jpg and anchor_B.jpg and set faces.anchor_labels {"A": "female", "B": "male"}
in the config, or pass --female-ref / --male-ref photos, then run `assign`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pg_common as pg

SCHEMA = 'kbc.anchor-faces/1'


# ---------------------------------------------------------------- pure helpers (tested)
def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def _compact(labels, emb):
    _, labels = np.unique(labels, return_inverse=True)
    cents = np.array([normalize(emb[labels == k].sum(0)) for k in range(labels.max() + 1)])
    return labels, cents


def cluster_embeddings(emb, threshold, iterations=3):
    """Greedy leader clustering, then merge close centroids and reassign. Returns labels, cents."""
    emb = normalize(emb)
    labels = np.empty(len(emb), dtype=np.int64)
    sums = []
    for i, e in enumerate(emb):
        if sums:
            sims = normalize(np.array(sums)) @ e
            j = int(np.argmax(sims))
            if sims[j] >= threshold:
                sums[j] = sums[j] + e
                labels[i] = j
                continue
        sums.append(e.copy())
        labels[i] = len(sums) - 1
    labels, cents = _compact(labels, emb)
    for _ in range(iterations):
        while len(cents) > 1:
            sims = cents @ cents.T
            np.fill_diagonal(sims, -1)
            a, b = np.unravel_index(int(np.argmax(sims)), sims.shape)
            if sims[a, b] < threshold:
                break
            labels[labels == b] = a
            labels, cents = _compact(labels, emb)
        labels, cents = _compact(np.argmax(emb @ cents.T, axis=1), emb)
    return labels, cents


def pick_anchors(labels, video_ids, count=2):
    """Anchors = clusters seen in the most broadcasts, then most often."""
    stats = []
    for k in np.unique(labels):
        mask = labels == k
        stats.append((len(set(np.asarray(video_ids)[mask])), int(mask.sum()), int(k)))
    stats.sort(reverse=True)
    return [k for _, _, k in stats[:count]]


def assign_faces(emb, anchor_centroids, threshold):
    """Return index into anchor_centroids for each face, or -1 when no anchor is close enough."""
    if len(emb) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    sims = normalize(emb) @ normalize(anchor_centroids).T
    best = np.argmax(sims, axis=1)
    score = sims[np.arange(len(sims)), best]
    return np.where(score >= threshold, best, -1), score


def presence_intervals(times, names, sample_sec, merge_gap_sec):
    """Turn per-sample anchor names into [{anchor, start_sec, end_sec}] intervals."""
    out = []
    # Skip non-anchor faces first: several faces can share one sample time, and sorting a
    # (time, None) pair against (time, 'female') would fail.
    samples = sorted(((t, n) for t, n in zip(times, names) if n is not None),
                     key=lambda pair: (pair[0], pair[1]))
    for t, name in samples:
        last = next((iv for iv in reversed(out) if iv['anchor'] == name), None)
        if last and t - last['end_sec'] <= merge_gap_sec:
            last['end_sec'] = round(t + sample_sec, 3)
        else:
            out.append({'anchor': name, 'start_sec': round(t, 3),
                        'end_sec': round(t + sample_sec, 3)})
    return sorted(out, key=lambda iv: iv['start_sec'])


def article_anchor(intervals, start, end, lead_sec=15.0):
    """Anchor with the most on-screen time in the article's opening lead_sec seconds."""
    window_end = min(end, start + lead_sec)
    totals = {}
    for iv in intervals:
        overlap = min(iv['end_sec'], window_end) - max(iv['start_sec'], start)
        if overlap > 0:
            totals[iv['anchor']] = totals.get(iv['anchor'], 0.0) + overlap
    if not totals:
        return None, totals
    return max(totals, key=totals.get), {k: round(v, 3) for k, v in totals.items()}


# ---------------------------------------------------------------- OpenCV parts (PC only)
class FaceModel:
    def __init__(self, config):
        import cv2
        self.cv2 = cv2
        faces = config['faces']
        yunet = pg.resolve(config, faces['yunet_model'])
        sface = pg.resolve(config, faces['sface_model'])
        for path in (yunet, sface):
            if not Path(path).exists():
                raise FileNotFoundError(f'Model not found: {path} (see README)')
        self.width = int(faces['detect_width'])
        self.detector = cv2.FaceDetectorYN.create(str(yunet), '', (self.width, self.width),
                                                  float(faces['score_threshold']), 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface), '')
        self.min_ratio = float(faces['min_face_width_ratio'])

    def faces(self, image):
        cv2 = self.cv2
        h, w = image.shape[:2]
        scale = self.width / w
        small = cv2.resize(image, (self.width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, found = self.detector.detect(small)
        rows = []
        for face in [] if found is None else found:
            x, y, fw, fh = (float(v) for v in face[:4])
            if fw / small.shape[1] < self.min_ratio:
                continue
            aligned = self.recognizer.alignCrop(small, face)
            feat = self.recognizer.feature(aligned).reshape(-1)
            rows.append({'bbox': [x / small.shape[1], y / small.shape[0],
                                  fw / small.shape[1], fh / small.shape[0]],
                         'score': float(face[-1]), 'embedding': feat, 'crop': aligned})
        return rows

    def embed_image(self, path):
        image = self.cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        rows = sorted(self.faces(image), key=lambda r: r['bbox'][2], reverse=True)
        if not rows:
            raise ValueError(f'No face found in reference image {path}')
        return normalize(rows[0]['embedding'])


def extract_video(model, video_path, sample_sec, out_path, log=print):
    cv2 = model.cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {video_path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30000 / 1001
    step = max(1, int(round(sample_sec * fps)))
    rec = {'frame_index': [], 'face_index': [], 'time_sec': [], 'bbox': [], 'score': [],
           'embedding': [], 'crop': []}
    index = 0
    while cap.grab():
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                for j, face in enumerate(model.faces(frame)):
                    rec['frame_index'].append(index)
                    rec['face_index'].append(j)
                    rec['time_sec'].append(index / fps)
                    rec['bbox'].append(face['bbox'])
                    rec['score'].append(face['score'])
                    rec['embedding'].append(face['embedding'])
                    rec['crop'].append(face['crop'])
            if index % (step * 300) == 0:
                log(f'  {video_path.name}: {index / fps:.0f}s, faces={len(rec["score"])}')
        index += 1
    cap.release()
    arrays = {
        'frame_index': np.array(rec['frame_index'], dtype=np.int64),
        'face_index': np.array(rec['face_index'], dtype=np.int64),
        'time_sec': np.array(rec['time_sec'], dtype=np.float64),
        'bbox': np.array(rec['bbox'], dtype=np.float32).reshape(-1, 4),
        'score': np.array(rec['score'], dtype=np.float32),
        'embedding': np.array(rec['embedding'], dtype=np.float32).reshape(-1, 128),
        'crop': np.array(rec['crop'], dtype=np.uint8).reshape(-1, 112, 112, 3),
        'fps': np.array(fps), 'sample_sec': np.array(sample_sec), 'frames_read': np.array(index),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return arrays


def contact_sheet(crops, path, columns=8, limit=48):
    import cv2
    crops = list(crops[:limit])
    if not crops:
        return
    rows = (len(crops) + columns - 1) // columns
    sheet = np.full((rows * 112, columns * 112, 3), 255, dtype=np.uint8)
    for i, crop in enumerate(crops):
        r, c = divmod(i, columns)
        sheet[r * 112:(r + 1) * 112, c * 112:(c + 1) * 112] = crop
    cv2.imwrite(str(path), sheet)


# ---------------------------------------------------------------- commands
def broadcasts(config, ids=None):
    catalog = pg.read_json(pg.data_root(config) / 'catalog.json')
    items = [v for v in catalog['videos'] if v['role'] == 'broadcast' and v.get('local_media')]
    return [v for v in items if not ids or v['video_id'] in ids]


def cmd_extract(config, ids, force):
    model = FaceModel(config)
    face_dir = pg.data_root(config) / 'faces'
    for video in broadcasts(config, ids):
        out = face_dir / f"{video['video_id']}.npz"
        if out.exists() and not force:
            print(f"skip {video['video_id']} (exists)")
            continue
        print(f"extract {video['video_id']}")
        arrays = extract_video(model, Path(video['local_media']),
                               config['faces']['sample_sec'], out)
        print(f"  faces kept: {len(arrays['score'])}")


def load_faces(config, ids=None):
    face_dir = pg.data_root(config) / 'faces'
    data = {}
    for path in sorted(face_dir.glob('*.npz')):
        if ids and path.stem not in ids:
            continue
        with np.load(path) as z:
            data[path.stem] = {k: z[k] for k in z.files}
    if not data:
        raise FileNotFoundError(f'No face files in {face_dir}; run extract first')
    return data


def load_anchor_clusters(config):
    path = pg.data_root(config) / 'faces' / 'anchors.json'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found; run `python anchor_faces.py cluster` first')
    return pg.read_json(path)['anchors']


def anchor_names(config, anchors, female_ref=None, male_ref=None):
    names = resolve_labels(config, anchors, female_ref, male_ref)
    return [names[a['key']] or f"anchor_{a['key']}" for a in anchors]


def faces_to_intervals(config, d, anchors, label_of):
    """Per-face anchor names and merged on-screen anchor intervals for one broadcast."""
    faces_cfg = config['faces']
    cents = np.array([a['centroid'] for a in anchors], dtype=np.float32)
    idx, score = assign_faces(d['embedding'], cents, faces_cfg['assign_similarity'])
    per_face = [label_of[i] if i >= 0 else None for i in idx]
    intervals = presence_intervals(d['time_sec'].tolist(), per_face, float(d['sample_sec']),
                                   faces_cfg['merge_gap_sec'])
    return per_face, score, intervals


def cmd_cluster(config, per_video=600, seed=0):
    faces_cfg = config['faces']
    data = load_faces(config)
    rng = np.random.default_rng(seed)
    emb, vids, crops = [], [], []
    for vid, d in data.items():
        n = len(d['score'])
        pick = np.sort(rng.choice(n, size=min(n, per_video), replace=False)) if n else []
        emb.append(d['embedding'][pick])
        crops.append(d['crop'][pick])
        vids += [vid] * len(pick)
    emb, crops = np.concatenate(emb), np.concatenate(crops)
    labels, cents = cluster_embeddings(emb, faces_cfg['cluster_similarity'])
    chosen = pick_anchors(labels, vids, faces_cfg['anchor_count'])
    face_dir = pg.data_root(config) / 'faces'
    anchors = []
    for key, k in zip('ABCDEFGH', chosen):
        mask = labels == k
        sims = emb[mask] @ cents[k]
        order = np.argsort(-sims)
        contact_sheet(crops[mask][order], face_dir / f'anchor_{key}.jpg')
        anchors.append({'key': key, 'label': faces_cfg['anchor_labels'].get(key),
                        'faces': int(mask.sum()),
                        'broadcasts': len(set(np.asarray(vids)[mask])),
                        'centroid': [round(float(v), 6) for v in cents[k]]})
    result = {'schema_version': 'kbc.anchor-clusters/1', 'generated_at': pg.now(),
              'faces_used': int(len(emb)), 'clusters_found': int(len(cents)),
              'anchors': anchors}
    pg.write_json(face_dir / 'anchors.json', result)
    for a in anchors:
        print(f"anchor {a['key']}: faces={a['faces']} broadcasts={a['broadcasts']} "
              f"label={a['label']} sheet={face_dir / ('anchor_' + a['key'] + '.jpg')}")
    if any(a['label'] is None for a in anchors):
        print('Set faces.anchor_labels in the config (e.g. {"A": "female", "B": "male"}) '
              'after checking the sheets, or use --female-ref/--male-ref with assign.')
    return result


def resolve_labels(config, anchors, female_ref=None, male_ref=None):
    names = {a['key']: a.get('label') or config['faces']['anchor_labels'].get(a['key'])
             for a in anchors}
    if female_ref or male_ref:
        model = FaceModel(config)
        cents = normalize([a['centroid'] for a in anchors])
        for label, ref in (('female', female_ref), ('male', male_ref)):
            if ref:
                sims = cents @ model.embed_image(ref)
                names[anchors[int(np.argmax(sims))]['key']] = label
    return names


def cmd_assign(config, female_ref=None, male_ref=None):
    root = pg.data_root(config)
    anchors = load_anchor_clusters(config)
    label_of = anchor_names(config, anchors, female_ref, male_ref)
    unnamed = [a['key'] for a, name in zip(anchors, label_of) if name.startswith('anchor_')]
    if unnamed:
        print(f'warning: anchors {unnamed} have no female/male label; using anchor_<key>')
    for vid, d in load_faces(config).items():
        per_face, score, intervals = faces_to_intervals(config, d, anchors, label_of)
        times = d['time_sec'].tolist()
        labels_path = root / 'labels' / f'{vid}.json'
        sha = None
        if labels_path.exists():
            sha = pg.read_json(labels_path).get('source_sha256')
        pg.write_json(root / 'faces' / f'{vid}.anchor_faces.json', {
            'schema_version': SCHEMA, 'asset_id': vid, 'source_sha256': sha,
            'generated_at': pg.now(), 'anchor_names': label_of,
            'sample_sec': float(d['sample_sec']), 'fps': float(d['fps']),
            'faces': [{'frame_index': int(f), 'face_index': int(j), 'time_sec': round(t, 3),
                       'bbox_normalized': [round(float(v), 4) for v in b],
                       'anchor': a, 'similarity': round(float(s), 4)}
                      for f, j, t, b, a, s in zip(d['frame_index'], d['face_index'], times,
                                                  d['bbox'], per_face, score)],
            'anchor_intervals': intervals,
        })
        if labels_path.exists():
            labels = pg.read_json(labels_path)
            for art in labels['articles']:
                art['anchor'], art['anchor_evidence_sec'] = article_anchor(
                    intervals, art['start_sec'], art['end_sec'])
            labels['anchor_source'] = 'anchor_faces.py (YuNet + SFace clustering)'
            pg.write_json(labels_path, labels)
        print(f'{vid}: faces={len(per_face)} anchor_intervals={len(intervals)}'
              f"{' (labels updated)' if labels_path.exists() else ''}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['extract', 'cluster', 'assign'])
    parser.add_argument('--config', default=str(pg.HERE / 'config.json'))
    parser.add_argument('--videos', help='comma-separated broadcast ids (extract only)')
    parser.add_argument('--force', action='store_true', help='re-extract existing files')
    parser.add_argument('--female-ref', help='photo of the female anchor')
    parser.add_argument('--male-ref', help='photo of the male anchor')
    args = parser.parse_args(argv)
    config = pg.load_config(args.config if Path(args.config).exists() else None)
    if args.command == 'extract':
        cmd_extract(config, set(args.videos.split(',')) if args.videos else None, args.force)
    elif args.command == 'cluster':
        cmd_cluster(config)
    else:
        cmd_assign(config, args.female_ref, args.male_ref)


if __name__ == '__main__':
    main()
