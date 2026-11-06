# -*- coding: utf-8 -*-
r"""Native-frame PTS-preserving scene/face-location signals for 2026-10-28.

Usage: .venv-stt\Scripts\python.exe refine_signals.py --out-dir NEW_DIR --yunet MODEL.onnx
No training, identity recognition, gold input, downloads, or baseline writes.
Incomplete runs restart both passes. Only validated completed runs resume.
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
from fractions import Fraction
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
BASELINE_ASSET = ROOT / 'runs' / 'baseline_20261103' / 'assets' / 'l8kl_k2YpoY'
ASSET_ID = 'l8kl_k2YpoY'
SCHEMA = 'kbc.refined-signals/1'
FLAGS = {'training': False, 'identity_recognition': False, 'human_verified': False}
RESIZE = (640, 360)
ADAPTIVE = {'adaptive_threshold': 3.0, 'min_scene_len': 15,
            'window_width': 2, 'min_content_val': 15.0,
            'luma_only': False, 'kernel_size': None}
YUNET = {'score_threshold': 0.9, 'nms_threshold': 0.3, 'top_k': 5000}


def now():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def within(path, directory):
    try:
        Path(path).resolve().relative_to(Path(directory).resolve())
        return True
    except ValueError:
        return False


def progress(out, stage, **extra):
    row = {'at': now(), 'stage': stage, **FLAGS, **extra}
    write_json(out / 'progress.json', row)
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def check_stt(asset, stt):
    if stt.get('asset_id') != asset['asset_id']:
        raise ValueError('STT asset_id mismatch')
    if stt.get('source_sha256') != asset['source_sha256']:
        raise ValueError('STT source hash mismatch')
    if not asset.get('time_axis') or stt.get('time_axis') != asset['time_axis']:
        raise ValueError('Unrecognized STT time axis: explicit alignment review required')
    offset = finite_number(stt.get('stt_to_video_offset_sec'), 'stt_to_video_offset_sec')
    # Same video-relative axis plus a nonzero offset is contradictory.
    if offset != 0.0:
        raise ValueError('Same-axis STT has nonzero offset; refusing a blind timestamp shift')
    duration = finite_number(asset['duration_sec'], 'asset.duration_sec')
    for key in ('words', 'raw_segments'):
        if not isinstance(stt.get(key), list):
            raise ValueError(f'Missing STT {key}')
        for row in stt[key]:
            start = finite_number(row.get('start_sec'), f'{key}.start_sec')
            end = finite_number(row.get('end_sec'), f'{key}.end_sec')
            if not 0 <= start <= end <= duration + 0.25:
                raise ValueError(f'STT {key} outside declared video axis')
    return {'time_axis': stt['time_axis'], 'stt_to_video_offset_sec': offset,
            'offset_applied_sec': 0.0, 'timestamps_modified': False,
            'validation': 'matching source hash and video-relative axis; explicit zero offset',
            'mapping_rule': 'video_time_sec = stt_time_sec + stt_to_video_offset_sec',
            'human_verified': False}


def detector_position(method, frame_index, fps, FrameTimecode):
    # PySceneDetect 0.6 uses frame_num:int; newer releases use timecode.
    parameter = next(iter(inspect.signature(method).parameters))
    return FrameTimecode(frame_index, fps=fps) if parameter == 'timecode' else frame_index


def cut_index(value):
    if hasattr(value, 'get_frames'):
        return int(value.get_frames())
    if isinstance(value, bool):
        raise ValueError('Invalid cut index')
    result = int(value)
    if result != value:
        raise ValueError(f'Noninteger cut index: {value!r}')
    return result


def stamp(frame, index, origin):
    if frame.pts is None or frame.time_base is None:
        raise ValueError(f'Frame {index} has no source PTS/time_base; no FPS fallback allowed')
    base = Fraction(frame.time_base)
    source = frame.pts * base
    relative = source - origin
    return {'frame_index': index, 'pts': int(frame.pts),
            'time_base_num': base.numerator, 'time_base_den': base.denominator,
            'source_pts_sec': float(source), 'time_sec': float(relative),
            'time_sec_numerator': relative.numerator, 'time_sec_denominator': relative.denominator}


def open_video(av, source, threads):
    container = av.open(str(source))
    if not container.streams.video:
        container.close()
        raise ValueError('Source has no video stream')
    stream = container.streams.video[0]
    stream.codec_context.thread_count = threads
    stream.thread_type = 'FRAME'
    return container


def first_pass(av, cv2, AdaptiveDetector, FrameTimecode, source, origin, fps, threads, out):
    detector = AdaptiveDetector(**ADAPTIVE)
    timeline, pending_cuts = [], []
    start = time.monotonic()
    use_timecode = next(iter(inspect.signature(detector.process_frame).parameters)) == 'timecode'
    progress(out, 'detect_cuts', decoded_frames=0)
    with open_video(av, source, threads) as container:
        for index, frame in enumerate(container.decode(video=0)):
            row = stamp(frame, index, origin)
            if index == 0 and abs(row['time_sec']) > 1e-8:
                raise ValueError('First video PTS does not match asset.video_origin_sec')
            if timeline and row['time_sec'] < timeline[-1]['time_sec']:
                raise ValueError('Non-monotonic decoded source PTS')
            timeline.append(row)
            # Every native decoded frame participates. Only spatial resizing occurs.
            image = frame.to_ndarray(format='bgr24')
            small = cv2.resize(image, RESIZE, interpolation=cv2.INTER_AREA)
            position = FrameTimecode(index, fps=fps) if use_timecode else index
            pending_cuts.extend(cut_index(cut) for cut in detector.process_frame(position, small))
            if (index + 1) % 1000 == 0:
                progress(out, 'detect_cuts', decoded_frames=index + 1, time_sec=row['time_sec'],
                         emitted_cut_count=len(pending_cuts), elapsed_sec=time.monotonic() - start)
    if not timeline:
        raise ValueError('No decoded video frames')
    # Events can refer to earlier frames due to AdaptiveDetector lookahead.
    # Never timestamp an event using the frame at which it was emitted.
    position = detector_position(detector.post_process, len(timeline) - 1, fps, FrameTimecode)
    pending_cuts.extend(cut_index(cut) for cut in detector.post_process(position))
    indices = sorted(set(pending_cuts))
    if any(index < 0 or index >= len(timeline) for index in indices):
        raise ValueError('Detector emitted an out-of-range native frame index')
    cuts = [{'cut_id': f'cut_{number:06d}', 'frame_index': index,
             'time_sec': timeline[index]['time_sec']}
            for number, index in enumerate(indices, 1)]
    progress(out, 'detect_cuts_complete', decoded_frames=len(timeline), cuts=len(cuts),
             event_buffer_length=int(detector.event_buffer_length),
             elapsed_sec=time.monotonic() - start)
    return timeline, cuts


def select_samples(timeline, cuts):
    times = [row['time_sec'] for row in timeline]
    selected = {}

    def nearest(target):
        right = bisect.bisect_left(times, target)
        if right == 0:
            return 0
        if right == len(times):
            return len(times) - 1
        return right - 1 if target - times[right - 1] <= times[right] - target else right

    def add(index, reason, cut_id=None):
        item = selected.setdefault(index, {'near_cut_ids': set(), 'selection_reasons': []})
        if cut_id:
            item['near_cut_ids'].add(cut_id)
        item['selection_reasons'].append(reason)

    add(0, {'kind': 'beginning'})
    add(len(times) - 1, {'kind': 'end'})
    for tick in range(math.floor(times[-1] / 5.0) + 1):
        target = tick * 5.0
        add(nearest(target), {'kind': 'regular', 'target_time_sec': target})
    for cut in cuts:
        for offset in (-0.5, 0.0, 0.5):
            target = cut['time_sec'] + offset
            index = cut['frame_index'] if offset == 0 else nearest(target)
            add(index, {'kind': 'cut_context', 'cut_id': cut['cut_id'],
                        'offset_sec': offset, 'target_time_sec': target}, cut['cut_id'])
    for item in selected.values():
        item['near_cut_ids'] = sorted(item['near_cut_ids'])
    return selected


def face_rows(detector, image, cv2):
    small = cv2.resize(image, RESIZE, interpolation=cv2.INTER_AREA)
    _, detected = detector.detect(small)
    result = []
    if detected is None:
        return result
    width, height = RESIZE
    for face in detected:
        x, y, w, h = (float(value) for value in face[:4])
        score = float(face[-1])
        if not all(math.isfinite(value) for value in (x, y, w, h, score)):
            raise ValueError('YuNet returned nonfinite face data')
        x0, y0 = max(0.0, min(1.0, x / width)), max(0.0, min(1.0, y / height))
        x1 = max(0.0, min(1.0, (x + w) / width))
        y1 = max(0.0, min(1.0, (y + h) / height))
        if x1 <= x0 or y1 <= y0:
            continue
        result.append({'bbox_normalized': [x0, y0, x1 - x0, y1 - y0],
                       'center_normalized': [(x0 + x1) / 2, (y0 + y1) / 2],
                       'size_normalized': [x1 - x0, y1 - y0], 'score': score})
    return result


def second_pass(av, cv2, source, origin, threads, out, model, timeline, selected):
    detector = cv2.FaceDetectorYN.create(str(model), '', RESIZE,
                                        YUNET['score_threshold'], YUNET['nms_threshold'],
                                        YUNET['top_k'], cv2.dnn.DNN_BACKEND_OPENCV,
                                        cv2.dnn.DNN_TARGET_CPU)
    frames_dir = out / 'frames'
    frames_dir.mkdir(exist_ok=True)
    samples, decoded = [], 0
    start = time.monotonic()
    progress(out, 'extract_samples', decoded_frames=0, requested_samples=len(selected))
    with open_video(av, source, threads) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index >= len(timeline):
                raise ValueError('Second decode has additional frames')
            row = stamp(frame, index, origin)
            if row != timeline[index]:
                raise ValueError(f'Second decode timestamp mismatch at native frame {index}')
            decoded = index + 1
            if index in selected:
                image = frame.to_ndarray(format='bgr24')
                faces = face_rows(detector, image, cv2)
                relative = f'frames/{index:08d}.jpg'
                target = out / relative
                temporary = target.with_name(target.stem + '.tmp.jpg')
                if not cv2.imwrite(str(temporary), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise RuntimeError(f'Failed to write {temporary}')
                os.replace(temporary, target)
                samples.append({'frame_index': index, 'time_sec': row['time_sec'],
                                'path': relative, 'sha256': sha256(target),
                                'native_width': frame.width, 'native_height': frame.height,
                                **selected[index], 'faces': faces})
            if decoded % 1000 == 0:
                progress(out, 'extract_samples', decoded_frames=decoded, time_sec=row['time_sec'],
                         extracted_samples=len(samples), elapsed_sec=time.monotonic() - start)
    if decoded != len(timeline) or len(samples) != len(selected):
        raise ValueError('Incomplete second decode/extraction')
    progress(out, 'extract_samples_complete', decoded_frames=decoded,
             extracted_samples=len(samples), elapsed_sec=time.monotonic() - start)
    return samples


def completed_matches(out, signature):
    path = out / 'signals.json'
    if not path.is_file():
        return False
    try:
        result = read_json(path)
        if (result['schema_version'] != SCHEMA or result['status'] != 'completed'
                or result['run_signature'] != signature):
            return False
        if any(result.get(key) is not value for key, value in FLAGS.items()):
            return False
        if canonical_hash({'provenance': result['provenance'],
                           'configuration': result['configuration'],
                           'schema_version': result['schema_version']}) != signature:
            return False
        if result['asset']['source_sha256'] != result['provenance']['source_sha256']:
            return False
        if set(result['output_hashes']) != {'frame_timeline.json', 'stt_aligned.json'}:
            return False
        for relative, expected in result['output_hashes'].items():
            candidate = out / relative
            if not within(candidate, out) or sha256(candidate) != expected:
                return False
        timeline_doc = read_json(out / 'frame_timeline.json')
        timeline = timeline_doc['frames']
        if timeline_doc['source_sha256'] != result['provenance']['source_sha256']:
            return False
        if (result['counts']['detector_processed_frames'] != len(timeline)
                or result['counts']['second_pass_decoded_frames'] != len(timeline)):
            return False
        if not timeline or len(timeline) != result['counts']['decoded_frames']:
            return False
        if len(result['samples']) != result['counts']['samples'] or len(result['cuts']) != result['counts']['cuts']:
            return False
        selected = select_samples(timeline, result['cuts'])
        if [sample['frame_index'] for sample in result['samples']] != sorted(selected):
            return False
        for index, row in enumerate(timeline):
            if row['frame_index'] != index:
                return False
        for cut in result['cuts']:
            if cut['time_sec'] != timeline[cut['frame_index']]['time_sec']:
                return False
        for sample in result['samples']:
            candidate = out / sample['path']
            if (not within(candidate, out / 'frames') or sha256(candidate) != sample['sha256']
                    or sample['time_sec'] != timeline[sample['frame_index']]['time_sec']):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def run(args):
    out = Path(args.out_dir).expanduser().resolve()
    protected = [ROOT / 'runs' / 'baseline_20261103', ROOT.parent / 'v2', ROOT.parent / 'v3',
                 ROOT / 'models', ROOT.parent / 'models', BASELINE_ASSET]
    if (out == ROOT or out == ROOT.parent or any(within(out, item) for item in protected)
            or any(part.lower() in {'v2', 'v3', 'models', 'predictions'} for part in out.parts)):
        raise ValueError('Output must be a dedicated new directory outside protected source/legacy trees')
    model = Path(args.yunet).expanduser().resolve()
    asset_path, stt_path = BASELINE_ASSET / 'asset.json', BASELINE_ASSET / 'stt.json'
    asset, stt = read_json(asset_path), read_json(stt_path)
    if asset.get('asset_id') != ASSET_ID or asset.get('broadcast_date') != '2026-10-28':
        raise ValueError('Only the 2026-10-28 source asset is supported')
    alignment = check_stt(asset, stt)
    source = Path(asset['source_path']).resolve()
    if any(within(item, out) for item in (source, model, asset_path, stt_path)):
        raise ValueError('Output directory must not contain input files')
    if not model.is_file():
        raise FileNotFoundError(f'Local YuNet ONNX is required: {model}')
    if source.stat().st_size != asset['source_bytes']:
        raise ValueError('Source byte count differs from immutable asset metadata')
    source_hash = sha256(source)
    if source_hash != asset['source_sha256']:
        raise ValueError('Source SHA-256 mismatch')
    threads = args.threads
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(threads)
    import av
    import cv2
    from scenedetect import FrameTimecode
    from scenedetect.detectors import AdaptiveDetector
    cv2.setNumThreads(threads)
    cv2.ocl.setUseOpenCL(False)
    versions = {'python': sys.version, 'av': av.__version__, 'opencv': cv2.__version__,
                'numpy': importlib.metadata.version('numpy'),
                'scenedetect': importlib.metadata.version('scenedetect')}
    provenance = {'source_path': str(source), 'source_sha256': source_hash,
                  'source_bytes': source.stat().st_size,
                  'asset_path': str(asset_path), 'asset_sha256': sha256(asset_path),
                  'stt_path': str(stt_path), 'stt_sha256': sha256(stt_path),
                  'yunet_path': str(model), 'yunet_sha256': sha256(model),
                  'implementation_sha256': sha256(Path(__file__)), 'versions': versions}
    configuration = {'scene_detector': 'PySceneDetect.AdaptiveDetector', 'adaptive': ADAPTIVE,
                     'adaptive_weights': {'delta_hue': 1.0, 'delta_sat': 1.0, 'delta_lum': 1.0, 'delta_edges': 0.0},
                     'threshold_policy': 'public-library defaults; no human-gold tuning',
                     'detector_input_size': list(RESIZE), 'detector_color': 'BGR',
                     'temporal_sampling': 'none: every native decoded frame enters process_frame',
                     'frame_index_base': 0, 'timestamp_policy': 'source PTS * time_base - video_origin_sec; no FPS-derived timestamps',
                     'cut_semantics': 'first native frame of new shot; delayed emissions mapped to returned frame index',
                     'sampling': {'cut_offsets_sec': [-0.5, 0.0, 0.5], 'regular_interval_sec': 5.0,
                                  'include_first_and_last_decoded_frame': True,
                                  'selection': 'nearest source PTS; earlier frame wins ties; exact index for cut frame'},
                     'jpeg': {'quality': 92, 'resolution': 'native'},
                     'face_detector': 'generic YuNet face location only', 'yunet': YUNET,
                     'bbox_normalized_format': 'top-left x,y,width,height in [0,1], clipped; center and size also explicit',
                     'face_landmarks_saved': False, 'identity_embeddings': False,
                     'threads_per_library_cap': threads, 'opencv_backend': 'CPU',
                     'resume_policy': 'entire completed stage only; hashes/config/artifacts validated', **FLAGS}
    signature = canonical_hash({'provenance': provenance, 'configuration': configuration,
                                'schema_version': SCHEMA})
    out.mkdir(parents=True, exist_ok=True)
    if completed_matches(out, signature):
        progress(out, 'completed_resume_validated', run_signature=signature)
        return
    if (out / 'signals.json').exists():
        os.replace(out / 'signals.json', out / 'signals.previous.json')
    progress(out, 'starting', run_signature=signature, provenance=provenance)
    started = time.monotonic()
    try:
        origin = Fraction(str(finite_number(asset['video_origin_sec'], 'video_origin_sec')))
        fps = finite_number(asset['video_fps'], 'video_fps')
        if fps <= 0:
            raise ValueError('video_fps must be positive for detector frame-timecode API only')
        timeline, cuts = first_pass(av, cv2, AdaptiveDetector, FrameTimecode, source, origin,
                                    fps, threads, out)
        timeline_doc = {'schema_version': 'kbc.frame-timeline/1', 'asset_id': ASSET_ID,
                        'source_sha256': source_hash, 'video_origin_sec': float(origin),
                        'time_axis': asset['time_axis'], 'frame_index_base': 0,
                        'decoded_frame_count': len(timeline), **FLAGS, 'frames': timeline}
        write_json(out / 'frame_timeline.json', timeline_doc)
        selected = select_samples(timeline, cuts)
        samples = second_pass(av, cv2, source, origin, threads, out, model, timeline, selected)
        if sha256(stt_path) != provenance['stt_sha256'] or sha256(asset_path) != provenance['asset_sha256']:
            raise ValueError('Source metadata/STT changed during extraction')
        if sha256(source) != source_hash or sha256(model) != provenance['yunet_sha256']:
            raise ValueError('Source media/YuNet changed during extraction')
        temporary = out / 'stt_aligned.json.tmp'
        temporary.write_bytes(stt_path.read_bytes())
        os.replace(temporary, out / 'stt_aligned.json')
        if sha256(out / 'stt_aligned.json') != provenance['stt_sha256']:
            raise ValueError('STT byte-preserving copy validation failed')
        result = {'schema_version': SCHEMA, 'status': 'completed', 'created_at': now(),
                  'run_signature': signature, 'asset': asset, 'configuration': configuration,
                  'provenance': provenance, **FLAGS, 'cuts': cuts, 'samples': samples,
                  'stt': {'path': 'stt_aligned.json', 'sha256': provenance['stt_sha256'],
                          'source_path': str(stt_path), **alignment,
                          'word_count': len(stt['words']), 'raw_segment_count': len(stt['raw_segments']),
                          'quality': stt.get('quality'), 'review_status': stt.get('review_status')},
                  'counts': {'decoded_frames': len(timeline), 'detector_processed_frames': len(timeline),
                             'second_pass_decoded_frames': len(timeline), 'cuts': len(cuts),
                             'samples': len(samples), 'faces': sum(len(row['faces']) for row in samples)},
                  'output_hashes': {'frame_timeline.json': sha256(out / 'frame_timeline.json'),
                                    'stt_aligned.json': sha256(out / 'stt_aligned.json')},
                  'elapsed_sec': time.monotonic() - started,
                  'limitations': ['Machine-generated shot boundaries and face locations; no human verification.',
                                  'AdaptiveDetector uses native frame windows, not constant elapsed-time windows.',
                                  'post_process is called; detector-defined trailing lookahead limitations remain.',
                                  'STT timestamps remain original ASR estimates, not human-confirmed boundaries.']}
        write_json(out / 'signals.json', result)
        progress(out, 'completed', run_signature=signature, **result['counts'], elapsed_sec=result['elapsed_sec'])
    except BaseException as exc:
        progress(out, 'failed', error_type=type(exc).__name__, error=str(exc),
                 elapsed_sec=time.monotonic() - started)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True, help='Dedicated output directory, never the baseline asset directory')
    parser.add_argument('--yunet', required=True, help='Existing generic YuNet ONNX face-location model; no download')
    parser.add_argument('--threads', type=int, choices=range(1, 5), default=2, help='Per-library CPU thread cap (1-4; default 2)')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
