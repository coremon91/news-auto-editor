# -*- coding: utf-8 -*-
# ruff: noqa: E501  (한글 안내 문장은 화면 폭 계산상 길게 잡힘)
r"""기사 경계를 정확히 자르는 "가위" 도구 (CPU만 있어도 됨).

LLM은 "대략 여기서 기사가 바뀐다"까지만 정하고, 정확한 자리는 여기서 신호로 정합니다.

  1. 말소리 틈:  Silero VAD로 "사람이 말하는 구간"을 찾습니다 (배경음악은 말로 안 셈).
                 앞 기사의 마지막 말이 끝난 시각 A, 다음 기사의 첫 말이 시작한 시각 B 사이 = 틈.
                 자르는 곳은 반드시 이 틈 안 -> 다음 기사 첫마디가 앞 기사 끝에 들어가지 않음.
  2. 화면 전환:  틈 안에서 TransNet V2 점수가 가장 높은 프레임 (서서히 바뀌는 디졸브도 잡음).
                 TransNet 이 없으면 예전 방식(밝기 차이)으로 찾습니다.
  3. 화면 전환이 틈 안에 없으면 틈의 가운데.

그래픽카드(CUDA)가 있으면 TransNet 은 그래픽카드로, 없으면 CPU로 돕니다 (경계 근처만 보므로 CPU도 몇 초).
torch / transnetv2-pytorch / silero-vad 가 설치돼 있지 않으면 예전 방식(무음 dB, 밝기 차이)으로 돌아갑니다.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pg_common as pg

VAD_CHUNK_SEC = 600.0  # 긴 방송은 10분씩 나눠서 (메모리 아끼기)
SHOT_MIN_SCORE = 0.3   # TransNet 점수가 이보다 낮으면 화면 전환이 없는 것으로 봄


def say(text):
    print(text, flush=True)


# ---------------------------------------------------------------- 공통: 영상 정보, 프레임 읽기
def video_fps(path, ffprobe='ffprobe', default=30000 / 1001):
    try:
        out = subprocess.run([pg.find_tool(ffprobe), '-v', 'error', '-select_streams', 'v:0',
                              '-show_entries', 'stream=avg_frame_rate,r_frame_rate', '-of', 'json', str(path)],
                             check=True, capture_output=True).stdout
        s = (json.loads(out or b'{}').get('streams') or [{}])[0]
        for key in ('avg_frame_rate', 'r_frame_rate'):
            num, _, den = str(s.get(key) or '0/0').partition('/')
            if float(den or 0) > 0 and float(num) > 0:
                return float(num) / float(den)
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        pass
    return default


def read_rgb_frames(video, start_sec, duration_sec, fps, ffmpeg='ffmpeg', size=(48, 27)):
    """짧은 구간을 작은 RGB 프레임으로. 돌려줌: (frames[N, h, w, 3] uint8, 첫 프레임 번호)."""
    first_index = max(0, int(np.ceil(start_sec * fps - 1e-6)))
    seek = max(0.0, (first_index - 0.5) / fps)  # 반 프레임 앞에서 시작해야 first_index 가 안 빠짐
    w, h = size
    base = [pg.find_tool(ffmpeg), '-nostdin', '-v', 'error', '-ss', f'{seek:.6f}', '-i', str(video),
            '-t', f'{duration_sec:.3f}', '-an', '-vf', f'scale={w}:{h}', '-pix_fmt', 'rgb24']
    proc = subprocess.run(base + ['-fps_mode', 'passthrough', '-f', 'rawvideo', '-'], capture_output=True)
    if proc.returncode and b'fps_mode' in proc.stderr:  # 아주 옛 FFmpeg
        proc = subprocess.run(base + ['-vsync', 'passthrough', '-f', 'rawvideo', '-'], capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode('utf-8', 'replace')[-400:])
    data = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = data.size // (w * h * 3)
    return data[:n * w * h * 3].reshape(n, h, w, 3), first_index


# ---------------------------------------------------------------- 1. 말소리 (Silero VAD)
def speech_from_silences(silences, duration, min_gap=0.3):
    """VAD가 없을 때: 무음(dB) 구간의 반대 = 소리 구간. 짧은 숨(min_gap 미만)은 소리로 이어 붙임."""
    out, t = [], 0.0
    for a, b in sorted((a, b) for a, b in silences if b - a >= min_gap):
        if a > t:
            out.append((round(t, 3), round(a, 3)))
        t = max(t, b)
    if duration and t < duration:
        out.append((round(t, 3), round(float(duration), 3)))
    return out


def merge_touching(segments, join_gap=0.05):
    out = []
    for a, b in sorted(segments):
        if out and a - out[-1][1] <= join_gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return [(round(a, 3), round(b, 3)) for a, b in out]


def load_vad():
    """Silero VAD 모델. 없으면 None (예전 무음 방식으로)."""
    try:
        import torch  # noqa: F401
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError:
        return None
    return load_silero_vad(), get_speech_timestamps


def vad_speech(config, video, out, duration):
    """방송 전체의 말소리 구간 [(시작, 끝)] (첫 영상 프레임 = 0초). out/speech_vad.json 에 저장."""
    path = out / 'speech_vad.json'
    if path.exists():
        return [tuple(x) for x in pg.read_json(path)['speech']], 'silero'
    vad = load_vad()
    if vad is None:
        return None, None
    model, get_ts = vad
    import torch
    ffmpeg = pg.find_tool(config['tools']['ffmpeg'])
    offset = pg.probe_start_offset(video['local_media'], config['tools']['ffprobe'])
    say(f'  말소리 구간 찾기 (Silero VAD, 10분에 30초 정도). 방송 길이 {duration / 60:.0f}분')
    speech, t = [], 0.0
    while duration <= 0 or t < duration:
        cmd = [ffmpeg, '-nostdin', '-v', 'error', '-ss', f'{t:.3f}', '-t', f'{VAD_CHUNK_SEC:.3f}',
               '-i', str(video['local_media']), '-vn', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-']
        audio = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)
        if audio.size < 1600:
            break
        stamps = get_ts(torch.from_numpy(audio.copy()), model, sampling_rate=16000, return_seconds=True,
                        min_silence_duration_ms=150, speech_pad_ms=30)
        speech += [(t + s['start'] + offset, t + s['end'] + offset) for s in stamps]
        t += VAD_CHUNK_SEC
        if duration > 0:
            say(f'    {min(t, duration) / 60:.0f}분 / {duration / 60:.0f}분')
    speech = merge_touching(speech)
    pg.write_json(path, {'method': 'silero', 'speech': speech})
    return speech, 'silero'


def read_audio(config, video, lo, hi):
    """[lo, hi] 초의 소리 (16 kHz, 한 줄). 못 읽으면 빈 배열."""
    offset = pg.probe_start_offset(video['local_media'], config['tools']['ffprobe'])
    cmd = [pg.find_tool(config['tools']['ffmpeg']), '-nostdin', '-v', 'error', '-ss', f'{max(0.0, lo - offset):.3f}',
           '-t', f'{hi - lo:.3f}', '-i', str(video['local_media']), '-vn', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-']
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(out, dtype=np.float32)


def loudness_db(audio, rate=16000, step=0.05):
    """0.05초씩 잰 소리 크기의 위쪽 값(75%). 말 사이 짧은 쉼에 끌려 내려가지 않게."""
    n = int(rate * step)
    parts = np.asarray(audio[:len(audio) // n * n], dtype=np.float64).reshape(-1, n)
    if not len(parts):
        return None
    return float(np.percentile(20 * np.log10(np.sqrt((parts ** 2).mean(axis=1)) + 1e-6), 75))


FAINT_DB = 10.0       # 둘레 말소리보다 이만큼 작으면 잡음으로 봄
FAINT_MAX_SEC = 1.5


def drop_faint_noise(t, speech, transcript, read, near=3.0, around=8.0):
    """경계 t 근처에서 말이 아닌 짧은 잡음(숨소리, 마이크 켜지는 소리)을 말소리 목록에서 뺍니다.
    짧고, 겹치는 자막이 없고, 둘레 말소리보다 훨씬 작을 때만. read(lo, hi) -> 16 kHz 소리.
    예: up_a52806228fbb 26:17 기자 끝인사(~1577.0) 뒤 잡음(1577.2~1578.0)을 VAD 가 말로 봐서 틈이 0.2초로 쪼개짐
    -> 앵커로 바뀌는 화면(1577.6)이 틈 밖이라 앞 기사 화면 0.5초가 다음 클립 처음에 들어감."""
    if not speech:
        return speech
    talk = [(w[0], w[1]) for s in transcript for w in (s.get('words') or [(s['start_sec'], s['end_sec'])])]
    doubt = [(a, b) for a, b in speech if b - a <= FAINT_MAX_SEC and b > t - near and a < t + near
             and sum(max(0.0, min(b, y) - max(a, x)) for x, y in talk) <= 0.15]
    if not doubt:
        return speech
    lo, hi = max(0.0, t - around), t + around
    audio = read(lo, hi)

    def level(a, b):
        return loudness_db(audio[int(max(0.0, a - lo) * 16000):int(max(0.0, b - lo) * 16000)])

    voices = [level(a, b) for a, b in speech if (a, b) not in doubt and b > lo and a < hi]
    voices = [v for v in voices if v is not None]
    if not voices:
        return speech
    voice = float(np.median(voices))
    faint = {(a, b) for a, b in doubt if (level(a, b) or 0.0) <= voice - FAINT_DB}
    return [x for x in speech if x not in faint]


def find_gap(t, speech, max_dist=3.0, min_gap=0.08):
    """t 근처에서 "말과 말 사이 틈" (A, B). A = 앞 말이 끝난 시각, B = 다음 말이 시작한 시각.
    t가 틈 안이면 그 틈. 아니면 가까운 틈 (길이가 긴 틈을 조금 더 믿음). 3초 안에 없으면 None."""
    gaps = []
    prev_end = 0.0
    for a, b in speech:
        if a - prev_end >= min_gap:
            gaps.append((prev_end, a))
        prev_end = max(prev_end, b)
    best = None
    for a, b in gaps:
        dist = 0.0 if a <= t <= b else min(abs(t - a), abs(t - b))
        if dist > max_dist:
            continue
        score = dist - 0.3 * min(b - a, 2.0)
        if best is None or score < best[0]:
            best = (score, a, b)
    return (round(best[1], 3), round(best[2], 3)) if best else None


# ---------------------------------------------------------------- 2. 화면 전환 (TransNet V2)
class ShotFinder:
    """TransNet V2 가 있으면 그걸로, 없으면 예전 밝기 차이 방식으로 화면 전환 프레임을 찾습니다."""

    def __init__(self, config, video, fps):
        self.config, self.video, self.fps = config, video, fps
        self.ffmpeg = config['tools']['ffmpeg']
        self._model = None
        self.method = None
        self.device = None

    def _load(self):
        if self.method is None:
            try:
                import torch
                from transnetv2_pytorch import TransNetV2
                device = 'cuda' if torch.cuda.is_available() else 'cpu'  # LLM 컴퓨터면 그래픽카드
                self._model = TransNetV2(device=device)
                self._model.eval()
                self.device = device
                self.method = 'transnet'
            except ImportError:
                self.method = 'brightness'
                say('  (TransNet V2 가 설치돼 있지 않아서 예전 밝기 차이 방식으로 화면 전환을 찾습니다. install.bat 을 다시 실행하면 좋아요.)')
        return self.method

    def scores(self, lo, hi, context=2.0):
        """[lo-context, hi+context] 프레임마다 "이 프레임 다음에 화면이 바뀜" 점수. (times_of_next_frame, scores)"""
        import torch
        frames, first = read_rgb_frames(self.video['local_media'], max(0.0, lo - context),
                                        hi - lo + 2 * context, self.fps, self.ffmpeg)
        if len(frames) < 2:
            return np.array([]), np.array([])
        try:
            # transnetv2-pytorch 1.0.5 의 predict_frames 는 입력을 모델 쪽(그래픽카드)으로 옮기지 않음.
            # CPU 입력 + 그래픽카드 모델이면 'aten::slow_conv3d_forward ... CUDA' 오류 -> 직접 옮겨 줌.
            with torch.no_grad():
                single, _ = self._model.predict_frames(torch.from_numpy(frames.copy()).to(self.device), quiet=True)
        except (RuntimeError, NotImplementedError) as e:
            if self.device == 'cpu':
                raise RuntimeError(str(e)) from e
            # 그래도 그래픽카드에서 안 되면 (메모리 부족 등) CPU로 바꿔서 다시
            say(f'  (TransNet V2 를 그래픽카드에서 못 돌려서 CPU로 바꿉니다: {str(e)[:80]})')
            from transnetv2_pytorch import TransNetV2
            self._model = TransNetV2(device='cpu')
            self._model.eval()
            self.device = 'cpu'
            with torch.no_grad():
                single, _ = self._model.predict_frames(torch.from_numpy(frames.copy()), quiet=True)
        single = np.asarray(single, dtype=np.float32).ravel()[:len(frames)]
        # TransNet 은 "한 장면의 마지막 프레임"에 점수를 줌 -> 다음 장면 시작 = i + 1
        starts = (first + np.arange(len(single)) + 1) / self.fps
        return starts, single

    def find(self, lo, hi, first=False):
        """[lo, hi] 안에서 새 장면이 시작하는 시각. 돌려줌 (시각, 점수) 또는 None.
        보통은 마지막 전환, first=True 면 첫 전환 (방송 끝 구독 화면처럼 뒤에 움직이는 화면이 이어질 때)."""
        if hi - lo < 0.5 / self.fps:
            return None
        if self._load() == 'transnet':
            try:
                starts, single = self.scores(lo, hi)
            except Exception as e:  # noqa: BLE001  TransNet 이 어떤 이유로든 안 되면 밝기 차이 방식으로라도
                say(f'  (TransNet V2 오류라서 이번부터 밝기 차이 방식으로 찾습니다: {str(e)[:80]})')
                self.method = 'brightness'
                return self.find(lo, hi, first)
            pad = 0.5 / self.fps
            ok = (starts >= lo - pad) & (starts <= hi + pad)
            if not ok.any():
                return None
            i = last_peak(np.where(ok, single, -1.0), SHOT_MIN_SCORE, first=first)
            if i is None:
                return None
            return round(float(starts[i]), 3), round(float(single[i]), 3)
        import segment_broadcast as sb
        frames, first_frame = sb.read_gray_frames(self.video['local_media'], lo, hi - lo, self.fps, self.ffmpeg)
        found = sb.find_cut(frames, first_frame, self.fps, 2.5)
        return (found[0], found[2]) if found else None


def last_peak(scores, min_score, first=False):
    """틈 안 화면 전환이 여러 번이면 마지막 것 (= 새 기사로 넘어가는 전환).
    예: CQzGtbpYDSw 12:01 노란 테이프 -> (721.087) 경찰차 4프레임 -> (721.22) 앵커.
    가장 센 전환(721.087)을 고르면 다음 기사 처음에 앞 기사 화면 4프레임이 남음.
    한 전환 안에서 이웃 프레임도 점수가 조금 높으므로 '봉우리'(양옆보다 높은 곳)만 셉니다."""
    s = np.asarray(scores, dtype=np.float32)
    peaks = [i for i in range(len(s)) if s[i] >= min_score
             and (i == 0 or s[i] >= s[i - 1]) and (i == len(s) - 1 or s[i] > s[i + 1])]
    if not peaks:
        return None
    return peaks[0] if first else peaks[-1]


# ---------------------------------------------------------------- 3. 경계 하나 정하기
LONG_GAP_SEC = 2.0   # 이보다 긴 틈(오프닝 음악, 말 없는 화면)은 틈 전체가 아니라 후보 근처만 봄
NEAR_SEC = 1.5


def search_window(t, a, b):
    """틈 (a, b) 안에서 화면 전환을 찾을 범위. 긴 틈이면 후보 t 근처 (틈 밖이면 가까운 쪽 끝) 만."""
    if b - a <= LONG_GAP_SEC:
        return a, b
    c = min(max(t, a), b)
    lo, hi = max(a, c - NEAR_SEC), min(b, c + NEAR_SEC)
    return lo, hi


END_TAIL_SEC = 3.0   # 마지막 말 뒤 이만큼 넘게 남으면 방송 끝 화면(구독하기 등)으로 봄


def trim_broadcast_end(end, speech, shot_find, start=0.0):
    """마지막 기사 끝이 방송 끝일 때: 마지막 말 뒤 긴 꼬리(유튜브 구독 화면 등)를 뺌.
    마지막 말 끝 뒤 3초 안의 첫 화면 전환, 없으면 말 끝 + 1초. 돌려줌 (끝 시각, 어떻게).
    예: C1pjOupVCdU 마지막 말 937.2초, 938~957초는 '구독하기' 화면."""
    last = max((b for a, b in speech or () if start < a < end), default=None)
    if last is None or end - last <= END_TAIL_SEC:
        return end, '방송 끝'
    found = shot_find(last, min(end, last + END_TAIL_SEC), first=True)
    if found:
        return found[0], '방송 끝 화면 앞 화면 전환'
    return round(last + 1.0, 3), '방송 끝 (마지막 말 + 1초)'


def choose_cut(t, speech, shot_find, max_dist=3.0, hints=()):
    """경계 후보 t 하나 -> (자를 시각, 어떻게, 틈). shot_find(lo, hi) -> (시각, 점수) 또는 None.
    hints: 앵커 얼굴이 나타난 시각들. t 의 틈에 화면 전환이 없으면 그 시각이 들어 있는 틈에서도 찾아 봄
    (예: 기자 끝인사 뒤 짧은 소리 때문에 t 의 틈이 0.4초뿐이고, 앵커 화면은 그다음 틈에서 나옴)."""
    gap = find_gap(t, speech, max_dist=max_dist) if speech is not None else None
    if gap:
        a, b = gap
        lo, hi = search_window(t, a, b)
        found = shot_find(lo, hi)
        if found:
            return found[0], '틈 안 화면 전환', gap
        for h in hints:
            g2 = find_gap(h, speech, max_dist=0.0)
            if not g2:
                continue
            lo2, hi2 = search_window(h, *g2)
            # 다른 틈이거나, 같은 긴 틈이라도 앵커가 나온 자리 근처는 아직 안 봤으면 봄
            # (C1pjOupVCdU 11:21: 틈 681.8~684.9, 후보 681.6 근처엔 전환 없음, 앵커는 683.7)
            if (lo2, hi2) != (lo, hi):
                found = shot_find(lo2, hi2)
                if found:
                    return found[0], '앵커 화면이 나온 틈의 화면 전환', g2
        if b - a > LONG_GAP_SEC:  # 긴 틈 가운데는 엉뚱한 곳 (예: 오프닝 음악 중간) -> 후보를 틈 안으로만
            return round(min(max(t, a), max(a, b - 0.1)), 3), '긴 틈 안 후보 자리', gap
        return round((a + b) / 2, 3), '틈 가운데', gap
    found = shot_find(max(0.0, t - 1.5), t + 0.3)
    if found:
        return found[0], '화면 전환 (틈 없음)', None
    return t, '그대로 (틈·전환 없음)', None
