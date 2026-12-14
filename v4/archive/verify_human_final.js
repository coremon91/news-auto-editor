'use strict';
/**
 * Read-only media verifier for the 15 human-approved KBC editing boundaries.
 * Run: node D:\\data\\kbc\\v4\\verify_human_final.js --dir <completed final directory>
 * Small, no-media test: node verify_human_final.js --self-test
 * No export, scheduling, repair, original/review mutation, or model benchmark.
 * Only writes <dir>/verification.json and <dir>/evidence/verify_<timestamp>_<pid>/.
 * Processes are deliberately sequential (concurrency 1, therefore <= 2).
 */
const fs = require('node:fs');
const fsp = require('node:fs/promises');
const path = require('node:path');
const cp = require('node:child_process');
const crypto = require('node:crypto');
const assert = require('node:assert/strict');
const ROOT = __dirname;
const ORIGINAL = path.resolve(ROOT, '..', 'l8kl_k2YpoY.webm');
const KNOWN_PROBE = 'C:\\Users\\tech\\Desktop\\SW\\.deps\\ffmpeg\\bin\\ffprobe.exe';
const POLICY = Object.freeze({
  article_count: 15, ssim_strictly_greater_than: 0.95,
  centered_audio_correlation_strictly_greater_than: 0.98,
  audio_rate_hz: 48000, audio_channels: 1, audio_format: 'signed 16-bit little-endian PCM',
  audio_window_sec: 3, audio_lags_samples: [-1, 0, 1],
  audio_length_tolerance_samples: 1, optional_first_window_common_prefix_trim_samples: 64,
  video_duration_tolerance_sec: 0.002, container_duration_tolerance_sec: 0.05,
  original_video_origin_sec: 0, original_first_decoded_audio_sample_sec: 0.007,
  concurrency: 1
});
const readJSON = p => JSON.parse(fs.readFileSync(p, 'utf8').replace(/^\uFEFF/, ''));
function need(test, message) { if (!test) throw new Error(message); }
function finite(x, label) { need(typeof x === 'number' && Number.isFinite(x), `${label}: finite number required`); return x; }
function close(x, y, label, tolerance = 1e-7) { need(Math.abs(finite(x, label) - y) <= tolerance, `${label}: ${x} != ${y} (tolerance ${tolerance})`); }
function int(x, label) { need(Number.isSafeInteger(x), `${label}: integer required`); return x; }
function digest(x, label) { need(typeof x === 'string' && /^[0-9a-f]{64}$/i.test(x), `${label}: SHA256 required`); return x.toLowerCase(); }
async function sha256(file) {
  const hash = crypto.createHash('sha256');
  for await (const chunk of fs.createReadStream(file)) hash.update(chunk);
  return hash.digest('hex');
}
function pcmSamples(bytes) {
  need(bytes.length % 2 === 0, 'PCM byte length is odd');
  const out = new Float64Array(bytes.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = bytes.readInt16LE(i * 2);
  return out;
}
// lag +1: final[j+1] compared with source[j]. No search beyond one sample.
function centeredCorrelation(source, final, lag = 0, prefix = 0) {
  need([-1, 0, 1].includes(lag), 'Only -1, 0, +1 audio sample lags are permitted');
  const sourceStart = prefix + Math.max(0, -lag);
  const finalStart = prefix + Math.max(0, lag);
  const n = Math.min(source.length - sourceStart, final.length - finalStart);
  if (n < 2) return { correlation: null, lag_samples: lag, compared_samples: Math.max(0, n), common_prefix_trim_samples: prefix };
  let sx = 0, sy = 0;
  for (let j = 0; j < n; j++) { sx += source[sourceStart + j]; sy += final[finalStart + j]; }
  const mx = sx / n, my = sy / n;
  let xx = 0, yy = 0, xy = 0;
  for (let j = 0; j < n; j++) {
    const x = source[sourceStart + j] - mx, y = final[finalStart + j] - my;
    xx += x * x; yy += y * y; xy += x * y;
  }
  const corr = xx > 0 && yy > 0 ? xy / Math.sqrt(xx * yy) : null;
  return { correlation: corr, lag_samples: lag, compared_samples: n,
    common_prefix_trim_samples: prefix, source_mean: mx, final_mean: my,
    source_centered_rms: Math.sqrt(xx / n), final_centered_rms: Math.sqrt(yy / n),
    source_first_compared_sample: sourceStart, final_first_compared_sample: finalStart };
}
function bestCorrelation(a, b, prefix = 0) {
  const trials = [0, -1, 1].map(lag => centeredCorrelation(a, b, lag, prefix));
  let best = trials[0];
  for (const t of trials) if (t.correlation !== null && (best.correlation === null || t.correlation > best.correlation)) best = t;
  return { ...best, lag_trials: trials };
}
function selfTest() {
  const a = Float64Array.from({ length: 1000 }, (_, i) => Math.sin(i * 1.47) * 10000 + Math.cos(i * 0.72) * 321);
  const b = Float64Array.from(a, x => x * 0.8 + 91);
  assert(bestCorrelation(a, b).correlation > 0.999999999);
  const shifted = new Float64Array(a.length); shifted.set(a.subarray(0, a.length - 1), 1);
  assert.equal(bestCorrelation(a, shifted).lag_samples, 1);
  assert(bestCorrelation(a, shifted).correlation > 0.999999999);
  const shiftedBack = new Float64Array(a.length); shiftedBack.set(a.subarray(1));
  assert.equal(bestCorrelation(a, shiftedBack).lag_samples, -1);
  const two = new Float64Array(a.length); two.set(a.subarray(0, a.length - 2), 2);
  assert(bestCorrelation(a, two).correlation < 0.98);
  assert.equal(bestCorrelation(new Float64Array(100), new Float64Array(100)).correlation, null);
  const transient = Float64Array.from(a); transient.fill(30000, 0, 64);
  assert(bestCorrelation(a, transient).correlation < 0.98);
  assert(bestCorrelation(a, transient, 64).correlation > 0.999999999);
  const buf = Buffer.alloc(6); buf.writeInt16LE(-32768, 0); buf.writeInt16LE(0, 2); buf.writeInt16LE(32767, 4);
  assert.deepEqual(Array.from(pcmSamples(buf)), [-32768, 0, 32767]);
  console.log(JSON.stringify({ self_test: 'passed', media_commands_run: 0, files_written: 0 }));
}
function attachedHash(m) {
  const candidates = [m.review_input_sha256, m.human_review_sha256, m.review_sha256, m.attached_review_sha256,
    m.human_review?.sha256, m.review?.sha256, m.review_attachment?.sha256,
    m.human_review_attachment?.sha256].filter(x => x !== undefined && x !== null);
  need(candidates.length > 0, 'Manifest lacks attached human review SHA256');
  const hashes = candidates.map(x => digest(x, 'manifest review SHA256'));
  need(hashes.every(x => x === hashes[0]), 'Manifest review SHA256 fields conflict');
  return hashes[0];
}
function ffmpegPath(m) {
  if (m.ffmpeg) { need(typeof m.ffmpeg === 'string' && fs.existsSync(m.ffmpeg), 'Manifest ffmpeg path does not exist'); return m.ffmpeg; }
  // Read existing code as text, never import/execute Python.
  for (const name of ['readmedia_stt.py', 'media_stt.py']) {
    const p = path.join(ROOT, name);
    if (!fs.existsSync(p)) continue;
    const match = fs.readFileSync(p, 'utf8').match(/FFMPEG\s*=\s*Path\(r?["']([^"']+)["']\)/);
    if (match && fs.existsSync(match[1])) return match[1];
  }
  throw new Error('Cannot discover existing ffmpeg from manifest or media_stt.py');
}
function segmentSignature(a) { return [a.article_id ?? a.id, a.status, a.start_frame_index, a.end_frame_index_exclusive, a.start_sec, a.end_sec]; }
function validateReview(review, m, tl) {
  need(review.schema_version === 'kbc.human_annotations.v1', 'Unsupported frozen human-review schema');
  need(review.human_verified === true && review.reviewer_type === 'human', 'Frozen review is not a human-confirmed annotation');
  const human = review.human_review;
  need(human && human.review_status === 'reviewed' && human.direct_original_video_audio_confirmed === true,
    'Missing human original video/audio confirmation');
  need(typeof human.reviewer === 'string' && human.reviewer.trim(), 'Missing human reviewer');
  need(review.modules?.articles?.complete === true, 'Article review coverage incomplete');
  const segments = review.modules.articles.segments;
  need(Array.isArray(segments) && segments.length === 15, 'Expected exactly 15 reviewed article segments');
  if (review.segments !== undefined) {
    need(Array.isArray(review.segments) && JSON.stringify(review.segments.map(segmentSignature)) === JSON.stringify(segments.map(segmentSignature)),
      'Top-level and module review segments disagree');
  }
  need(Array.isArray(m.clips) && m.clips.length === 15, 'Manifest must contain exactly 15 clips');
  need(Array.isArray(tl.frames) && tl.frames.length > 0, 'Timeline frames missing');
  need(tl.frame_index_base === 0, 'Timeline must use zero-based native indices');
  close(tl.video_origin_sec, 0, 'timeline video origin');
  close(review.timeaxis?.video_origin_sec, 0, 'review video origin');
  need(review.timeaxis?.frame_count === tl.frames.length, 'Review/timeline frame count mismatch');
  const result = [];
  let previousEnd = -1;
  for (let i = 0; i < 15; i++) {
    const id = `article_${String(i + 1).padStart(2, '0')}`;
    const r = segments[i];
    need((r.article_id ?? r.id) === id && r.status === 'reviewed', `${id}: wrong review ID/order/status`);
    const matches = m.clips.filter(c => (c.article_id ?? c.id) === id);
    need(matches.length === 1, `${id}: missing or duplicate manifest clip`);
    const c = matches[0], s = int(r.start_frame_index, `${id} review start`), e = int(r.end_frame_index_exclusive, `${id} review end`);
    need(s >= previousEnd && s >= 0 && e > s && e < tl.frames.length, `${id}: invalid bounds, overlap, or missing exclusive-end timeline PTS`);
    previousEnd = e;
    need(c.source_first_frame_index === s && c.source_end_frame_index_exclusive === e, `${id}: manifest/source indices differ from reviewed bounds`);
    const first = tl.frames[s], last = tl.frames[e - 1], end = tl.frames[e];
    for (const [f, index] of [[first, s], [last, e - 1], [end, e]]) {
      need(f.frame_index === index, `${id}: native timeline index mismatch`);
      int(f.pts, `${id} source PTS`);
      need(f.time_base_num === 1 && f.time_base_den === 1000, `${id}: expected native millisecond PTS`);
      close(f.source_pts_sec, f.pts / 1000, `${id} exact PTS seconds`);
      close(f.time_sec, f.source_pts_sec, `${id} native clock (origin zero)`);
    }
    need(last.pts < end.pts && first.pts <= last.pts, `${id}: non-monotonic boundary PTS`);
    close(r.start_sec, first.time_sec, `${id} reviewed start seconds`);
    close(r.end_sec, end.time_sec, `${id} reviewed end seconds`);
    close(c.requested_start_sec, first.time_sec, `${id} requested start seconds`);
    close(c.requested_end_sec, end.time_sec, `${id} requested end seconds`);
    if (c.source_native_start_pts !== undefined) need(c.source_native_start_pts === first.pts, `${id}: source start PTS mismatch`);
    if (c.source_native_end_pts_exclusive !== undefined) need(c.source_native_end_pts_exclusive === end.pts, `${id}: source end PTS mismatch`);
    if (c.source_last_frame_pts !== undefined) need(c.source_last_frame_pts === last.pts, `${id}: source last PTS mismatch`);
    if (c.requested_frame_count !== undefined) need(c.requested_frame_count === e - s, `${id}: requested frame count mismatch`);
    result.push({ id, manifest: c, first, last, end, s, e, count: e - s, duration: end.source_pts_sec - first.source_pts_sec });
  }
  return result;
}
async function main(dir) {
  dir = path.resolve(dir);
  need(fs.existsSync(dir) && fs.statSync(dir).isDirectory(), '--dir must already exist; this verifier does not wait for or start export');
  const realDir = fs.realpathSync(dir);
  need(fs.realpathSync(path.dirname(dir)) === path.dirname(realDir), 'Refusing linked final directory');
  const reportPath = path.join(dir, 'verification.json');
  need(!fs.existsSync(reportPath) || !fs.lstatSync(reportPath).isSymbolicLink(), 'Refusing linked verification.json');
  const report = {
    schema_version: 'kbc.human-final-verification/1', status: 'running', started_at: new Date().toISOString(),
    final_directory: dir, technical_verification_only: true, human_approved_editing_boundaries: true,
    independent_model_benchmark: false, editorial_accuracy_claimed: false,
    scope: 'Export fidelity to frozen human-approved editing boundaries, not independent model accuracy or new human listening.',
    thresholds: POLICY, provenance: {}, clips: [], errors: [], commands: []
  };
  let evidence;
  const save = () => { fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n', 'utf8'); };
  const json = (name, value) => { const p = path.join(evidence, name); fs.writeFileSync(p, JSON.stringify(value, null, 2) + '\n'); return p; };
  function relative(p) { return path.relative(dir, p).split(path.sep).join('/'); }
  async function run(exe, args, label, timeoutMs = 600000) {
    const no = String(report.commands.length + 1).padStart(3, '0');
    const prefix = `${no}_${label.replace(/[^a-zA-Z0-9_.-]/g, '_')}`;
    const stdoutPath = path.join(evidence, prefix + '.stdout.log');
    const stderrPath = path.join(evidence, prefix + '.stderr.log');
    const rec = { executable: exe, args, started_at: new Date().toISOString(), stdout: relative(stdoutPath), stderr: relative(stderrPath) };
    report.commands.push(rec);
    const out = fs.openSync(stdoutPath, 'wx'), err = fs.openSync(stderrPath, 'wx');
    try {
      await new Promise((resolve, reject) => {
        const child = cp.spawn(exe, args, { windowsHide: true, stdio: ['ignore', out, err] });
        let expired = false;
        const timer = setTimeout(() => { expired = true; child.kill(); }, timeoutMs);
        child.once('error', e => { clearTimeout(timer); reject(e); });
        child.once('close', (code, signal) => {
          clearTimeout(timer); rec.exit_code = code; rec.signal = signal; rec.timed_out = expired;
          rec.completed_at = new Date().toISOString();
          if (code === 0 && !expired) resolve(); else reject(new Error(`${label}: exit ${code}, signal ${signal}, timed_out=${expired}; see ${rec.stderr}`));
        });
      });
    } finally { fs.closeSync(out); fs.closeSync(err); }
    const stdout = fs.readFileSync(stdoutPath, 'utf8'), stderr = fs.readFileSync(stderrPath, 'utf8');
    return { stdout, stderr, command_index: report.commands.length - 1 };
  }
  const silent = r => { need(!r.stderr.trim(), `ffmpeg reported decode/filter errors; command ${r.command_index}`); return r; };
  try {
    const evidenceRoot = path.join(dir, 'evidence');
    if (fs.existsSync(evidenceRoot)) need(!fs.lstatSync(evidenceRoot).isSymbolicLink() && fs.statSync(evidenceRoot).isDirectory(), 'Refusing linked/non-directory evidence');
    else fs.mkdirSync(evidenceRoot);
    evidence = path.join(evidenceRoot, `verify_${new Date().toISOString().replace(/[^0-9]/g, '')}_${process.pid}`);
    fs.mkdirSync(evidence);
    report.evidence_directory = relative(evidence);
    save();
    const manifestPath = path.join(dir, 'manifest.json'), reviewPath = path.join(dir, 'human_review_simple.json');
    const timelinePath = path.join(path.dirname(dir), 'frame_timeline.json');
    const m = readJSON(manifestPath), review = readJSON(reviewPath), tl = readJSON(timelinePath);
    need(m.status === 'complete', 'Manifest is not complete; verifier will not wait/start export');
    need(fs.realpathSync(ORIGINAL) === fs.realpathSync(m.source_path), 'Manifest does not reference the designated ORIGINAL source');
    const expectedSHA = digest(m.source_sha256, 'manifest source SHA256');
    need(digest(review.source_sha256, 'review source SHA256') === expectedSHA && digest(tl.source_sha256, 'timeline source SHA256') === expectedSHA, 'Source/review/timeline SHA256 identity mismatch');
    const reviewSHA = await sha256(reviewPath), manifestSHA = await sha256(manifestPath), timelineSHA = await sha256(timelinePath);
    need(reviewSHA === attachedHash(m), 'Frozen attached human review SHA256 differs from manifest');
    need(await sha256(ORIGINAL) === expectedSHA, 'Original source content SHA256 mismatch');
    if (m.source_video_origin_sec !== undefined) close(m.source_video_origin_sec, 0, 'manifest original video origin');
    if (m.source_audio_first_sample_sec !== undefined) close(m.source_audio_first_sample_sec, 0.007, 'manifest original audio first sample', 1 / 48000);
    report.provenance = { source_path: ORIGINAL, source_sha256: expectedSHA, manifest_path: manifestPath, manifest_sha256: manifestSHA,
      frozen_review_path: reviewPath, frozen_review_sha256: reviewSHA, timeline_path: timelinePath, timeline_sha256: timelineSHA,
      verifier_path: __filename, verifier_sha256: await sha256(__filename), human_reviewer: review.human_review?.reviewer };
    const ffmpeg = ffmpegPath(m), ffprobe = m.ffprobe || KNOWN_PROBE;
    need(typeof ffprobe === 'string' && fs.existsSync(ffprobe), 'Existing ffprobe path unavailable');
    report.tools = { ffmpeg, ffprobe, node: process.version };
    const specs = validateReview(review, m, tl);
    report.preflight_passed = true; save();
    const base = ['-hide_banner', '-v', 'error', '-nostdin', '-n'];
    const threads = ['-threads', '2'];
    const num = n => n.toFixed(9);
    async function extractJPEG(args, output, label) {
      silent(await run(ffmpeg, [...base, ...args, '-frames:v', '1', '-fps_mode', 'vfr', '-q:v', '2', '-threads:v', '1', output], label, 90000));
      need(fs.existsSync(output) && fs.statSync(output).size > 0, `${label}: no JPEG extracted at exact requested PTS/frame`);
    }
    async function compareJPEG(sourceJPEG, encodedJPEG, label) {
      const result = await run(ffmpeg, ['-hide_banner', '-v', 'info', '-nostdin', '-threads', '1', '-i', sourceJPEG,
        '-threads', '1', '-i', encodedJPEG, '-filter_complex_threads', '1', '-filter_complex', '[0:v:0][1:v:0]ssim',
        '-frames:v', '1', '-f', 'null', 'NUL'], label, 30000);
      const match = [...result.stderr.matchAll(/All:([0-9.eE+-]+)/g)].pop();
      need(match && Number.isFinite(Number(match[1])), `${label}: no numeric SSIM result`);
      return Number(match[1]);
    }
    async function audioPCM(input, start, end, original, output, label) {
      const seek = Math.max(0, start - 2);
      // Absolute ORIGINAL clock with copyts; never use a review clip as source.
      // The source +0.007 audio origin is retained, not independently reset with STARTPTS.
      const filter = `atrim=start=${num(start)}:end=${num(end)},asetpts=PTS-${num(start)}/TB`;
      silent(await run(ffmpeg, [...base, '-copyts', '-seek_timestamp', '1', '-ss', num(seek), '-t', num(end - seek + 0.25),
        ...threads, '-i', input, '-map', '0:a:0', '-vn', '-af', filter, '-ac', '1', '-ar', '48000', '-c:a', 'pcm_s16le', '-f', 's16le', output], label, 90000));
      need(fs.existsSync(output), `${label}: PCM missing`);
      return { samples: pcmSamples(fs.readFileSync(output)), file: relative(output),
        clock: original ? 'ORIGINAL absolute timestamp' : 'final clip local timestamp', start_sec: start, end_sec: end, seek_sec: seek, filter };
    }
    for (const spec of specs) {
      const { id, count, duration, s, e, first, last } = spec;
      const row = { id, status: 'running', source_first_frame_index: s, source_end_frame_index_exclusive: e,
        source_first_pts: first.pts, source_last_pts: last.pts, expected_frame_count: count, expected_duration_sec: duration, audio: [], boundary_images: [] };
      report.clips.push(row); save();
      try {
        const video = path.join(dir, id + '.mp4');
        need(fs.existsSync(video) && !fs.lstatSync(video).isSymbolicLink(), `${id}: final MP4 absent or linked`);
        row.file = video; row.file_sha256 = await sha256(video);
        const declaredSHA = spec.manifest.file_sha256 ?? spec.manifest.video_sha256;
        if (declaredSHA !== undefined) need(row.file_sha256 === digest(declaredSHA, `${id} clip SHA256`), `${id}: MP4 SHA256 differs from manifest`);
        // Full audio AND video decode, exact decoded frame count, no generated fps conversion.
        const decoded = silent(await run(ffmpeg, [...base, '-xerror', ...threads, '-i', video, '-map', '0:v:0', '-map', '0:a:0',
          '-fps_mode:v', 'passthrough', '-progress', 'pipe:1', '-nostats', '-f', 'null', 'NUL'], id + '_full_decode'));
        const frameMatch = [...decoded.stdout.matchAll(/^frame=(\d+)\s*$/gm)].pop();
        const decodedCount = frameMatch ? Number(frameMatch[1]) : null;
        row.full_decode = { decoded_all_video_and_audio: true, decoded_frame_count: decodedCount, completed_progress: /^progress=end\s*$/m.test(decoded.stdout) };
        need(row.full_decode.completed_progress && decodedCount === count, `${id}: full decoded frame count ${decodedCount} != ${count}`);
        const probeResult = silent(await run(ffprobe, ['-v', 'error', '-count_frames', '-show_streams', '-show_format', '-of', 'json', video], id + '_ffprobe'));
        const probe = JSON.parse(probeResult.stdout); row.ffprobe_evidence = relative(json(id + '.ffprobe.json', probe));
        const vs = probe.streams.filter(x => x.codec_type === 'video'), as = probe.streams.filter(x => x.codec_type === 'audio');
        need(vs.length === 1 && as.length === 1, `${id}: expected exactly one video and one audio stream`);
        const v = vs[0];
        row.probe = { nb_read_frames: Number(v.nb_read_frames), nb_frames: Number(v.nb_frames), video_duration_sec: Number(v.duration),
          container_duration_sec: Number(probe.format.duration), video_start_time_sec: Number(v.start_time), audio_codec: as[0].codec_name };
        need(row.probe.nb_read_frames === count && row.probe.nb_frames === count, `${id}: ffprobe counted/declared frame count mismatch`);
        close(row.probe.video_start_time_sec, 0, `${id} local video origin`, 1 / 30000);
        close(row.probe.video_duration_sec, duration, `${id} video duration`, POLICY.video_duration_tolerance_sec);
        close(row.probe.container_duration_sec, duration, `${id} container duration`, POLICY.container_duration_tolerance_sec);
        row.probe.video_duration_difference_sec = row.probe.video_duration_sec - duration;
        row.probe.container_duration_difference_sec = row.probe.container_duration_sec - duration;
        for (const [which, f, n] of [['first', first, 0], ['last', last, count - 1]]) {
          const encodedJPEG = path.join(evidence, `${id}.${which}.encoded.jpg`), sourceJPEG = path.join(evidence, `${id}.${which}.original.jpg`);
          await extractJPEG([...threads, '-i', video, '-map', '0:v:0', '-an', '-vf', `select='eq(n,${n})'`], encodedJPEG, `${id}_${which}_encoded_jpeg`);
          const seek = Math.max(f.source_pts_sec - 2, 0);
          await extractJPEG(['-copyts', '-seek_timestamp', '1', '-ss', num(seek), '-t', num(f.source_pts_sec - seek + 1),
            ...threads, '-i', ORIGINAL, '-map', '0:v:0', '-an', '-vf', `select='eq(pts,${f.pts})'`], sourceJPEG, `${id}_${which}_original_exact_pts_jpeg`);
          const ssim = await compareJPEG(sourceJPEG, encodedJPEG, `${id}_${which}_ssim`);
          row.boundary_images.push({ boundary: which, source_frame_index: f.frame_index, source_pts: f.pts,
            source_time_base: '1/1000', source_absolute_sec: f.source_pts_sec, source_seek_sec: seek,
            encoded_frame_index: n, original_jpeg: relative(sourceJPEG), encoded_jpeg: relative(encodedJPEG),
            ssim, passed: ssim > POLICY.ssim_strictly_greater_than });
          need(ssim > POLICY.ssim_strictly_greater_than, `${id} ${which}: SSIM ${ssim} is not >0.95`);
        }
        need(duration >= 3, `${id}: clip shorter than requested 3-second audio evidence windows`);
        for (const [which, offset] of [['first', 0], ['last', duration - 3]]) {
          const sourceStart = first.source_pts_sec + offset;
          const a = await audioPCM(ORIGINAL, sourceStart, sourceStart + 3, true, path.join(evidence, `${id}.${which}.original.48kmono.s16le`), `${id}_${which}_original_audio`);
          const b = await audioPCM(video, offset, offset + 3, false, path.join(evidence, `${id}.${which}.final.48kmono.s16le`), `${id}_${which}_final_audio`);
          const lengths = { expected_samples: POLICY.audio_rate_hz * POLICY.audio_window_sec, source_samples: a.samples.length, final_samples: b.samples.length,
            final_minus_source_samples: b.samples.length - a.samples.length };
          const audio = { boundary: which, source_pcm: a.file, final_pcm: b.file, source_clock: a.clock, final_clock: b.clock,
            source_start_sec: sourceStart, source_end_sec: sourceStart + 3, final_local_offset_sec: offset, final_local_end_sec: offset + 3,
            source_seek_sec: a.seek_sec, final_seek_sec: b.seek_sec, source_filter: a.filter, final_filter: b.filter,
            sample_lengths: lengths, comparison: 'mean-centered normalized PCM correlation; only lags -1,0,+1 samples',
            codec_priming_prefix_trim_samples: 0 };
          row.audio.push(audio);
          need(Math.abs(lengths.source_samples - POLICY.audio_rate_hz * POLICY.audio_window_sec) <= 1 && Math.abs(lengths.final_samples - POLICY.audio_rate_hz * POLICY.audio_window_sec) <= 1 && Math.abs(lengths.final_minus_source_samples) <= 1,
            `${id} ${which}: unexpected PCM sample lengths (${lengths.source_samples}, ${lengths.final_samples})`);
          audio.untrimmed = bestCorrelation(a.samples, b.samples);
          audio.accepted_comparison = audio.untrimmed;
          if (!(audio.untrimmed.correlation > 0.98) && which === 'first' && as[0].codec_name === 'aac') {
            audio.start_aac_boundary_trim_attempt = bestCorrelation(a.samples, b.samples, 64);
            audio.codec_priming_prefix_trim_samples = 64;
            audio.codec_priming_trim_explanation = 'Explicitly excluded the same first 64 samples (1.333 ms at native 48 kHz) from BOTH signals for start-boundary AAC priming/transient only; no time shift or broad lag search.';
            audio.accepted_comparison = audio.start_aac_boundary_trim_attempt;
          }
          audio.passed = audio.accepted_comparison.correlation > POLICY.centered_audio_correlation_strictly_greater_than;
          need(audio.passed, `${id} ${which}: centered PCM correlation ${audio.accepted_comparison.correlation} is not >0.98`);
        }
        row.status = 'passed'; row.completed_at = new Date().toISOString();
      } catch (error) {
        row.status = 'failed'; row.error = error.stack || String(error);
        report.errors.push({ clip: id, error: row.error });
      }
      save();
      console.log(JSON.stringify({ clip: id, status: row.status, expected_frames: count, decoded_frames: row.full_decode?.decoded_frame_count }));
    }
    // Detect changing export inputs: do not bless a snapshot while its manifest/review is being replaced.
    need(await sha256(manifestPath) === manifestSHA, 'Manifest changed during verification');
    need(await sha256(reviewPath) === reviewSHA, 'Frozen review changed during verification');
    need(await sha256(timelinePath) === timelineSHA, 'Native timeline changed during verification');
    report.summary = { clips_expected: 15, clips_attempted: report.clips.length,
      clips_passed: report.clips.filter(x => x.status === 'passed').length,
      clips_failed: report.clips.filter(x => x.status === 'failed').length,
      expected_total_frames: specs.reduce((a, x) => a + x.count, 0),
      decoded_total_frames: report.clips.reduce((a, x) => a + (x.full_decode?.decoded_frame_count || 0), 0) };
    need(report.clips.length === 15 && report.summary.clips_passed === 15, 'One or more final clips failed technical fidelity verification');
    report.status = 'passed';
  } catch (error) {
    report.status = 'failed'; report.errors.push({ phase: report.preflight_passed ? 'verification' : 'preflight', error: error.stack || String(error) });
    if (evidence) json('failure.json', { status: 'failed', errors: report.errors, scope: report.scope });
  } finally {
    report.completed_at = new Date().toISOString();
    save();
  }
  console.log(JSON.stringify({ status: report.status, verification: reportPath, evidence: report.evidence_directory, summary: report.summary }));
  if (report.status !== 'passed') process.exitCode = 1;
}
if (require.main === module) {
  const args = process.argv.slice(2);
  if (args.length === 1 && args[0] === '--self-test') selfTest();
  else if (args.length === 2 && args[0] === '--dir' && args[1]) main(args[1]).catch(error => { console.error(error.stack || String(error)); process.exitCode = 1; });
  else { console.error('Usage: node verify_human_final.js --dir PATH\n       node verify_human_final.js --self-test'); process.exitCode = 2; }
}
module.exports = { centeredCorrelation, bestCorrelation, pcmSamples, validateReview, POLICY };
