"""Unit tests for kbc_dataset (stage 2: training dataset builder) and feedback capture.
Run from v4/:  python -B -m unittest test_kbc_dataset -v
Uses records/2026-10-28 read-only plus synthetic broadcasts in temp dirs.
No video, model, GPU or network needed.
"""
import copy
import hashlib
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from kbc_dataset import build, examples, splits
from kbc_dataset.common import read_json
from kbc_dataset.evidence import load_evidence
from kbc_dataset.feedback import FeedbackStore, final_to_label
from kbc_dataset.labels import load_label

HERE = Path(__file__).resolve().parent
REC = HERE / 'records' / '2026-10-28'
HUMAN = REC / 'final' / 'human_review_simple.json'


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    return path


def synthetic(root, date, video_id, n=3, needs_review=False, label_source='audio_match',
              clip_ids=None, anchors=True):
    """A 300 s fake broadcast with n articles of 80 s starting at 20 s."""
    src = sha(video_id + date)
    d = root / video_id
    asset = {'asset_id': video_id, 'broadcast_date': date, 'source_sha256': src,
             'source_url': f'https://www.youtube.com/watch?v={video_id}', 'duration_sec': 300.0,
             'video_fps': 30.0, 'video_origin_sec': 0.0}
    samples = [{'frame_index': int(t * 30), 'time_sec': float(t),
                'faces': [{'center_normalized': [0.5, 0.4], 'size_normalized': [0.1, 0.2],
                           'score': 0.9}] if t % 20 == 0 else []} for t in range(0, 300, 5)]
    write(d / 'signals.json', {'schema_version': 'kbc.refined-signals/1', 'asset': asset,
                               'cuts': [{'frame_index': int(t * 30), 'time_sec': float(t)}
                                        for t in (20, 100, 180, 260)],
                               'samples': samples})
    write(d / 'stt.json', {'schema_version': 'kbc.stt/1', 'source_sha256': src,
                           'sentences': [{'start_sec': t + 1.0, 'end_sec': t + 9.0,
                                          'text': f'{video_id} 문장 {t}'} for t in range(0, 300, 10)]})
    arts = []
    for i in range(n):
        s, e = 20 + 80 * i, 100 + 80 * i
        arts.append({'article_id': f'article_{i+1:02}', 'title': f'{video_id} 기사 {i+1}',
                     'start_frame_index': s * 30, 'end_frame_index_exclusive': e * 30,
                     'start_sec': float(s), 'end_sec': float(e), 'confidence': 0.9,
                     'needs_review': needs_review and i == 1,
                     'clip_video_id': (clip_ids or {}).get(i, f'{video_id}_clip{i}'),
                     'anchor': None})
    write(d / 'label.json', {'schema_version': 'kbc.boundary-labels/1', 'asset_id': video_id,
                             'broadcast_date': date, 'source_url': asset['source_url'],
                             'source_sha256': src, 'label_source': label_source,
                             'human_verified': label_source == 'human_review',
                             'timeaxis': {'frame_count': 9000, 'frame_count_estimated': True,
                                          'video_origin_sec': 0},
                             'articles': arts})
    entry = {'label': str(d / 'label.json'), 'signals': str(d / 'signals.json'),
             'stt': str(d / 'stt.json'), 'anchors': None}
    if anchors:
        faces = [{'time_sec': float(t), 'face_index': 0, 'bbox_normalized': [0.4, 0.3, 0.1, 0.2],
                  'anchor': 'female' if (t // 80) % 2 == 0 else 'male'} for t in range(20, 300, 1)]
        write(d / 'anchors.json', {'schema_version': 'kbc.anchor-faces/1', 'asset_id': video_id,
                                   'source_sha256': src, 'faces': faces})
        entry['anchors'] = str(d / 'anchors.json')
    return entry


def entries_of(*rows):
    return [{k: (Path(v) if v else None) for k, v in r.items()} for r in rows]


class TempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='kbcds-'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class LabelTests(TempDir):
    def test_human_final_1028(self):
        asset = read_json(REC / 'signals.json')['asset']
        label = load_label(HUMAN, asset=asset)
        self.assertEqual(label['asset_id'], 'l8kl_k2YpoY')
        self.assertEqual(label['broadcast_date'], '2026-10-28')
        self.assertEqual(label['label_source'], 'human_review')
        self.assertEqual(len(label['articles']), 15)
        self.assertTrue(label['trainable'])
        self.assertEqual(label['articles'][0]['start_frame_index'], 1775)
        self.assertEqual(label['label_sha256'], hashlib.sha256(HUMAN.read_bytes()).hexdigest())

    def test_human_final_needs_asset(self):
        with self.assertRaises(ValueError):
            load_label(HUMAN)

    def test_boundary_needs_review_excluded(self):
        e = synthetic(self.tmp, '2026-11-01', 'vidA', needs_review=True)
        label = load_label(e['label'])
        self.assertFalse(label['trainable'])
        self.assertIn('article_02', label['exclusion_reasons'][0])

    def test_overlap_and_bad_values_rejected(self):
        e = synthetic(self.tmp, '2026-11-01', 'vidA')
        doc = read_json(e['label'])
        bad = copy.deepcopy(doc)
        bad['articles'][1]['start_frame_index'] -= 30
        write(self.tmp / 'bad1.json', bad)
        with self.assertRaises(ValueError):
            load_label(self.tmp / 'bad1.json')
        named = copy.deepcopy(doc)
        named['articles'][0]['anchor'] = 'anchor_A'  # stage 1 before naming clusters
        write(self.tmp / 'named.json', named)
        self.assertIsNone(load_label(self.tmp / 'named.json')['articles'][0]['anchor'])
        bad = copy.deepcopy(doc)
        bad['articles'][0]['anchor'] = 3
        write(self.tmp / 'bad2.json', bad)
        with self.assertRaises(ValueError):
            load_label(self.tmp / 'bad2.json')
        bad = copy.deepcopy(doc)
        bad['broadcast_date'] = '11/01'
        write(self.tmp / 'bad3.json', bad)
        with self.assertRaises(ValueError):
            load_label(self.tmp / 'bad3.json')


class SplitTests(TempDir):
    def labels(self, dates):
        return [load_label(synthetic(self.tmp, d, 'v' + d.replace('-', ''))['label']) for d in dates]

    def test_deterministic_and_order_independent(self):
        dates = [f'2026-{m:02}-{d:02}' for m in (9, 10, 11) for d in (1, 8, 15, 22)]
        labels = self.labels(dates)
        a = splits.assign(splits.new_split_file(), labels, now='t')
        b = splits.assign(splits.new_split_file(), list(reversed(labels)), now='t')
        self.assertEqual(a, b)
        self.assertEqual(set(a.values()) <= set(splits.SPLITS), True)

    def test_assignments_never_move(self):
        labels = self.labels(['2026-11-01', '2026-11-02'])
        doc = splits.new_split_file()
        splits.assign(doc, labels, pins={'2026-11-01': 'test'})
        with self.assertRaises(ValueError):
            splits.assign(doc, labels, pins={'2026-11-01': 'train'})
        doc2 = splits.new_split_file(seed='other-seed', test_ratio=0.0, val_ratio=0.0)
        doc2['assignments'] = copy.deepcopy(doc['assignments'])
        table = splits.assign(doc2, labels)
        self.assertEqual(table['2026-11-01'], 'test')

    def test_split_file_roundtrip(self):
        doc = splits.new_split_file()
        splits.assign(doc, self.labels(['2026-11-03']))
        splits.save_split_file(self.tmp / 's.json', doc)
        self.assertEqual(splits.load_split_file(self.tmp / 's.json'), doc)

    def test_leak_detection(self):
        doc = splits.new_split_file()
        t = load_label(synthetic(self.tmp, '2026-11-05', 'evalvid')['label'])
        splits.assign(doc, [t], pins={'2026-11-05': 'test'})
        same_date = load_label(synthetic(self.tmp, '2026-11-05', 'other')['label'])
        with self.assertRaises(splits.LeakError):
            splits.check_no_leak(doc, {'train': [same_date], 'test': [t]})
        reused_clip = load_label(synthetic(self.tmp, '2026-11-06', 'x',
                                           clip_ids={0: 'evalvid_clip0'})['label'])
        with self.assertRaises(splits.LeakError):
            splits.check_no_leak(doc, {'train': [reused_clip]})
        clean = load_label(synthetic(self.tmp, '2026-11-07', 'y')['label'])
        splits.check_no_leak(doc, {'train': [clean]})

    def test_retrieval_pool_excludes_eval_and_target(self):
        labels = self.labels(['2026-11-01', '2026-11-02', '2026-11-03', '2026-11-04'])
        doc = splits.new_split_file()
        splits.assign(doc, labels, pins={'2026-11-01': 'test', '2026-11-02': 'val',
                                         '2026-11-03': 'train', '2026-11-04': 'train'})
        pool = splits.retrieval_pool(doc, labels)
        self.assertEqual([x['broadcast_date'] for x in pool], ['2026-11-03', '2026-11-04'])
        pool = splits.retrieval_pool(doc, labels, target=labels[2])
        self.assertEqual([x['broadcast_date'] for x in pool], ['2026-11-04'])


class ExampleTests(TempDir):
    def test_real_broadcast_windows(self):
        ev = load_evidence(REC / 'signals.json', REC / 'stt_aligned.json')
        label = load_label(HUMAN, asset=ev.asset)
        recs = examples.build_records(label, ev, 'train')
        seen = set()
        for r in recs:
            self.assertEqual([m['role'] for m in r['messages']], ['system', 'user', 'assistant'])
            ans = json.loads(r['messages'][2]['content'])
            w = r['metadata']['window']
            for a in ans['articles']:
                self.assertTrue(w['start_sec'] <= a['start_sec'] < a['end_sec'] <= w['end_sec'])
                self.assertIn(a['anchor'], ('female', 'male', None))
            seen.update(r['metadata']['article_ids'])
            self.assertIn('[장면 전환', r['messages'][1]['content'])
        self.assertEqual(len(seen), 15)
        self.assertEqual(recs[-1]['metadata']['window']['end_sec'], 1116.428)
        whole = examples.build_records(label, ev, 'train', window_sec=None)
        self.assertEqual(len(whole), 1)
        self.assertEqual(len(json.loads(whole[0]['messages'][2]['content'])['articles']), 15)
        # The first article's anchor intro must be inside its window text.
        self.assertIn('59.', recs[0]['messages'][2]['content'])

    def test_anchor_from_evidence_and_window_flags(self):
        e = synthetic(self.tmp, '2026-11-01', 'vidA')
        ev = load_evidence(e['signals'], e['stt'], e['anchors'])
        label = load_label(e['label'])
        recs = examples.build_records(label, ev, 'train', window_sec=120, stride_sec=100)
        first = json.loads(recs[0]['messages'][2]['content'])['articles']
        self.assertEqual(first[0]['anchor'], 'female')
        self.assertTrue(first[-1]['ends_after_window'])
        second = json.loads(recs[1]['messages'][2]['content'])['articles']
        self.assertEqual(second[0]['anchor'], 'male')
        self.assertEqual(second[-1]['anchor'], 'female')
        self.assertIn('여성 앵커', recs[0]['messages'][1]['content'])

    def test_source_mismatch_rejected(self):
        a = synthetic(self.tmp, '2026-11-01', 'vidA')
        b = synthetic(self.tmp, '2026-11-02', 'vidB')
        with self.assertRaises(ValueError):
            examples.build_records(load_label(a['label']), load_evidence(b['signals'], b['stt']), 'train')
        with self.assertRaises(ValueError):
            load_evidence(a['signals'], b['stt'])


class BuildTests(TempDir):
    def make_inputs(self):
        rows = [synthetic(self.tmp, f'2026-11-{d:02}', f'vid{d:02}') for d in range(1, 7)]
        rows.append(synthetic(self.tmp, '2026-11-09', 'pending', needs_review=True))
        return entries_of(*rows)

    def test_versioned_build_is_pinned(self):
        entries = self.make_inputs()
        pins = {'2026-11-01': 'test', '2026-11-02': 'val'}
        doc = splits.new_split_file(test_ratio=0.0, val_ratio=0.0)
        v1, out, manifest, created = build.build(entries, doc, self.tmp / 'ds', pins=pins, now='t1')
        self.assertTrue(created)
        self.assertTrue(v1.startswith('kbcds-'))
        v2, _, _, created2 = build.build(entries, copy.deepcopy(doc), self.tmp / 'ds', now='t2')
        self.assertEqual(v1, v2)
        self.assertFalse(created2)
        for name, meta in manifest['files'].items():
            self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), meta['sha256'])
        by_split = {b['asset_id']: b['split'] for b in manifest['broadcasts']}
        self.assertEqual(by_split['vid01'], 'test')
        self.assertEqual(by_split['vid02'], 'val')
        self.assertEqual(manifest['excluded'][0]['asset_id'], 'pending')
        for b in manifest['broadcasts']:
            self.assertRegex(b['source_sha256'], '^[0-9a-f]{64}$')
            self.assertTrue(b['source_url'].endswith(b['asset_id']))
            self.assertEqual({x['role'] for x in b['evidence']}, {'signals', 'stt', 'anchors'})
        train = (out / 'train.jsonl').read_text(encoding='utf-8')
        self.assertNotIn('vid01', train)
        self.assertNotIn('vid02', train)
        self.assertIn('vid01', (out / 'test.jsonl').read_text(encoding='utf-8'))
        pool = read_json(out / 'retrieval_pool.json')['broadcasts']
        self.assertNotIn('vid01', {p['asset_id'] for p in pool})
        self.assertNotIn('vid02', {p['asset_id'] for p in pool})
        # Tampering with a pinned file is detected, never silently rewritten.
        with open(out / 'train.jsonl', 'a', encoding='utf-8') as f:
            f.write('{}\n')
        with self.assertRaises(FileExistsError):
            build.build(entries, copy.deepcopy(doc), self.tmp / 'ds')

    def test_label_change_gives_new_version(self):
        entries = self.make_inputs()
        doc = splits.new_split_file()
        v1, *_ = build.build(entries, doc, self.tmp / 'ds')
        lab = read_json(entries[3]['label'])
        lab['articles'][0]['title'] = '수정된 제목'
        write(entries[3]['label'], lab)
        v2, *_ = build.build(entries, doc, self.tmp / 'ds')
        self.assertNotEqual(v1, v2)

    def test_eval_broadcast_cannot_reenter_training(self):
        entries = self.make_inputs()
        doc = splits.new_split_file()
        build.build(entries, doc, self.tmp / 'ds', pins={'2026-11-03': 'test'})
        # Same broadcast re-labelled later must stay in test.
        _, out, manifest, _ = build.build(entries, doc, self.tmp / 'ds2')
        self.assertEqual({b['asset_id']: b['split'] for b in manifest['broadcasts']}['vid03'], 'test')
        # A new video reusing a test clip id is a leak.
        extra = synthetic(self.tmp, '2026-11-20', 'reuse', clip_ids={0: 'vid03_clip0'})
        doc2 = copy.deepcopy(doc)
        with self.assertRaises(splits.LeakError):
            build.build(entries + entries_of(extra), doc2, self.tmp / 'ds3',
                        pins={'2026-11-20': 'train'})

    def test_human_review_supersedes_audio_match(self):
        auto = synthetic(self.tmp, '2026-11-01', 'vidA')
        human_dir = self.tmp / 'human'
        lab = read_json(auto['label'])
        lab.update(label_source='human_review', human_verified=True)
        lab['articles'][0]['start_sec'] = 21.0
        lab['articles'][0]['start_frame_index'] = 630
        write(human_dir / 'label.json', lab)
        human = dict(auto, label=str(human_dir / 'label.json'))
        _, out, manifest, _ = build.build(entries_of(auto, human), splits.new_split_file(),
                                          self.tmp / 'ds', pins={'2026-11-01': 'train'})
        self.assertEqual(manifest['broadcasts'][0]['label']['label_source'], 'human_review')
        self.assertEqual(len(manifest['superseded']), 1)

    def test_cli(self):
        rows = [synthetic(self.tmp, f'2026-11-{d:02}', f'vid{d:02}') for d in (1, 2)]
        inputs = write(self.tmp / 'inputs.json', {'broadcasts': [
            {k: v for k, v in r.items() if v} for r in rows]})
        args = ['--inputs', str(inputs), '--splits', str(self.tmp / 'splits.json'),
                '--out', str(self.tmp / 'ds'), '--pin', '2026-11-01=test']
        self.assertEqual(build.main(args), 0)
        saved = splits.load_split_file(self.tmp / 'splits.json')
        self.assertEqual(saved['assignments']['2026-11-01']['split'], 'test')
        self.assertEqual(build.main(args), 0)


class FeedbackTests(TempDir):
    def asset(self):
        return read_json(REC / 'signals.json')['asset']

    def event(self, eid='evt-00000001', kind='bounds', **kw):
        e = {'schema_version': 'kbc.review-event/1', 'event_id': eid,
             'source_sha256': self.asset()['source_sha256'], 'asset_id': 'l8kl_k2YpoY',
             'article_id': 'article_01', 'kind': kind,
             'before': {'start_frame_index': 1648, 'end_frame_index_exclusive': 6304},
             'after': {'start_frame_index': 1775, 'end_frame_index_exclusive': 6304},
             'client_time': '2026-12-09T00:00:00Z'}
        e.update(kw)
        return e

    def test_append_only_dedupe(self):
        store = FeedbackStore(self.tmp / 'fb')
        acked, new = store.append_events([self.event(), self.event('evt-00000002', 'title')])
        self.assertEqual((len(acked), new), (2, 2))
        acked, new = FeedbackStore(self.tmp / 'fb').append_events([self.event()])
        self.assertEqual((acked, new), (['evt-00000001'], 0))
        self.assertEqual(len(store.events(self.asset()['source_sha256'])), 2)
        with self.assertRaises(ValueError):
            store.append_events([self.event('evt-3', 'bounds')])
        with self.assertRaises(ValueError):
            store.append_events([self.event('evt-00000004', 'delete_everything')])
        with self.assertRaises(ValueError):
            store.append_events([self.event('evt-00000005')], expected_sha='0' * 64)

    def test_final_becomes_same_label_format(self):
        final = read_json(HUMAN)
        label_doc = final_to_label(final, self.asset())
        self.assertEqual(label_doc['schema_version'], 'kbc.boundary-labels/1')
        store = FeedbackStore(self.tmp / 'fb')
        final_path, label_path = store.save_final(final, self.asset())
        self.assertEqual(store.save_final(final, self.asset()), (final_path, label_path))
        a = load_label(label_path)
        b = load_label(HUMAN, asset=self.asset())
        keys = ('article_id', 'title', 'start_frame_index', 'end_frame_index_exclusive',
                'start_sec', 'end_sec')
        self.assertEqual([{k: x[k] for k in keys} for x in a['articles']],
                         [{k: x[k] for k in keys} for x in b['articles']])
        self.assertEqual(a['label_source'], 'human_review')
        self.assertTrue(a['trainable'])

    def test_drafts_never_become_labels(self):
        draft = read_json(HUMAN)
        draft['human_verified'] = False
        with self.assertRaises(ValueError):
            final_to_label(draft, self.asset())
        partial = read_json(HUMAN)
        partial['modules']['articles']['segments'][3]['status'] = 'needs_correction'
        with self.assertRaises(ValueError):
            final_to_label(partial, self.asset())


class ServerTests(TempDir):
    def setUp(self):
        super().setUp()
        import serve_feedback
        run = self.tmp / 'run'
        run.mkdir()
        sig = read_json(REC / 'signals.json')
        self.video = self.tmp / 'source.webm'
        self.video.write_bytes(b'0123456789')
        sig['asset']['source_path'] = str(self.video)
        write(run / 'signals.json', sig)
        (run / 'review_simple.html').write_text('<html>ok</html>', encoding='utf-8')
        self.sha = sig['asset']['source_sha256']
        self.fb = self.tmp / 'fb'
        self.server = serve_feedback.make_server(run, self.fb)
        self.base = f'http://127.0.0.1:{self.server.server_address[1]}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        super().tearDown()

    def call(self, path, body=None, ctype='application/json', headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers=dict(headers or {}))
        if data is not None:
            req.add_header('Content-Type', ctype)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def test_events_final_and_static(self):
        ev = FeedbackTests.event(FeedbackTests(), 'evt-srv-0001')
        code, body = self.call('/api/feedback/events', {'events': [ev]})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body), {'acked': ['evt-srv-0001'], 'written': 1})
        code, body = self.call('/api/feedback/events', {'events': [ev]})
        self.assertEqual(json.loads(body)['written'], 0)
        self.assertEqual(json.loads(self.call('/api/feedback/status')[1])['events'], 1)
        code, _ = self.call('/api/feedback/events', {'events': [ev]}, ctype='text/plain')
        self.assertEqual(code, 415)
        code, _ = self.call('/api/feedback/events', {'events': [dict(ev, event_id='evt-srv-0002',
                                                                     source_sha256='0' * 64)]})
        self.assertEqual(code, 400)
        code, body = self.call('/api/feedback/final', read_json(HUMAN))
        self.assertEqual(code, 200, body)
        labels = list((self.fb / self.sha / 'labels').glob('*.json'))
        self.assertEqual(len(labels), 1)
        self.assertEqual(len(load_label(labels[0])['articles']), 15)
        self.assertEqual(self.call('/review_simple.html')[1], b'<html>ok</html>')
        self.assertEqual(self.call('/source', headers={'Range': 'bytes=2-4'}), (206, b'234'))
        self.assertEqual(self.call('/signals.json')[0], 200)
        for bad in ('/../test_kbc_dataset.py', '/%2e%2e/x.json', '/C:/x.json', '/x.py'):
            self.assertEqual(self.call(bad)[0], 404, bad)


@unittest.skipUnless(shutil.which('node'), 'node not installed')
class ReviewUiFeedbackTests(unittest.TestCase):
    """Runs the real review_simple.html script in node with a fake http page and server."""

    def test_events_queue_until_server_ack(self):
        from refine_review_simple import HTML
        sig = read_json(REC / 'signals.json')
        frames = read_json(REC / 'frame_timeline.json')['frames']
        proposals = read_json(REC / 'article_candidates.json')
        payload = dict(asset=sig['asset'], times=[f['time_sec'] for f in frames] + [sig['asset']['duration_sec']],
                       nominal_fps=30, proposals=proposals, candidate_digest='synthetic-test',
                       clips=[], posters=[], source_uri='file:///x.webm', ai_review=None)
        full = HTML.split('<script>')[1].split('</script>')[0]
        logic = full.split("$('assetInfo').textContent=")[0]
        program = r'''
const vm=require('node:vm');let input='';process.stdin.on('data',s=>input+=s);process.stdin.on('end',async()=>{
 const q=JSON.parse(input),nodes={payload:{textContent:JSON.stringify(q.payload)}},store={},posts=[];let fail=true;
 const document={getElementById:id=>nodes[id]??(nodes[id]={value:'',checked:false,textContent:''})};
 const fetch=async(url,opt)=>{posts.push([url,JSON.parse(opt.body)]);if(fail)return {ok:false,status:503,json:async()=>({})};
   return {ok:true,status:200,json:async()=>({acked:JSON.parse(opt.body).events.map(e=>e.event_id)})};};
 const ctx=vm.createContext({document,console,localStorage:{setItem(k,v){store[k]=v},getItem(k){return store[k]??null}},
   window:{},setTimeout:()=>0,clearTimeout(){},location:{protocol:'http:'},fetch,crypto:require('node:crypto')});
 vm.runInContext(q.logic,ctx);
 const r=await vm.runInContext(`(async()=>{
  rows[0].title='new';record('title',0,'old','new');await flush();
  const pending=queue.length,text1=$('disk').textContent,stored=JSON.parse(localStorage.getItem(QKEY)).length;
  return {pending,text1,stored,source:SOURCE};})()`,ctx);
 fail=false;
 const r2=await vm.runInContext(`(async()=>{await flush();return {pending2:queue.length,text2:$('disk').textContent,stored2:JSON.parse(localStorage.getItem(QKEY)).length};})()`,ctx);
 console.log(JSON.stringify({...r,...r2,posts}));
});'''
        res = subprocess.run(['node', '-e', program], input=json.dumps(dict(logic=logic, payload=payload)),
                             text=True, encoding='utf-8', capture_output=True, check=True)
        out = json.loads(res.stdout)
        self.assertEqual(out['pending'], 1)
        self.assertEqual(out['stored'], 1)
        self.assertIn('디스크 미저장', out['text1'])
        self.assertEqual(out['source'], 'source')
        self.assertEqual((out['pending2'], out['stored2']), (0, 0))
        self.assertEqual(len(out['posts']), 2)
        self.assertEqual(out['text2'], '디스크 저장 완료 · 서버 확인 1건')
        sent = out['posts'][-1][1]['events'][0]
        self.assertEqual(out['posts'][-1][0], '/api/feedback/events')
        self.assertEqual(sent['kind'], 'title')
        self.assertEqual((sent['before'], sent['after']), ('old', 'new'))
        self.assertEqual(sent['source_sha256'], sig['asset']['source_sha256'])
        # Event accepted by the real store validator.
        FeedbackStore(tempfile.mkdtemp()).append_events([sent])


if __name__ == '__main__':
    unittest.main()
