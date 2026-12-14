"""Integration checks using a short source excerpt. Fixtures are not article labels or evaluation gold."""
import json,shutil,tempfile,unittest
from pathlib import Path
import export_review as e
ROOT=Path(__file__).resolve().parent;ACTUAL=ROOT/'runs'/'baseline_20261103';VID='l8kl_k2YpoY'
class MediaExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='unit_media_',dir=ROOT);self.run=Path(self.temp.name)
        self.old_run=e.RUN;self.old_event=e.event;e.RUN=self.run;e.event=lambda *a,**kw:None
        self.asset=e.read(ACTUAL/'assets'/VID/'asset.json');self.stt=e.read(ACTUAL/'assets'/VID/'stt.json')
        out=self.run/'assets'/VID;out.mkdir(parents=True)
        e.write(out/'asset.json',self.asset);e.write(out/'stt.json',self.stt)
        shutil.copyfile(ACTUAL/'assets'/VID/'audio_16k.wav',out/'audio_16k.wav')
    def tearDown(self):e.RUN=self.old_run;e.event=self.old_event;self.temp.cleanup()
    def prediction(self,a,b,warnings=None):
        s={'segment_id':'unit-fixture-C-001','article_start_sec':a,'article_end_sec':b,'anchor_intro_end_sec':None,
           'reporter_start_sec':None,'reporter_end_sec':None,'type':'unknown','title':'UNIT FIXTURE, NOT AN ARTICLE LABEL','review_status':'unreviewed'}
        e.write(self.run/'predictions'/'C'/f'{VID}.json',{'asset_id':VID,'duration_sec':self.asset['duration_sec'],
            'source_sha256':self.asset['source_sha256'],'segments':[s],'warnings':warnings or []})
    def test_crossing_word_diagnostics(self):
        w=next(w for w in self.stt['words'] if w['end_sec']-w['start_sec']>.15);t=(w['start_sec']+w['end_sec'])/2
        a=e.diagnostics(self.asset,self.stt['words'],t,'start');b=e.diagnostics(self.asset,self.stt['words'],t,'end')
        self.assertTrue(a['crossing_words']);self.assertLessEqual(a['proposed_word_safe_sec'],w['start_sec'])
        self.assertGreaterEqual(b['proposed_word_safe_sec'],w['end_sec']);self.assertFalse(a['human_verified'])
    def test_actual_ffmpeg_export_and_stale_guard(self):
        self.prediction(60.4,62.8);rows=e.export(VID);self.assertEqual(len(rows),1)
        r=rows[0];self.assertTrue(Path(r['video_file']).exists());self.assertTrue(r['review_only'])
        self.assertLess(abs(r['encoded_duration_sec']-(r['export_end_sec']-r['export_start_sec'])),.25)
        self.prediction(60.4,63.8)
        with self.assertRaisesRegex(RuntimeError,'stale'):e.export(VID)
    def test_incomplete_scope_blocked(self):
        self.prediction(60,62,[{'error':'not_run'}])
        with self.assertRaisesRegex(RuntimeError,'incomplete'):e.export(VID)
if __name__=='__main__':unittest.main()
