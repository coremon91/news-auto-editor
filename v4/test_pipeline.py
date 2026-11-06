"""Unit tests execute exact pure functions from inference AST, without importing/loading a model."""
import ast,datetime,json,math,os,re,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent
source=ast.parse((ROOT/'infer_qwen.py').read_text(encoding='utf-8-sig'))
names={'now','read','write','parse','stitch'}
ns={'datetime':datetime,'json':json,'math':math,'os':os,'re':re,'Path':Path,
    'KINDS':{'cold_open','anchor_opening','news_item','brief','interview','live_report','outro','unknown'}}
exec(compile(ast.Module(body=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'infer_qwen.py','exec'),ns)

def seg(a=0,b=120,**kw):
    return dict(article_start_sec=a,article_end_sec=b,anchor_intro_end_sec=None,reporter_start_sec=None,reporter_end_sec=None,
                title='기사',type='news_item',continues_from_previous=False,continues_to_next=False,**kw)

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='unit_',dir=ROOT);ns['RUN']=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def parse(self,s,duration=120):return ns['parse'](json.dumps({'segments':[s]}),duration)
    def fixtures(self,left,right,decision=None):
        clips=[{'clip_id':'test_0000','original_start_sec':0,'duration_sec':120},{'clip_id':'test_0120','original_start_sec':120,'duration_sec':120}]
        ns['write'](ns['RUN']/'inputs'/'test.json',{'duration_sec':240,'source_sha256':'test','clips':clips})
        for c,segs in zip(clips,[left,right]):ns['write'](ns['RUN']/'raw'/'C'/'test'/(c['clip_id']+'.json'),{'segments':segs,'parse_error':None})
        if decision is not None:ns['write'](ns['RUN']/'seams'/'C'/'test'/'0120.json',{'same_article':decision})
    def test_parse_valid(self):self.assertIsNone(self.parse(seg())[1])
    def test_rounding_clamped(self):
        s,e=self.parse(seg(b=120.02));self.assertIsNone(e);self.assertEqual(s[0]['article_end_sec'],120)
    def test_large_overflow_rejected(self):self.assertIsNotNone(self.parse(seg(b=120.2))[1])
    def test_boolean_time_rejected(self):self.assertIsNotNone(self.parse(seg(a=False))[1])
    def test_parent_transition_rejected(self):
        s=seg(a=10,b=90);s['reporter_end_sec']=100;self.assertIsNotNone(self.parse(s)[1])
    def test_two_sided_merge(self):
        l=seg();r=seg(b=80);l['continues_to_next']=True;r['continues_from_previous']=True
        self.fixtures([l],[r]);o=ns['stitch']('test','C');self.assertEqual(len(o['segments']),1);self.assertEqual(o['segments'][0]['article_end_sec'],200)
    def test_source_reanalysis_merge(self):
        self.fixtures([seg()],[seg(b=80)],True);o=ns['stitch']('test','C');self.assertEqual(len(o['segments']),1)
    def test_source_reanalysis_split(self):
        self.fixtures([seg()],[seg(b=80)],False);o=ns['stitch']('test','C');self.assertEqual(len(o['segments']),2);self.assertEqual(o['warnings'],[])
    def test_unresolved_seam_visible(self):
        self.fixtures([seg()],[seg(b=80)]);o=ns['stitch']('test','C');self.assertTrue(any(w['error']=='unresolved_continuation' for w in o['warnings']))
    def test_same_clip_not_merged(self):
        l=seg(b=1);r=seg(a=1,b=2);l['continues_to_next']=True;r['continues_from_previous']=True
        self.fixtures([l,r],[]);o=ns['stitch']('test','C');self.assertEqual(len(o['segments']),2)

if __name__=='__main__':unittest.main()
