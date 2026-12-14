"""Pure timecode, generated JS syntax, mapping, import and export-guard tests.
Run: python -B -m unittest test_refine_review_simple -v
No browser or media/candidate modifications.
"""
import json
import subprocess
import unittest
from pathlib import Path
from refine_review_simple import HTML, frame_to_tc, tc_to_frame, nominal_rate
from refine_review import load_run
from evaluate_refinement import check_human, check_module, validate_intervals

RUN = Path(r'D:\data\kbc\v4\runs\refinement_20261103_1028')


class TimecodeTests(unittest.TestCase):
    def test_every_frame_roundtrip(self):
        for n in range(120001):
            self.assertEqual(tc_to_frame(frame_to_tc(n)), n)
        for n in (10800000, 108000000):
            self.assertEqual(tc_to_frame(frame_to_tc(n)), n)

    def test_ndf_not_elapsed(self):
        self.assertEqual(nominal_rate(30000 / 1001), 30)
        self.assertEqual(tc_to_frame('00:01:00:00'), 1800)
        self.assertAlmostEqual(1800 / (30000 / 1001), 60.06)
        self.assertEqual(frame_to_tc(1799), '00:00:59:29')
        self.assertEqual(frame_to_tc(1800), '00:01:00:00')
        self.assertEqual(frame_to_tc(108000), '01:00:00:00')

    def test_invalid(self):
        for text in ('00:60:00:00', '00:00:60:00', '00:00:00:30', '-1:00:00:00', '0:00:00:00', '00:00:00;01', '12', '00:00:00:00 '):
            with self.assertRaises(ValueError, msg=text):
                tc_to_frame(text)
        for n in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                frame_to_tc(n)

    def test_javascript_and_schema(self):
        signals, frames, proposals, source = load_run(RUN, verify_source=False)
        payload = dict(asset=signals['asset'], times=[f['time_sec'] for f in frames]+[signals['asset']['duration_sec']], nominal_fps=30, proposals=proposals, candidate_digest='synthetic-test', clips=[f'review_clips/article_{i+1:02}.mp4' for i in range(len(proposals['articles']))], posters=[f'review_clips/article_{i+1:02}.jpg' for i in range(len(proposals['articles']))], source_uri=source.as_uri(), ai_review=None)
        full = HTML.split('<script>')[1].split('</script>')[0]
        logic = full.split("$('assetInfo').textContent=")[0]
        program = r'''
const vm=require('node:vm');let input='';process.stdin.setEncoding('utf8');process.stdin.on('data',s=>input+=s);process.stdin.on('end',()=>{
 const q=JSON.parse(input), nodes={payload:{textContent:JSON.stringify(q.payload)}};
 const document={getElementById:id=>nodes[id]??(nodes[id]={value:'',checked:false,textContent:''})};
 const ctx=vm.createContext({document,console,localStorage:{setItem(){},getItem(){return null;}},window:{},setTimeout});
 new vm.Script(q.full); // parse entire browser script, not just test subset
 vm.runInContext(q.logic,ctx);
 const result=vm.runInContext(`(()=>{
 const assert=(p,m)=>{if(!p)throw Error(m)};
 for(let n=0;n<120001;n++)assert(parseTC(frameTC(n))===n,'JS roundtrip '+n);
 for(const s of ['00:60:00:00','00:00:60:00','00:00:00:30','00:00:00;01']){let rejected=false;try{parseTC(s)}catch(e){rejected=true}assert(rejected,'bad TC accepted');}
 for(let n=0;n<N;n+=137){assert(frameAt(T[n]+1e-7)===n,'timeline exact '+n);assert(frameAt((T[n]+T[n+1])/2)===n,'timeline midpoint '+n);}
 assert(frameAt(T[N])===N-1,'sentinel mapping');
 const initial=clone(rows);let failed=false;try{finalOutput()}catch(e){failed=true}assert(failed,'unguarded final export');
 $('reviewer').value='synthetic test only';rows.forEach(a=>a.status='reviewed');
 $('direct').checked=true; $('complete').checked=false;failed=false;try{finalOutput()}catch(e){failed=true}assert(failed,'missing coverage accepted');
 $('complete').checked=true;
 // Repair seeded conflicts only in this isolated test, not on disk.
 for(let i=1;i<rows.length;i++){if(rows[i].start_frame_index<rows[i-1].end_frame_index_exclusive)rows[i].start_frame_index=rows[i-1].end_frame_index_exclusive;}
 validate(rows,false);
 const final=finalOutput();assert(final.human_verified===true,'human final flag');assert(draft().human_verified===false,'draft human flag');
 const snap=clone(rows);rows[1].start_frame_index=rows[0].start_frame_index;failed=false;try{finalOutput()}catch(e){failed=true}assert(failed,'overlap accepted');rows=snap;
 const legacy=clone(final);loadDraft(legacy);assert(rows.every(a=>a.status==='unreviewed'),'legacy auto confirmed');assert(!$('direct').checked&&!$('complete').checked,'legacy restored checks');
 const d=draft();d.articles[0].notes='부분 수정 메모';d.articles[0].status='needs_correction';loadDraft(d);assert(rows[0].notes==='부분 수정 메모','partial notes lost');assert(rows[0].status==='needs_correction','partial status lost');
 d.source_sha256='x';failed=false;try{loadDraft(d)}catch(e){failed=true}assert(failed,'wrong source import accepted');
 rows=clone(initial);uis=rows.map(a=>({title:{value:a.title},status:{value:a.status},mode:'clip',video:{currentTime:0,readyState:1,poster:D.posters[0],pause(){},load(){},removeAttribute(k){delete this[k]}},modeLabel:{},clock:{},seek:{},stop:null}));
 rows[0].status='reviewed';$('direct').checked=true;$('complete').checked=true;applyAITitle(0,'GGM · 조선내화');assert(rows[0].title==='GGM · 조선내화'&&uis[0].title.value===rows[0].title,'AI title not applied');assert(rows[0].status==='unreviewed'&&!$('direct').checked&&!$('complete').checked,'AI title retained human confirmation');assert(rows[0].ai_applied.at(-1).type==='title','AI title audit missing');
 seekSource(0,rows[0].start_frame_index);assert(uis[0].video.poster===undefined&&uis[0].mode==='original','source retains stale poster');showClip(0);assert(uis[0].video.poster===D.posters[0]&&uis[0].mode==='clip','clip poster not restored');
 D.ai_review={articles:[{article_id:rows[12].article_id,suggested_end_frame_index_exclusive:25000},{article_id:rows[13].article_id,suggested_start_frame_index:25000}]};assert(pairedBoundaryNote(12,D.ai_review.articles[0]).includes('13번')&&pairedBoundaryNote(13,D.ai_review.articles[1]).includes('14번'),'paired boundary note missing');
 return final;
 })()`,ctx);
 console.log(JSON.stringify(result));
});'''
        result = subprocess.run(['C:\\Program Files\\nodejs\\node.exe', '-e', program], input=json.dumps(dict(full=full, logic=logic, payload=payload)), text=True, encoding='utf-8', capture_output=True, check=True)
        annotation = json.loads(result.stdout)
        check_human(annotation, signals['asset'], len(frames))
        check_module(annotation['modules']['articles'], len(frames))
        validate_intervals(annotation['modules']['articles']['segments'], len(frames))
        self.assertEqual(len(annotation['segments']), 15)
        for a in annotation['segments']:
            self.assertEqual(a['start_sec'], frames[a['start_frame_index']]['time_sec'])


if __name__ == '__main__':
    unittest.main()
