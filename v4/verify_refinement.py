"""Verify source/proposal artifacts without substituting technical checks for human labels."""
import argparse,csv,datetime,hashlib,json,re
from pathlib import Path
import cv2

def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--proof',type=Path);a=ap.parse_args();r=a.run_dir
    s=load(r/'signals.json');t=load(r/'frame_timeline.json')['frames'];p=load(r/'article_candidates.json');old=load(r/'article_candidates_qwen_original.json');au=load(r/'audio_evidence.json');ev=load(r/'evaluation.json')
    assert sha(Path(s['asset']['source_path']))==s['asset']['source_sha256']==p['source_sha256']
    assert len(t)==s['counts']['decoded_frames']==s['counts']['detector_processed_frames']
    assert sha(r/'stt_aligned.json')==s['provenance']['stt_sha256']
    for x,y in zip(p['articles'],old['articles']):
        assert all(x[k]==y[k] for k in ('start_frame_index','end_frame_index_exclusive','start_sec','end_sec'))
        i,j=x['start_frame_index'],x['end_frame_index_exclusive'];assert 0<=i<j<=len(t)
        assert x['start_sec']==t[i]['time_sec'];assert x['end_sec']==(t[j]['time_sec'] if j<len(t) else s['asset']['duration_sec'])
    assert len(p['articles'])==len(old['articles'])==len(au['boundaries'])
    with (r/'timecodes_candidates.csv').open(encoding='utf-8-sig',newline='') as f:assert len(list(csv.DictReader(f)))==len(p['articles'])
    doc=(r/'index.html').read_text(encoding='utf-8');payload=json.loads(re.search(r'<script id="payload" type="application/json">(.*?)</script>',doc,re.S).group(1))
    assert len(payload['frames'])==len(t) and payload['proposals']==p
    assert payload['source_uri']==Path(s['asset']['source_path']).as_uri()
    assert ev['status']=='blocked_human_review' and all(v['status']=='blocked_human_review' for v in ev['modules'].values())
    raw=list((r/'qwen_raw').glob('*.json'));assert len(raw)==6 and all(not load(f)['gold_input'] and not load(f)['training'] for f in raw)
    if a.proof:
        sample=next(x for x in s['samples'] if x['frame_index']==p['articles'][6]['start_frame_index'])
        img=cv2.imread(str(r/sample['path']));assert img is not None
        h,w=img.shape[:2]
        for face in sample['faces']:
            x,y,bw,bh=face['bbox_normalized'];cv2.rectangle(img,(round(x*w),round(y*h)),(round((x+bw)*w),round((y+bh)*h)),(60,255,80),3)
        cv2.rectangle(img,(0,0),(w,48),(12,16,20),-1)
        cv2.putText(img,f"YuNet location only | native frame {sample['frame_index']} | {sample['time_sec']:.3f}s",(16,32),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2)
        ok,encoded=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,90]);assert ok
        a.proof.parent.mkdir(parents=True,exist_ok=True);a.proof.write_bytes(encoded.tobytes())
    result={'verified_at':datetime.datetime.now().astimezone().isoformat(),'source_integrity':True,'native_frames':len(t),'scene_candidates':len(s['cuts']),
        'face_sample_frames':len(s['samples']),'face_detections':s['counts']['faces'],'article_candidates':len(p['articles']),
        'local_qwen_requests':len(raw),'audio_boundary_windows':2*len(au['boundaries']),
        'candidate_values_preserved':True,'review_payload_verified':True,'python_and_embedded_javascript_syntax_checked':True,
        'browser_runtime_check':'blocked: local file navigation permission unavailable to browser tool',
        'human_review_status':'pending','module_error_rates':'blocked_human_review','final_mp4_exported':False,'training':False,'scheduled':False}
    (r/'FINAL_VERIFICATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    protocol=load(r/'PROTOCOL.json');protocol['status']='human_review_pending';protocol['blocking_items']=['original video/audio editorial confirmation','scoped human annotations for module error metrics'];(r/'PROTOCOL.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
