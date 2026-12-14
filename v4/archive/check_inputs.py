"""Read-only manifest and optional Qwen processor check; never loads model weights."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent;RUN=ROOT/'runs'/'baseline_20261103'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def check(asset,encode=False):
    d=read(RUN/'inputs'/f'{asset}.json');assert d['contains_gold'] is False
    for c in d['clips']:
        assert c['frames'] and 0<c['duration_sec']<=120
        assert all(0<=s['start_sec']<=s['end_sec']<=c['duration_sec']+0.001 for s in c['stt_segments'])
        assert all(0<=s['relative_start_sec']<=s['relative_end_sec']<=c['duration_sec']+0.001 for s in c['stt_words'])
        assert all(c['original_start_sec']<=f['time_sec']<c['original_end_sec'] and Path(f['path']).exists() for f in c['frames'])
    result={'asset_id':asset,'clips':len(d['clips']),'bounded_stt_times':True,'frame_files_exist':True,'gold_input':False}
    if encode:
        import infer_qwen as q
        from transformers import AutoProcessor
        proc=AutoProcessor.from_pretrained(str(q.MODEL),local_files_only=True);rows=[]
        for method in ['A','B','C']:
            enc,sha=q.encode(proc,d['clips'][0],method)
            row={'method':method,'shapes':{k:list(v.shape) for k,v in enc.items()},'prompt_sha256':sha}
            if 'video_grid_thw' in enc:row['video_grid_thw']=enc['video_grid_thw'].tolist()
            rows.append(row)
        result['first_clip_encodings']=rows
        tail=[]
        for method in ['A','C']:
            enc,sha=q.encode(proc,d['clips'][-1],method)
            tail.append({'method':method,'clip_id':d['clips'][-1]['clip_id'],'source_frame_count':len(d['clips'][-1]['frames']),
                         'input_tokens':int(enc['input_ids'].shape[1]),'video_grid_thw':enc['video_grid_thw'].tolist()})
        result['last_clip_padding_checks']=tail
    (RUN/f'input_check_{asset}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2));return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--asset',default='all');ap.add_argument('--encode',action='store_true');a=ap.parse_args()
    for asset in ['l8kl_k2YpoY','a3MZn5k1evw','uVU5M3Y6IkY']:
        if a.asset in ('all',asset):check(asset,a.encode)
