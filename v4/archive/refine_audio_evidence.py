"""Source-aligned audio diagnostics; never automatically moves a proposed cut."""
import argparse,bisect,json,math,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);args=ap.parse_args();out=args.run_dir
    load=lambda name:json.loads((out/name).read_text(encoding='utf-8-sig'))
    candidates=load('article_candidates.json');signals=load('signals.json');stt=load('stt_aligned.json');timeline=load('frame_timeline.json')['frames']
    asset=signals['asset'];assert candidates['source_sha256']==asset['source_sha256']==stt['source_sha256']
    assert stt['stt_to_video_offset_sec']==0
    audio=ROOT/'runs'/'baseline_20261103'/'assets'/asset['asset_id']/'audio_16k.wav'
    with wave.open(str(audio),'rb') as wav:
        assert wav.getnchannels()==1 and wav.getsampwidth()==2
        rate=wav.getframerate();x=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float32)/32768
    rows=[]
    for a in candidates['articles']:
        ends={}
        for key,t in [('start',a['start_sec']),('end',a['end_sec'])]:
            lo=max(0,t-5);hi=min(len(x)/rate,t+5);first=int(lo*rate);last=int(hi*rate);hop=round(rate*.01);win=round(rate*.02)
            energy=[]
            for i in range(first,max(first,last-win+1),hop):
                rms=float(np.sqrt(np.mean(x[i:i+win]**2)));energy.append({'time_sec':round(i/rate,4),'rms_dbfs':round(20*math.log10(rms+1e-9),2)})
            words=[w for w in stt['words'] if w['start_sec']<hi and w['end_sec']>lo]
            crossing=[w for w in words if w['start_sec']+.02<t<w['end_sec']-.02]
            lower=[e for e in energy if e['rms_dbfs']<-45]
            nearest=min(lower,key=lambda e:abs(e['time_sec']-t)) if lower else None
            index=a['start_frame_index'] if key=='start' else a['end_frame_index_exclusive']
            frames=timeline[max(0,index-3):min(len(timeline),index+4)]
            ends[key]={'candidate_sec':t,'candidate_frame_index':index,'frame_neighborhood':frames,'source_audio_window_sec':[lo,hi],
                'energy_20ms_window_10ms_step':energy,'nearby_stt_words':words,'estimated_word_crossings':crossing,
                'nearest_below_minus45_dbfs':nearest,'warning':'Audio energy and Whisper word timing are clues, not editorial truth. No boundary was moved.'}
        rows.append({'article_id':a['article_id'],**ends})
    result={'source_sha256':asset['source_sha256'],'audio_file':str(audio),'audio_rate':rate,'time_axis':asset['time_axis'],
        'automatic_adjustment':False,'human_verified':False,'boundaries':rows}
    (out/'audio_evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'articles':len(rows),'audio_boundaries':len(rows)*2,'crossing_boundaries':sum(bool(r[k]['estimated_word_crossings']) for r in rows for k in ('start','end')),'automatic_adjustment':False}))
if __name__=='__main__':main()
