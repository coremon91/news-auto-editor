# -*- coding: utf-8 -*-
"""KBC broadcast asset preparation; immutable source media; no training or scheduler."""
import os
os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES']='GPU-e0265b6c-8b62-413f-f2f3-1768057d4ef7'
import argparse, collections, datetime, hashlib, importlib.metadata, json, math, re, subprocess, sys, time, wave
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent
RUN=ROOT/'runs'/'baseline_20261103'
FFMPEG=Path(r'C:\Users\tech\.aside\runtime\python\venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe')
ASSETS=[('l8kl_k2YpoY','2026-10-28','dev'),('a3MZn5k1evw','2026-10-27','dev'),('uVU5M3Y6IkY','2026-10-26','eval')]
DLL_HANDLES=[]

def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def event(stage,**kw):
    row={'at':now(),'stage':stage,**kw};print(json.dumps(row,ensure_ascii=False),flush=True)
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'media_events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    write(RUN/'media_status.json',row)
def dlls():
    dirs=[Path(r'C:\Users\tech\.aside\runtime\python\venv\Lib\site-packages\torch\lib'),ROOT/'cuda-libs']
    for d in dirs:
        if d.exists():
            DLL_HANDLES.append(os.add_dll_directory(str(d)))
            os.environ['PATH']=str(d)+os.pathsep+os.environ['PATH']

def inspect_asset(vid,day,split):
    import av
    p=SOURCE/f'{vid}.webm';out=RUN/'assets'/vid;out.mkdir(parents=True,exist_ok=True)
    if (out/'asset.json').exists():return read(out/'asset.json')
    with av.open(str(p)) as c:
        vs=c.streams.video[0];a=c.streams.audio[0]
        info={'schema_version':'kbc.asset/1','asset_id':vid,'broadcast_date':day,'split':split,
              'source_path':str(p),'source_sha256':sha(p),'source_bytes':p.stat().st_size,
              'container_duration_sec':c.duration/av.time_base,'video_codec':vs.codec_context.name,
              'video_width':vs.width,'video_height':vs.height,'video_fps':float(vs.average_rate),
              'audio_codec':a.codec_context.name,'audio_rate':a.rate,'audio_channels':a.codec_context.channels,
              'source_url':f'https://www.youtube.com/watch?v={vid}','inspected_at':now()}
        first=next(c.decode(video=0));info['video_origin_sec']=float(first.pts*first.time_base)
    with av.open(str(p)) as c:
        af=next(c.decode(audio=0));info['original_audio_first_sample_sec']=float(af.pts*af.time_base)
    info['duration_sec']=info['container_duration_sec']-info['video_origin_sec']
    info['time_axis']='seconds from first decoded source video frame, retained throughout all derived assets'
    write(out/'asset.json',info);return info

def prepare(vid,day,split):
    import av,cv2
    info=inspect_asset(vid,day,split);out=RUN/'assets'/vid
    wav=out/'audio_16k.wav'
    if not wav.exists():
        # Retain original PTS; shift to first video frame. Pad/crop initial audio and preserve gaps.
        origin=info['video_origin_sec']
        af=f'asetpts=PTS-({origin})/TB,aresample=16000:async=1:first_pts=0'
        cmd=[str(FFMPEG),'-hide_banner','-loglevel','error','-nostdin','-n','-copyts','-i',info['source_path'],
             '-map','0:a:0','-vn','-af',af,'-ac','1','-ar','16000','-c:a','pcm_s16le',str(wav)]
        event('extract_audio',asset_id=vid)
        subprocess.run(cmd,check=True)
        with wave.open(str(wav),'rb') as w:
            audio_sec=w.getnframes()/w.getframerate()
            assert w.getnchannels()==1 and w.getframerate()==16000
        write(out/'audio_alignment.json',{'method':'source PTS shifted to first video frame; async resampling first_pts=0',
              'video_origin_sec':origin,'original_audio_offset_sec':info['original_audio_first_sample_sec']-origin,
              'stt_to_video_offset_sec':0.0,'wav_samples_duration_sec':audio_sec,
              'source_duration_sec':info['duration_sec'],'duration_delta_sec':audio_sec-info['duration_sec'],
              'ffmpeg_command':cmd,'verified_by':'stream timestamps and duration; human A/V spot-check pending'})
        if abs(audio_sec-info['duration_sec'])>0.25:raise RuntimeError('Audio/video duration discrepancy >250ms')
    fi=out/'frames'/'index.json'
    if not fi.exists():
        (out/'frames').mkdir(exist_ok=True)
        frames=[];target=0.0
        event('extract_rgb_frames',asset_id=vid,fps=0.5)
        with av.open(info['source_path']) as c:
            c.streams.video[0].thread_type='AUTO'
            for idx,frame in enumerate(c.decode(video=0)):
                t=float(frame.pts*frame.time_base)-info['video_origin_sec']
                if t+1e-6<target:continue
                img=frame.to_ndarray(format='rgb24')
                img=cv2.resize(img,(576,320),interpolation=cv2.INTER_AREA)
                fn=f'{len(frames):06d}.jpg';cv2.imwrite(str(out/'frames'/fn),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
                frames.append({'path':str(out/'frames'/fn),'time_sec':round(t,6),'source_frame_index':idx,'nominal_sec':target})
                target+=2.0
        write(fi,{'color':'RGB after PIL load','width':576,'height':320,'sample_interval_sec':2,'frames':frames})
    event('asset_prepared',asset_id=vid,frames=len(read(fi)['frames']))

def transcribe(vid):
    dlls()
    from faster_whisper import WhisperModel
    import ctranslate2
    out=RUN/'assets'/vid
    if (out/'stt.json').exists():
        event('stt_exists_skip',asset_id=vid);return
    modelpath=ROOT/'models'/'faster-whisper-large-v3'
    if not (modelpath/'model.bin').exists():raise FileNotFoundError('Verified local Whisper model missing')
    event('stt_load',asset_id=vid,compute_types=list(ctranslate2.get_supported_compute_types('cuda',0)))
    model=WhisperModel(str(modelpath),device='cuda',device_index=0,compute_type='float16',local_files_only=True)
    started=time.monotonic()
    # Supply normalized PCM directly: faster-whisper 1.2.1's file decoder uses a removed PyAV keyword.
    import numpy as np
    with wave.open(str(out/'audio_16k.wav'),'rb') as w:
        assert w.getframerate()==16000 and w.getnchannels()==1 and w.getsampwidth()==2
        pcm=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(np.float32)/32768.0
    segments,info=model.transcribe(pcm,language='ko',task='transcribe',beam_size=5,
                word_timestamps=True,vad_filter=True,vad_parameters={'min_silence_duration_ms':500},
                condition_on_previous_text=False,temperature=(0.0,0.2,0.4,0.6))
    result=[];words=[]
    # Segments are a lazy generator: explicitly iterate until the full video is transcribed.
    for s in segments:
        ww=[{'start_sec':w.start,'end_sec':w.end,'text':w.word,'probability':w.probability} for w in (s.words or [])]
        row={'id':s.id,'start_sec':s.start,'end_sec':s.end,'text':s.text,'words':ww,
             'avg_logprob':s.avg_logprob,'no_speech_prob':s.no_speech_prob,'compression_ratio':s.compression_ratio}
        result.append(row);words.extend(ww)
        if len(result)%20==0:event('stt_progress',asset_id=vid,segments=len(result),through_sec=s.end)
    # Keep raw ASR segments; sentence grouping is a separate derived view, not exact linguistic truth.
    sentences=[];buf=[]
    for w in words:
        if buf and w['start_sec']-buf[-1]['end_sec']>0.8:
            sentences.append({'start_sec':buf[0]['start_sec'],'end_sec':buf[-1]['end_sec'],'text':''.join(x['text'] for x in buf).strip()});buf=[]
        buf.append(w)
        if w['text'].strip().endswith(('.', '?', '!')):
            sentences.append({'start_sec':buf[0]['start_sec'],'end_sec':buf[-1]['end_sec'],'text':''.join(x['text'] for x in buf).strip()});buf=[]
    if buf:sentences.append({'start_sec':buf[0]['start_sec'],'end_sec':buf[-1]['end_sec'],'text':''.join(x['text'] for x in buf).strip()})
    asset=read(out/'asset.json')
    for w in words:
        if not(0<=w['start_sec']<=w['end_sec']<=asset['duration_sec']+0.25):raise RuntimeError('STT timestamp outside source')
    counts=collections.Counter(re.sub(r'\s+','',s['text']).strip() for s in result)
    most_text,most_count=counts.most_common(1)[0] if counts else ('',0)
    severe_repeat=most_count>=10 and most_count/max(1,len(result))>0.15
    quality={'status':'blocked_repetitive_asr' if severe_repeat else 'unreviewed',
        'most_repeated_text':most_text,'most_repeated_count':most_count,'segment_count':len(result),
        'high_compression_segments':sum(s['compression_ratio']>2.4 for s in result)}
    write(out/'stt.json',{'schema_version':'kbc.stt/1','asset_id':vid,'source_sha256':asset['source_sha256'],
        'engine':'faster-whisper','engine_version':importlib.metadata.version('faster-whisper'),
        'model':'Systran/faster-whisper-large-v3','model_revision':read(modelpath/'source.json')['revision'],
        'language':'ko','compute_type':'float16','time_axis':asset['time_axis'],'stt_to_video_offset_sec':0.0,
        'settings':{'beam_size':5,'vad_filter':True,'vad_min_silence_ms':500,'word_timestamps':True,'temperature':[0,0.2,0.4,0.6],'condition_on_previous_text':False},
        'quality':quality,'vad_timing':'faster-whisper restores original WAV timeline; no external concatenation',
        'raw_segments':result,'words':words,'sentences':sentences,'elapsed_seconds':time.monotonic()-started,
        'review_status':'unreviewed','timing_precision':'ASR estimates, not human-confirmed cut boundaries'})
    event('stt_complete',asset_id=vid,segments=len(result),words=len(words),elapsed_seconds=round(time.monotonic()-started))

def compare(vid):
    import difflib,re
    out=RUN/'assets'/vid;stt=read(out/'stt.json');yp=out/'youtube_transcript.json'
    if not yp.exists():yp=SOURCE/f'transcript_{vid}.json'
    if not yp.exists():
        write(out/'youtube_comparison.json',{'status':'source_transcript_not_present','asset_id':vid,'expected_path':str(yp)});return
    yt=read(yp);matches=[]
    norm=lambda t:re.sub(r'\s+|[^가-힣A-Za-z0-9]','',t)
    for s in stt['raw_segments']:
        candidates=[(i,y) for i,y in enumerate(yt) if y['start']<s['end_sec']+3 and y['start']+y['dur']>s['start_sec']-3]
        joint=' '.join(y['text'] for i,y in candidates)
        sim=difflib.SequenceMatcher(None,norm(s['text']),norm(joint)).ratio()
        matches.append({'stt_start':s['start_sec'],'stt_end':s['end_sec'],'stt_text':s['text'],
          'youtube_line_ids':[i for i,y in candidates],'youtube_text':joint,'text_similarity':sim})
    write(out/'youtube_comparison.json',{'status':'compared_not_accuracy','asset_id':vid,
          'caveat':'Both transcripts are unreviewed; temporal overlap candidates and text similarity are not WER against ground truth. Recovered 10-28 YouTube times are rounded to whole seconds.',
          'segments':matches})

def make_inputs(vid):
    out=RUN/'assets'/vid;a=read(out/'asset.json');stt=read(out/'stt.json');frames=read(out/'frames'/'index.json')['frames']
    if stt.get('quality',{}).get('status')=='blocked_repetitive_asr':raise RuntimeError('Repetitive ASR blocked from model input')
    clips=[]
    for start in range(0,math.ceil(a['duration_sec']),120):
        end=min(start+120,a['duration_sec'])
        selected=[f for f in frames if start<=f['time_sec']<end]
        ww=[dict(w,relative_start_sec=round(max(w['start_sec'],start)-start,3),relative_end_sec=round(min(w['end_sec'],end)-start,3),
                 truncated_left=w['start_sec']<start,truncated_right=w['end_sec']>end)
            for w in stt['words'] if w['start_sec']<end and w['end_sec']>start]
        texts=[]
        for s in stt['raw_segments']:
            if s['start_sec']<end and s['end_sec']>start:
                local_words=[w for w in s.get('words',[]) if w['start_sec']<end and w['end_sec']>start]
                local_text=''.join(w['text'] for w in local_words).strip()
                if local_text:
                    texts.append({'start_sec':round(max(s['start_sec'],start)-start,3),'end_sec':round(min(s['end_sec'],end)-start,3),
                        'text':local_text,'truncated_left':s['start_sec']<start,'truncated_right':s['end_sec']>end})
        clips.append({'clip_id':f'{vid}_{start:04d}','asset_id':vid,'original_start_sec':start,'original_end_sec':end,
              'duration_sec':end-start,'frames':selected,'stt_segments':texts,'stt_words':ww})
    write(RUN/'inputs'/f'{vid}.json',{'asset_id':vid,'split':a['split'],'source_sha256':a['source_sha256'],
          'duration_sec':a['duration_sec'],'clips':clips,'contains_gold':False})
    event('inputs_ready',asset_id=vid,clips=len(clips))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','stt','compare','inputs','preflight']);ap.add_argument('--asset',default='all');args=ap.parse_args()
    if args.mode=='preflight':
        dlls();import ctranslate2,av,cv2
        event('preflight',python=sys.version,ctranslate2=ctranslate2.__version__,av=av.__version__,opencv=cv2.__version__,
              gpu_count=ctranslate2.get_cuda_device_count(),compute_types=list(ctranslate2.get_supported_compute_types('cuda',0)))
        return
    for vid,day,split in ASSETS:
        if args.asset not in ('all',vid):continue
        if args.mode=='prepare':prepare(vid,day,split)
        elif args.mode=='stt':transcribe(vid)
        elif args.mode=='compare':compare(vid)
        else:make_inputs(vid)
if __name__=='__main__':main()
