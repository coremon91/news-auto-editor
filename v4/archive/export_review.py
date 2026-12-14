# -*- coding: utf-8 -*-
"""Source-based boundary diagnostics and human-review-only MP4 exports. No gold is auto-approved."""
import argparse,csv,json,math,os,subprocess,wave
from pathlib import Path
import numpy as np
import av,cv2
from media_stt import RUN,FFMPEG,read,write,event,sha
ARTICLE_TYPES={'news_item','brief','interview','live_report','unknown'}

def diagnostics(asset,words,t,kind):
    crossing=[w for w in words if w['start_sec']+0.02<t<w['end_sec']-0.02]
    nearby=[w for w in words if w['start_sec']<t+2 and w['end_sec']>t-2]
    proposed=t
    if crossing:proposed=(min(w['start_sec'] for w in crossing)-0.04 if kind=='start' else max(w['end_sec'] for w in crossing)+0.04)
    signoff=[]
    if kind=='end':
        for idx,w in enumerate(words):
            label=w['text'].upper().replace(' ','')
            if t-2<=w['start_sec']<=t+2 and ('KBC' in label or '케이비씨' in label):
                tail=[]
                for after in words[idx:idx+12]:
                    if after['start_sec']>w['start_sec']+8:break
                    tail.append(after)
                    if '입니다' in after['text'] or '였습니다' in after['text']:
                        proposed=max(proposed,after['end_sec']+0.04);signoff=tail;break
                if signoff:break
    proposed=max(0,min(asset['duration_sec'],proposed))
    shot=[];last=None;last_t=-999
    with av.open(asset['source_path']) as c:
        c.seek(max(0,int((t+asset['video_origin_sec']-2)*av.time_base)),backward=True,any_frame=False)
        for f in c.decode(video=0):
            ft=float(f.pts*f.time_base)-asset['video_origin_sec']
            if ft<t-1.5:continue
            if ft>t+1.5:break
            if ft-last_t<0.08:continue
            small=cv2.resize(f.to_ndarray(format='gray'),(160,90)).astype(np.float32)/255
            if last is not None:
                score=float(np.mean(np.abs(small-last)))
                shot.append({'time_sec':round(ft,4),'mean_pixel_change':round(score,4)})
            last=small;last_t=ft
    shot=sorted(shot,key=lambda x:x['mean_pixel_change'],reverse=True)[:5]
    wav=RUN/'assets'/asset['asset_id']/'audio_16k.wav'
    with wave.open(str(wav),'rb') as w:
        rate=w.getframerate();start=max(0,t-1.5);w.setpos(min(w.getnframes(),int(start*rate)))
        samples=np.frombuffer(w.readframes(int(3*rate)),dtype=np.int16).astype(np.float32)/32768
    silence=[]
    for i in range(0,max(0,len(samples)-160),160):
        db=20*math.log10(float(np.sqrt(np.mean(samples[i:i+160]**2)))+1e-9)
        if db<-45:silence.append(round(start+i/16000,4))
    nearest_silence=min(silence,key=lambda x:abs(x-t)) if silence else None
    return {'predicted_sec':t,'proposed_word_safe_sec':round(proposed,4),'crossing_words':crossing,
            'nearby_words':nearby,'nearby_reporter_signoff_extension':signoff,'strongest_source_frame_changes':shot,'nearest_low_energy_sec':nearest_silence,
            'human_verified':False,'caveat':'Scene change or silence is not necessarily an article boundary; ASR timing is estimated.'}

def export(vid,method='C'):
    pred=read(RUN/'predictions'/method/f'{vid}.json');asset=read(RUN/'assets'/vid/'asset.json')
    if any(w.get('error')=='not_run' for w in pred.get('warnings',[])):raise RuntimeError('Cannot export an incomplete clip scope; finish this asset/method first')
    assert pred['source_sha256']==asset['source_sha256']==sha(Path(asset['source_path'])),'Source identity changed'
    stt=read(RUN/'assets'/vid/'stt.json');outdir=RUN/'review'/'clips'/vid;outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,s in enumerate(pred['segments']):
        if s['type'] not in ARTICLE_TYPES:continue
        target=outdir/(s['segment_id']+'.mp4');detail=outdir/(s['segment_id']+'.json')
        if detail.exists() and target.exists():
            cached=read(detail)
            if cached['prediction']!=s:raise RuntimeError('Cached review clip differs from current prediction; refuse silent stale reuse or overwrite')
            rows.append(cached);continue
        startdiag=diagnostics(asset,stt['words'],s['article_start_sec'],'start')
        enddiag=diagnostics(asset,stt['words'],s['article_end_sec'],'end')
        # Exports deliberately retain 0.5s context on both sides for a human to hear truncation.
        a=max(0,startdiag['proposed_word_safe_sec']-0.5)
        b=min(asset['duration_sec'],enddiag['proposed_word_safe_sec']+0.5)
        if b<=a:raise RuntimeError('Invalid export interval')
        partial=target.with_suffix('.partial.mp4')
        if partial.exists():partial.unlink() # this run's known incomplete encoder output only
        cmd=[str(FFMPEG),'-hide_banner','-loglevel','error','-nostdin','-n','-threads','4','-ss',f'{a:.6f}',
             '-i',asset['source_path'],'-t',f'{b-a:.6f}','-map','0:v:0','-map','0:a:0',
             '-c:v','libx264','-threads','4','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k',
             '-movflags','+faststart',str(partial)]
        event('export_review_clip',asset_id=vid,segment=s['segment_id'],start=a,end=b)
        subprocess.run(cmd,check=True)
        with av.open(str(partial)) as c:
            actual=c.duration/av.time_base
            assert len(c.streams.video)==1 and len(c.streams.audio)==1
            vf=next(c.decode(video=0));assert vf.width==asset['video_width']
        if abs(actual-(b-a))>0.25:raise RuntimeError('Encoded duration differs >250ms')
        if target.exists():raise RuntimeError('Refuse overwrite of review video')
        partial.rename(target)
        row={'asset_id':vid,'segment_id':s['segment_id'],'title':s['title'],'type':s['type'],
             'prediction':s,'export_start_sec':a,'export_end_sec':b,'encoded_duration_sec':actual,
             'review_only':True,'context_padding_sec':0.5,'video_file':str(target),'start_diagnostics':startdiag,'end_diagnostics':enddiag,
             'ffmpeg_command':cmd,'review_status':'unreviewed'}
        write(detail,row);rows.append(row)
    write(RUN/'review'/f'clips_{method}_{vid}.json',{'asset_id':vid,'method':method,'clips':rows,'review_status':'unreviewed'})
    cp=RUN/'review'/f'timecodes_{method}_{vid}.csv'
    with cp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['asset_id','segment_id','title','type','predicted_start','predicted_end','anchor_end','reporter_start','reporter_end','export_start','export_end','encoded_duration','signoff_detected','review_video','review_status'])
        for r in rows:
            s=r['prediction'];w.writerow([vid,r['segment_id'],r['title'],r['type'],s['article_start_sec'],s['article_end_sec'],s.get('anchor_intro_end_sec'),s.get('reporter_start_sec'),s.get('reporter_end_sec'),r['export_start_sec'],r['export_end_sec'],r['encoded_duration_sec'],bool(r['end_diagnostics'].get('nearby_reporter_signoff_extension')),r['video_file'],'unreviewed'])
    return rows


def page(method='C'):
    bundle=[]
    for vid in ['l8kl_k2YpoY','a3MZn5k1evw','uVU5M3Y6IkY']:
        p=RUN/'review'/f'clips_{method}_{vid}.json'
        if not p.exists():continue
        asset=read(RUN/'assets'/vid/'asset.json');pred=read(RUN/'predictions'/method/f'{vid}.json')
        bundle.append({'asset':asset,'prediction':pred,'clips':read(p)['clips'],'method':method})
    js=json.dumps(bundle,ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e')
    html='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>KBC 방송 AI 기준 실험 검수</title>
<style>body{font:16px system-ui;margin:28px;background:#10151d;color:#e5e9f1}button,input,textarea,select{font:inherit;padding:8px;background:#202a38;color:inherit;border:1px solid #53657e;border-radius:5px}button{cursor:pointer}video{width:min(900px,100%);background:black}section{margin:22px 0;padding:18px;background:#192230;border-radius:10px}a{color:#8fc7ff}pre{white-space:pre-wrap;word-break:break-word}textarea{width:96%;height:300px}small{color:#a8b5c8}.warn{color:#ffcc87}label{display:block;margin:10px 0}</style>
<h1>KBC 방송 AI: 사람 검수</h1><p class="warn">예측이며 확정 정답이 아닙니다. 기사 누락·중복·화면/음성 절단을 원본에서 확인하세요. 검수용 MP4에는 양쪽 0.5초 문맥이 포함됩니다.</p>
<select id="asset"></select><main id="view"></main>
<script>const data=BUNDLE;const pick=document.querySelector('#asset');data.forEach((d,i)=>{const o=document.createElement('option');o.value=i;o.textContent=d.asset.broadcast_date+' ('+d.asset.split+')';pick.append(o)});
function show(){const d=data[+pick.value],view=document.querySelector('#view');const previousVideo=view.querySelector('video');if(previousVideo){previousVideo.pause();previousVideo.removeAttribute('src');previousVideo.load();}view.replaceChildren();if(!d)return;
const h=document.createElement('h2');h.textContent=d.asset.asset_id;view.append(h);
const v=document.createElement('video');v.controls=true;v.preload='metadata';v.src='../../../../'+d.asset.asset_id+'.webm';view.append(v);
const warning=document.createElement('pre');warning.className='warn';warning.textContent='병합/구간 경고 ('+d.method+'): '+JSON.stringify(d.prediction.warnings||[],null,2);view.append(warning);
const resolution=document.createElement('textarea');resolution.style.height='70px';resolution.placeholder='경고가 있으면 어떻게 확인/수정했는지 적으세요.';view.append(resolution);
const notes=document.createElement('p');notes.textContent='원본 영상. 아래 시작/종료 버튼은 예측 전후 3초를 보여줍니다. 단어 시간은 추정치입니다.';view.append(notes);
for(const r of d.clips){const s=document.createElement('section'),title=document.createElement('h3');title.textContent=r.title;s.append(title);const line=document.createElement('p');line.textContent='예측 '+r.prediction.article_start_sec+' ~ '+r.prediction.article_end_sec+'초 / 검수 영상 '+r.export_start_sec.toFixed(3)+' ~ '+r.export_end_sec.toFixed(3)+'초 / '+r.type;s.append(line);
for(const [label,t]of [['시작 확인',r.prediction.article_start_sec],['종료 확인',r.prediction.article_end_sec]]){const b=document.createElement('button');b.textContent=label;b.onclick=()=>{v.currentTime=Math.max(0,t-3);v.play();v.scrollIntoView({block:'center'})};s.append(b)}
const a=document.createElement('a');a.href='clips/'+d.asset.asset_id+'/'+r.segment_id+'.mp4';a.textContent=' 검수용 MP4 열기';a.target='_blank';s.append(a);
const warn=document.createElement('p');warn.className='warn';warn.textContent='단어 중간 경계 경고: 시작 '+r.start_diagnostics.crossing_words.length+'건, 종료 '+r.end_diagnostics.crossing_words.length+'건';s.append(warn);view.append(s)}
const instruction=document.createElement('p');instruction.textContent='아래 JSON에서 틀린 시간·제목을 수정하고, 빠진 기사는 직접 추가하며, 잘못 나눈 기사는 병합하세요. 초안은 자동 저장되지 않으므로 방송을 바꾸기 전에 수정 내용을 별도로 복사해 두세요. 전환을 확인할 수 없으면 null로 유지하세요. 이 화면의 AI 초안을 단순 승인하는 것은 독립 평가가 아닙니다.';view.append(instruction);
const editor=document.createElement('textarea');editor.value=JSON.stringify(d.prediction.segments.map(s=>({...s,review_status:'unreviewed'})),null,2);view.append(editor);
const reviewer=document.createElement('input');reviewer.placeholder='검수자 이름';view.append(reviewer);
const label=document.createElement('label'),checkbox=document.createElement('input');checkbox.type='checkbox';label.append(checkbox,document.createTextNode('원본 영상과 음성을 직접 확인했고 누락 기사도 확인했습니다.'));view.append(label);
const save=document.createElement('button');save.textContent='검수한 정답 JSON 내려받기';save.onclick=()=>{if(!checkbox.checked||!reviewer.value.trim()){alert('직접 검수 확인과 검수자 이름이 필요합니다.');return;}if((d.prediction.warnings||[]).length&&resolution.value.trim().length<5){alert('기사 병합/구간 경고를 확인하고 해결 내용을 적어 주세요.');return;}let seg;try{seg=JSON.parse(editor.value);if(!Array.isArray(seg))throw Error();for(const s of seg){if(!(Number.isFinite(s.article_start_sec)&&Number.isFinite(s.article_end_sec)&&s.article_start_sec>=0&&s.article_end_sec>s.article_start_sec&&s.article_end_sec<=d.asset.duration_sec))throw Error('시간 범위 오류');if(s.type==='unknown')throw Error('unknown 유형을 검수해 분류하세요');for(const k of ['anchor_intro_end_sec','reporter_start_sec','reporter_end_sec']){if(s[k]!=null&&(!Number.isFinite(s[k])||s[k]<s.article_start_sec||s[k]>s.article_end_sec))throw Error('전환 시간 범위 오류');}s.review_status='reviewed';}for(let i=1;i<seg.length;i++){if(seg[i].article_start_sec<seg[i-1].article_end_sec)throw Error('기사 겹침 또는 순서 오류를 해결하세요');}}catch(e){alert('JSON 또는 시간 범위를 확인하세요. '+e);return;}
const o={schema_version:'kbc.gold/1',asset_id:d.asset.asset_id,duration_sec:d.asset.duration_sec,source_sha256:d.asset.source_sha256,review_status:'reviewed',reviewer:reviewer.value.trim(),reviewed_at:new Date().toISOString(),review_sources:[{source_video:d.asset.source_path,source_audio:'assets/'+d.asset.asset_id+'/audio_16k.wav'}],segments:seg,warning_resolution_notes:resolution.value.trim(),source_prediction_method:d.method,notes:'Human-reviewed from model-seeded draft; confirmation-bias risk must be reported.'};
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,2)],{type:'application/json'}));a.download='gold_'+d.asset.asset_id+'.json';a.click();};view.append(save);
const how=document.createElement('p');how.textContent='다운로드한 gold_영상ID.json을 이 review 폴더에 넣은 뒤 평가 도구를 실행하세요. 검수 완료 전에는 정확도 점수가 생성되지 않습니다.';view.append(how);
}pick.onchange=show;if(data.length)show();</script></html>'''.replace('BUNDLE',js)
    p=RUN/'review'/('index.html' if method=='C' else f'index_{method}.html');p.parent.mkdir(exist_ok=True,parents=True);p.write_text(html,encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--asset',default='all');ap.add_argument('--method',default='C');a=ap.parse_args()
    for vid in ['l8kl_k2YpoY','a3MZn5k1evw','uVU5M3Y6IkY']:
        if a.asset in ('all',vid):export(vid,a.method)
    page(a.method)
