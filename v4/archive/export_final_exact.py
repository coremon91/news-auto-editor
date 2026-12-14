"""Export requested article boundaries without review padding or heuristic adjustments."""
import argparse,csv,datetime,html,json,math,re,subprocess
from pathlib import Path
from urllib.parse import quote
import av,cv2,numpy as np
from media_stt import RUN,FFMPEG,read,write,sha
TYPES={'news_item','brief','interview','live_report','unknown'}
def gray(frame):return cv2.resize(frame.to_ndarray(format='gray'),(320,180)).astype(np.float32)
def source_boundary(asset,t,first):
    chosen=None
    with av.open(asset['source_path']) as c:
        c.seek(max(0,int((t+asset['video_origin_sec']-2)*av.time_base)),backward=True,any_frame=False)
        for f in c.decode(video=0):
            ft=float(f.pts*f.time_base)-asset['video_origin_sec']
            if first:
                if ft>=t-1e-6:return ft,gray(f)
            else:
                if ft>=t-1e-6:break
                chosen=(ft,gray(f))
    if chosen is None:raise RuntimeError('Source boundary frame unavailable')
    return chosen

def verify(file,asset,start,end):
    first=last=None;n=0
    with av.open(str(file)) as c:
        duration=c.duration/av.time_base
        if len(c.streams.video)!=1 or len(c.streams.audio)!=1:raise RuntimeError('Missing video/audio stream')
        codec=c.streams.video[0].codec_context.name
        for frame in c.decode(video=0):
            if (frame.width,frame.height)!=(asset['video_width'],asset['video_height']):raise RuntimeError('Dimensions changed')
            image=gray(frame)
            if first is None:first=image
            last=image;n+=1
    with av.open(str(file)) as c:
        af=next(c.decode(audio=0));audio_ok=af.samples>0
    if not n or not audio_ok or abs(duration-(end-start))>0.1:raise RuntimeError('Duration or decode check failed')
    a,ref_first=source_boundary(asset,start,True);b,ref_last=source_boundary(asset,end,False)
    psnr=lambda x,y:round(10*math.log10(255**2/(float(np.mean((x-y)**2))+1e-9)),3)
    p1,p2=psnr(first,ref_first),psnr(last,ref_last)
    exact_last_psnr=p2;matched_last=b
    # Encoder time-base rounding can omit the final partially covered frame.
    # Permit only its immediate predecessor, never an arbitrary scene/window.
    if p2<35:
        prev_t,prev_ref=source_boundary(asset,b,False);prev_psnr=psnr(last,prev_ref)
        if prev_psnr>p2:matched_last=prev_t;p2=prev_psnr
    frame_sec=1/asset['video_fps'];coverage_delta=matched_last+frame_sec-end
    if not (0<=a-start<=frame_sec+0.002) or abs(coverage_delta)>frame_sec+0.002:raise RuntimeError('Boundary exceeds one-frame quantization allowance')
    if min(p1,p2)<24:raise RuntimeError(f'Boundary image mismatch: {p1}, {p2}')
    return {'decoded_all_video_frames':True,'video_frames':n,'audio_decode_ok':audio_ok,'video_codec':codec,
        'width':asset['video_width'],'height':asset['video_height'],'encoded_duration_sec':duration,
        'duration_error_sec':round(duration-(end-start),6),'first_expected_source_frame_sec':a,
        'last_expected_source_frame_sec':b,'last_compared_source_frame_sec':matched_last,
        'last_frame_quantization_shift_sec':round(matched_last-b,6),'last_frame_coverage_delta_sec':round(coverage_delta,6),
        'exact_last_reference_psnr_db':exact_last_psnr,'first_frame_psnr_db':p1,'last_frame_psnr_db':p2}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('request',type=Path);ap.add_argument('--resume',type=Path);args=ap.parse_args();req=read(args.request)
    vid=req['asset_id'];assert vid=='l8kl_k2YpoY','This export is scoped to October 28 only'
    asset=read(RUN/'assets'/vid/'asset.json');assert req['source_sha256']==asset['source_sha256']==sha(Path(asset['source_path']))
    segments=[s for s in req['segments'] if s['type'] in TYPES]
    last=0
    for s in segments:
        a,b=s['article_start_sec'],s['article_end_sec']
        assert isinstance(a,(int,float)) and isinstance(b,(int,float)) and math.isfinite(a) and math.isfinite(b)
        assert 0<=a<b<=asset['duration_sec'] and a>=last
        last=b
    root=RUN/'review'/'final_20261028';out=root;version=1
    if args.resume:
        out=args.resume.resolve();assert out.parent==root.parent.resolve() and out.name.startswith(root.name)
    else:
        while out.exists():version+=1;out=root.with_name(root.name+f'_v{version}')
        out.mkdir(parents=True);(out/'request.json').write_bytes(args.request.read_bytes())
    manifest={'asset_id':vid,'broadcast_date':'2026-10-28','created_at':datetime.datetime.now().astimezone().isoformat(),
        'source_path':asset['source_path'],'source_sha256':asset['source_sha256'],'request_sha256':sha(args.request),
        'export_code_sha256':sha(Path(__file__)),'source_selection':req['selection_source'],
        'context_padding_sec':0,'word_safe_adjustment':False,'signoff_adjustment':False,
        'policy':'Requested boundaries unchanged. Video is frame-quantized; encoded container duration may include sub-frame/audio codec padding.',
        'status':'exporting','clips':[]}
    if args.resume:
        manifest=read(out/'manifest.json')
        assert manifest['request_sha256']==sha(args.request) and manifest['source_sha256']==asset['source_sha256']
        assert manifest['context_padding_sec']==0 and not manifest['word_safe_adjustment'] and not manifest['signoff_adjustment']
        manifest['resumed_export_code_sha256']=sha(Path(__file__))
    write(out/'manifest.json',manifest)
    for number,s in enumerate(segments,1):
        a,b=s['article_start_sec'],s['article_end_sec']
        title=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',s['title']).strip(' .')[:85]
        filename=f'{number:02d}_{title}.mp4';target=out/filename;partial=target.with_suffix('.partial.mp4')
        completed=[r for r in manifest['clips'] if r['number']==number]
        if completed:
            r=completed[0]
            assert r['export_start_sec']==a and r['export_end_sec']==b and r['filename']==filename and sha(target)==r['file_sha256']
            print(json.dumps({'stage':'verified_existing','number':number}),flush=True);continue
        if target.exists():raise RuntimeError('Refuse overwrite of unrecorded completed output')
        if partial.exists():partial.unlink()
        cmd=[str(FFMPEG),'-hide_banner','-loglevel','error','-nostdin','-n','-threads','4','-ss',f'{a:.6f}',
            '-i',asset['source_path'],'-t',f'{b-a:.6f}','-map','0:v:0','-map','0:a:0',
            '-c:v','libx264','-threads','4','-preset','fast','-crf','18','-pix_fmt','yuv420p','-fps_mode','vfr',
            '-c:a','aac','-b:a','192k','-movflags','+faststart',str(partial)]
        print(json.dumps({'stage':'export_exact','number':number,'total':len(segments),'start':a,'end':b,'file':str(target)},ensure_ascii=False),flush=True)
        subprocess.run(cmd,check=True)
        verification=verify(partial,asset,a,b);partial.rename(target)
        row={'number':number,'segment_id':s.get('segment_id'),'title':s['title'],'type':s['type'],
            'requested_start_sec':a,'requested_end_sec':b,'export_start_sec':a,'export_end_sec':b,
            'requested_duration_sec':round(b-a,6),'filename':filename,'file':str(target),'file_sha256':sha(target),
            'verification':verification,'ffmpeg_command':cmd}
        manifest['clips'].append(row);write(out/'manifest.json',manifest)
        print(json.dumps({'stage':'verified','number':number,**verification},ensure_ascii=False),flush=True)
    with (out/'timecodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['number','title','type','source_start_sec','source_end_sec','requested_duration_sec','encoded_duration_sec','filename'])
        for r in manifest['clips']:
            title=r['title'];title=("'"+title) if title.lstrip().startswith(('=','+','-','@')) else title
            w.writerow([r['number'],title,r['type'],r['export_start_sec'],r['export_end_sec'],r['requested_duration_sec'],r['verification']['encoded_duration_sec'],r['filename']])
    cards=[]
    for r in manifest['clips']:
        href=quote(r['filename']);cards.append(f'<article><h2>{r["number"]:02d}. {html.escape(r["title"])}</h2><p>원본 {r["export_start_sec"]:.3f} ~ {r["export_end_sec"]:.3f}초 · 추가 여백 0초</p><video controls preload="metadata" src="{href}"></video><p><a href="{href}" download>MP4 내려받기</a></p></article>')
    doc='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>10월 28일 기사별 완성본</title><style>body{font:16px system-ui;background:#111923;color:#e9eef5;max-width:1080px;margin:30px auto;padding:0 20px}article{background:#1c2939;padding:22px;border-radius:12px;margin:22px 0}video{width:min(900px,100%);display:block}a{color:#9bd1ff}h2{font-size:20px}p{color:#bdcbda}</style><h1>10월 28일 기사별 완성본</h1><p>현재 지정 구간 그대로 · 14개 MP4 · 검수용 여유/단어 경계 보정 없음 · 원본 해상도 유지</p><p><a href="timecodes.csv" download>시간표 CSV</a> · <a href="manifest.json">출력·검증 기록</a></p>'''+''.join(cards)+'''<script>document.querySelectorAll('video').forEach(v=>v.addEventListener('play',()=>document.querySelectorAll('video').forEach(other=>{if(other!==v)other.pause()})));</script></html>'''
    (out/'index.html').write_text(doc,encoding='utf-8')
    manifest.update(status='complete',completed_at=datetime.datetime.now().astimezone().isoformat(),article_count=len(segments),
        requested_duration_total_sec=round(sum(r['requested_duration_sec'] for r in manifest['clips']),6),
        max_duration_error_sec=max(abs(r['verification']['duration_error_sec']) for r in manifest['clips']))
    write(out/'manifest.json',manifest);write(RUN/'FINAL_20261028_EXPORT.json',{'output_dir':str(out),'article_count':len(segments),'status':'complete','manifest':str(out/'manifest.json')})
    print(json.dumps({'stage':'complete','output_dir':str(out),'count':len(segments),'max_duration_error_sec':manifest['max_duration_error_sec']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
