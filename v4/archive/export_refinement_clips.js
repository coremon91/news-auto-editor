'use strict';
// UNREVIEWED technical previews only. No AI/editorial review, padding, training, or source mutation.
const fs=require('node:fs'), path=require('node:path'), cp=require('node:child_process'), crypto=require('node:crypto');
const ROOT=__dirname, RUN=path.join(ROOT,'runs','refinement_20261103_1028');
const REQUEST=path.join(RUN,'article_candidates.json'), TIMELINE=path.join(RUN,'frame_timeline.json');
const OUT=path.join(RUN,'review_clips'), MANIFEST=path.join(RUN,'review_media_manifest.json');
const read=p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,''));
const req=read(REQUEST), tl=read(TIMELINE), asset=req.asset;
const mediaCode=fs.readFileSync(path.join(ROOT,'media_stt.py'),'utf8');
const match=mediaCode.match(/FFMPEG=Path\(r'([^']+)'\)/);
if(!match)throw Error('Cannot discover ffmpeg from existing media_stt.py');
const FFMPEG=match[1];
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const probeCandidates=[process.env.KBC_FFPROBE,'C:\\Users\\tech\\Desktop\\SW\\.deps\\ffmpeg\\bin\\ffprobe.exe',path.join(path.dirname(FFMPEG),'ffprobe.exe'),path.join(ROOT,'dependencies','ffprobe.exe')].filter(Boolean);
let FFPROBE=probeCandidates.find(p=>fs.existsSync(p))||null;
const source=asset.source_path;
if(req.articles.length!==15||tl.source_sha256!==req.source_sha256||sha(source)!==req.source_sha256)throw Error('Source identity or count mismatch');
if(fs.existsSync(MANIFEST)||fs.existsSync(OUT))throw Error('Refusing to overwrite existing preview outputs');
fs.mkdirSync(OUT);
const manifest={schema_version:'kbc.review-media/1',status:'exporting',review_status:'unreviewed',human_verified:false,final:false,editorial_correctness_verified:false,context_padding_sec:0,source_path:source,source_sha256:req.source_sha256,request_path:REQUEST,request_sha256:sha(REQUEST),source_video_origin_sec:asset.video_origin_sec,source_audio_first_sample_sec:asset.original_audio_first_sample_sec,source_video_time_base:'1/1000',source_nominal_fps:'30000/1001',source_width:1280,source_height:720,source_audio_rate:48000,ffmpeg:FFMPEG,ffprobe:FFPROBE,created_at:new Date().toISOString(),concurrency:2,clips:[],limitations:['UNREVIEWED PREVIEWS, not final clips. Technical decoding/count checks do not establish editorial correctness.','Video native millisecond PTS are preserved relative to requested native start; no padding, concatenation, speed changes, FPS conversion, duplicate/drop filters, or audio sync correction.','Native video PTS are retained on a 1/30000 output timebase; each H.264 packet duration is explicitly 1001/30000 seconds so the final frame is not hidden by a zero-duration MP4 edit. Source millisecond PTS quantization yields sub-millisecond duration differences.','AAC encoding may add codec priming/end padding. MP4 duration and decoded audio samples can differ slightly from requested interval; per-clip measurements are reported.','Original source audio timestamps are trimmed and rebased by the same absolute video start, not independently reset with STARTPTS.']};
function save(){fs.writeFileSync(MANIFEST,JSON.stringify(manifest,null,2));}
function exec(exe,args,log){return new Promise((resolve,reject)=>{const p=cp.spawn(exe,args,{windowsHide:true});let stdout='',stderr='';p.stdout.on('data',b=>stdout+=b);p.stderr.on('data',b=>stderr+=b);p.on('error',reject);p.on('close',code=>{if(log)fs.writeFileSync(log,stderr);if(code!==0&&!(args.length===4&&args[2]==='-i'&&stderr.includes('At least one output file must be specified')))reject(Error(`${path.basename(exe)} exit ${code}: ${stderr.slice(-3000)}`));else resolve({stdout,stderr});});});}
async function clip(article){
 const id=article.article_id, start=article.start_frame_index, end=article.end_frame_index_exclusive;
 const first=tl.frames[start], exclusive=tl.frames[end], last=tl.frames[end-1];
 if(first.time_sec!==article.start_sec||exclusive.time_sec!==article.end_sec||!(end>start))throw Error(`${id}: frame/clock inconsistency`);
 const a=first.source_pts_sec,b=exclusive.source_pts_sec,seek=Math.max(0,a-2), duration=b-a;
 const video=path.join(OUT,id+'.mp4'),poster=path.join(OUT,id+'.jpg');
 const filter=`[0:v:0]trim=start_pts=${first.pts}:end_pts=${exclusive.pts},setpts=PTS-${first.pts}[v];[0:a:0]atrim=start=${a.toFixed(6)}:end=${b.toFixed(6)},asetpts=PTS-${a.toFixed(6)}/TB[a]`;
 const args=['-hide_banner','-v','error','-nostdin','-n','-copyts','-seek_timestamp','1','-ss',seek.toFixed(6),'-t',(b-seek+1).toFixed(6),'-threads','2','-i',source,'-filter_complex_threads','1','-filter_complex',filter,'-map','[v]','-map','[a]','-c:v','libx264','-threads:v','2','-preset','veryfast','-bf','0','-crf','20','-pix_fmt','yuv420p','-enc_time_base:v','1:30000','-fps_mode:v','passthrough','-video_track_timescale','30000','-bsf:v','setts=pts=PTS:dts=DTS:duration=1001','-c:a','aac','-b:a','192k','-ar','48000','-movflags','+faststart',video];
 console.log(JSON.stringify({stage:'encoding',id,start,end,requested_frames:end-start}));
 await exec(FFMPEG,args,path.join(OUT,id+'.encode.log'));
 const decoded=await exec(FFMPEG,['-hide_banner','-v','error','-nostdin','-threads','2','-i',video,'-map','0:v:0','-map','0:a:0','-progress','pipe:1','-nostats','-f','null','NUL'],path.join(OUT,id+'.decode.log'));
 const frames=[...decoded.stdout.matchAll(/^frame=(\d+)\s*$/gm)].map(m=>Number(m[1])).pop();
 if(decoded.stderr.trim())throw Error(`${id}: decoder reported errors: ${decoded.stderr}`);
 await exec(FFMPEG,['-hide_banner','-v','error','-nostdin','-n','-threads','2','-i',video,'-map','0:v:0','-frames:v','1','-q:v','2',poster],path.join(OUT,id+'.poster.log'));
 let probe=null;
 // A local probe can be provided after discovery while encoding is running.
 if(!FFPROBE&&fs.existsSync(path.join(OUT,'ffprobe_path.txt')))FFPROBE=fs.readFileSync(path.join(OUT,'ffprobe_path.txt'),'utf8').trim();
 if(FFPROBE){probe=JSON.parse((await exec(FFPROBE,['-v','error','-count_frames','-show_streams','-show_format','-of','json',video])).stdout);fs.writeFileSync(path.join(OUT,id+'.ffprobe.json'),JSON.stringify(probe,null,2));}
 const meta=await exec(FFMPEG,['-hide_banner','-nostdin','-i',video]);
 const dur=meta.stderr.match(/Duration: (\d+):(\d+):(\d+\.\d+)/);
 const measured=probe?Number(probe.format.duration):(dur?Number(dur[1])*3600+Number(dur[2])*60+Number(dur[3]):null);
 const row={article_id:id,title:article.title,review_status:'unreviewed',final:false,video_file:video,poster_file:poster,video_url:'review_clips/'+id+'.mp4',poster_url:'review_clips/'+id+'.jpg',requested_start_sec:article.start_sec,requested_end_sec:article.end_sec,source_native_start_pts:first.pts,source_native_end_pts_exclusive:exclusive.pts,source_first_frame_index:start,source_end_frame_index_exclusive:end,source_last_frame_pts:last.pts,requested_frame_count:end-start,requested_duration_sec:Number(duration.toFixed(6)),decoded_frame_count:frames,frame_count_difference:frames-(end-start),decode_verified:true,decode_errors:decoded.stderr,measured_container_duration_sec:measured,duration_difference_sec:measured===null?null:Number((measured-duration).toFixed(6)),duration_measurement:probe?'ffprobe format.duration':'ffmpeg input metadata, 0.01-second displayed precision',ffprobe:probe,poster_is_first_encoded_frame:true,ffmpeg_command:[FFMPEG,...args]};
 manifest.ffprobe=FFPROBE;manifest.clips.push(row);manifest.clips.sort((x,y)=>x.article_id.localeCompare(y.article_id));save();
 console.log(JSON.stringify({stage:'verified',id,frames,frame_difference:row.frame_count_difference,duration:measured,duration_difference:row.duration_difference_sec}));
 if(frames!==end-start)throw Error(`${id}: frame count mismatch`);
}
(async()=>{save();let cursor=0;async function worker(){while(cursor<req.articles.length){const article=req.articles[cursor++];await clip(article);}}await Promise.all([worker(),worker()]);manifest.status='complete';manifest.completed_at=new Date().toISOString();manifest.article_count=manifest.clips.length;manifest.decode_verified_count=manifest.clips.filter(x=>x.decode_verified).length;manifest.poster_count=manifest.clips.filter(x=>fs.existsSync(x.poster_file)).length;manifest.frame_count_mismatch_count=manifest.clips.filter(x=>x.frame_count_difference!==0).length;manifest.ffprobe_verified_count=manifest.clips.filter(x=>x.ffprobe).length;manifest.total_requested_frames=manifest.clips.reduce((s,x)=>s+x.requested_frame_count,0);manifest.total_decoded_frames=manifest.clips.reduce((s,x)=>s+x.decoded_frame_count,0);manifest.max_absolute_duration_difference_sec=Math.max(...manifest.clips.map(x=>Math.abs(x.duration_difference_sec)));if(!FFPROBE)manifest.limitations.push('ffprobe executable unavailable locally; frame counts use full ffmpeg decode and duration uses ffmpeg metadata (0.01-second display precision). ffprobe requirement remains blocked.');save();console.log(JSON.stringify({stage:'complete',manifest:MANIFEST,...{count:manifest.article_count,decode_count:manifest.decode_verified_count,ffprobe_count:manifest.ffprobe_verified_count}}));})().catch(e=>{manifest.status='failed';manifest.error=e.stack;save();console.error(e.stack);process.exitCode=1;});
