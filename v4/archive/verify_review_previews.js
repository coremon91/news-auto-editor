'use strict';
const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process');
const r=path.join(__dirname,'runs','refinement_20261103_1028'),read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const m=read(path.join(r,'review_media_manifest.json')),ex=read(path.join(r,'ai_review_evidence','exact_frames.json'));
if(m.status!=='complete'||m.clips.length!==15)throw Error('Incomplete media');
function run(args){let q=cp.spawnSync(m.ffmpeg,args,{encoding:'utf8',windowsHide:true,maxBuffer:10*1024*1024});if(q.status!==0)throw Error(q.stderr);return q.stderr;}
function ssim(a,b){let s=run(['-hide_banner','-nostdin','-v','info','-threads','1','-i',a,'-threads','1','-i',b,'-filter_complex_threads','1','-lavfi','[0:v][1:v]ssim','-f','null','NUL']);let v=s.match(/All:([\d.]+)/);if(!v)throw Error('No SSIM');return +v[1];}
let records=[];
for(const c of m.clips){
 if(!c.decode_verified||c.frame_count_difference!==0||!c.ffprobe)throw Error('Unverified '+c.article_id);
 const first=path.join(r,'ai_review_evidence',ex.find(x=>x.frame_index===c.source_first_frame_index).path);
 const last=path.join(r,'ai_review_evidence',ex.find(x=>x.frame_index===c.source_end_frame_index_exclusive-1).path);
 const lastPreview=path.join(r,'review_clips',c.article_id+'.last.jpg');
 if(!fs.existsSync(lastPreview))run(['-hide_banner','-v','error','-nostdin','-n','-sseof','-1','-threads','1','-i',c.video_file,'-vf','reverse','-frames:v','1','-q:v','2',lastPreview]);
 const a=ssim(first,c.poster_file),b=ssim(last,lastPreview);
 if(Math.min(a,b)<.95)throw Error(c.article_id+' endpoint visual mismatch '+a+' / '+b);
 records.push({article_id:c.article_id,first_frame_ssim:a,last_frame_ssim:b,expected_frames:c.requested_frame_count,decoded_frames:c.decoded_frame_count});
 console.log(c.article_id+' original endpoints matched '+a+' '+b);
}
let out={status:'technical_checks_passed',article_count:records.length,source_endpoint_matches:30,minimum_ssim:Math.min(...records.flatMap(x=>[x.first_frame_ssim,x.last_frame_ssim])),records,editorial_accuracy:false,warning:'Encoding alignment only. Does not establish correct story boundaries or human review.',verified_at:new Date().toISOString()};
fs.writeFileSync(path.join(r,'review_preview_verification.json'),JSON.stringify(out,null,2));console.log(JSON.stringify({count:records.length,minimum_ssim:out.minimum_ssim}));
