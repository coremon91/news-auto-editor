#!/usr/bin/env python3
"""Offline original-media review. CLI: python refine_review.py --run-dir newrun
Only reads signals.json, frame_timeline.json, article_candidates.json and original
media; writes index.html. No models, recognition, training, or media exports.
Frame time_sec is analysis-relative; source currentTime = time_sec + video_origin_sec.
Native frames must be consecutive from zero. Final exclusive sentinel maps to duration.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def number(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(name + ' must be finite numeric')
    return v


def integer(v, name):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(name + ' must be an integer')
    return v


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def validate_intervals(items, count, label='articles', allow_overlap=False):
    if not isinstance(items, list):
        raise ValueError(label + ' must be a list')
    last, ids = -1, set()
    for a in items:
        if not isinstance(a, dict):
            raise ValueError(label + ' items must be objects')
        s = integer(a.get('start_frame_index'), label + '.start_frame_index')
        e = integer(a.get('end_frame_index_exclusive'), label + '.end_frame_index_exclusive')
        if not 0 <= s < e <= count or (not allow_overlap and s < last):
            raise ValueError(label + ': negative, empty, reversed, overlapping or unordered bounds')
        last = e
        if 'article_id' in a:
            identity = str(a['article_id'])
            if not identity.strip() or identity in ids:
                raise ValueError(label + ': duplicate/empty article_id')
            ids.add(identity)


def strict_json(text):
    def reject(value):
        raise ValueError('Nonfinite JSON constant is not allowed: ' + value)
    return json.loads(text, parse_constant=reject)


def load_run(run_dir, verify_source=True):
    root = Path(run_dir).resolve()
    def read(name):
        return strict_json((root / name).read_text(encoding='utf-8-sig'))
    signals = read('signals.json')
    if not isinstance(signals, dict) or not isinstance(signals.get('asset'), dict):
        raise ValueError('signals.asset must be an object')
    a = signals['asset']
    for k in ('asset_id', 'source_path', 'source_sha256'):
        if not isinstance(a.get(k), str) or not a[k].strip():
            raise ValueError('asset.' + k + ' required')
    if not re.fullmatch(r'[a-fA-F0-9]{64}', a['source_sha256']):
        raise ValueError('invalid source_sha256')
    for k in ('video_fps', 'duration_sec'):
        if number(a.get(k), k) <= 0:
            raise ValueError(k + ' must be positive')
    if number(a.get('video_origin_sec'), 'video_origin_sec') < 0:
        raise ValueError('video_origin_sec must be nonnegative')
    source = Path(a['source_path']).expanduser()
    if not source.is_absolute():
        raise ValueError('source_path must be absolute')
    if verify_source:
        if not source.is_file() or sha256_file(source).lower() != a['source_sha256'].lower():
            raise ValueError('original source missing or SHA256 mismatch')
    timeline = read('frame_timeline.json')
    frames = timeline.get('frames') if isinstance(timeline, dict) else timeline
    if not isinstance(frames, list) or not frames:
        raise ValueError('timeline must be nonempty list or {frames:[...]}')
    last = -1
    for i, f in enumerate(frames):
        if not isinstance(f, dict) or integer(f.get('frame_index'), 'frame_index') != i:
            raise ValueError('timeline must contain all consecutive native frames starting at 0')
        t = number(f.get('time_sec'), 'time_sec')
        if not 0 <= t < a['duration_sec'] or t <= last:
            raise ValueError('invalid/nonmonotonic frame time')
        last = t
    if abs(frames[0]['time_sec']) > 1e-6:
        raise ValueError('first analysis-relative timestamp must be zero')
    proposals = read('article_candidates.json')
    if not isinstance(proposals, dict):
        raise ValueError('article_candidates must be an object')
    proposal_asset = proposals.get('asset', {})
    if not isinstance(proposal_asset, dict):
        raise ValueError('article_candidates.asset must be an object if supplied')
    for identity in (proposals.get('source_sha256'), proposal_asset.get('source_sha256')):
        if identity is not None and (not isinstance(identity, str) or identity.lower() != a['source_sha256'].lower()):
            raise ValueError('article proposal source SHA256 mismatch')
    if 'asset_id' in proposal_asset and proposal_asset['asset_id'] != a['asset_id']:
        raise ValueError('article proposal asset_id mismatch')
    for k in ('video_origin_sec', 'duration_sec'):
        if k in proposal_asset and abs(number(proposal_asset[k], 'proposal.' + k) - a[k]) > 1e-6:
            raise ValueError('article proposal timeaxis mismatch: ' + k)
    articles = proposals.get('articles')
    # Unreviewed model seeds may conflict. Preserve them for human repair;
    # strict non-overlap validation remains mandatory for reference/export.
    validate_intervals(articles, len(frames), allow_overlap=True)
    times = [f['time_sec'] for f in frames] + [a['duration_sec']]
    for article in articles:
        if not isinstance(article.get('article_id'), (str, int)) or isinstance(article.get('article_id'), bool):
            raise ValueError('candidate article_id required')
        if not isinstance(article.get('title'), str):
            raise ValueError('candidate title must be text')
        for key, bound in (('start_sec', 'start_frame_index'), ('end_sec', 'end_frame_index_exclusive')):
            if key in article and abs(number(article[key], key) - times[article[bound]]) > .002:
                raise ValueError('candidate seconds disagree with native frame timeline')
    return signals, frames, proposals, source


HTML = r'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>원본 영상 기사 경계 검수</title>
<style>body{font:16px system-ui;background:#16191e;color:#edf1f5;margin:20px auto;padding:16px;max-width:1200px}.banner{padding:16px;background:#593e11;border:2px solid #e9ad45}video{width:100%;max-height:55vh;background:black}button,input,textarea{font:inherit;padding:8px;margin:4px;color:inherit;background:#272e38;border:1px solid #8995a4}button{cursor:pointer}input[type=number]{width:110px}.title{width:80%}textarea{width:96%;height:300px;font:14px monospace}article,.panel{border:1px solid #647083;margin:15px 0;padding:14px}.context{color:#ffe0a0}label{display:block;margin:8px 0}a{color:#a6d8ff}#status,#storage{white-space:pre-wrap}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1>원본 영상·음성 검수</h1><p class="banner"><b>모델 보조 초안이며, 최종본이 아닙니다.</b> 제안은 검증된 정답이나 정확도 점수가 아닙니다. 사람이 수정해도 독립 정답으로 자동 인정되지 않습니다. 얼굴의 신원은 추론하거나 표시하지 않습니다.</p>
<p id="asset"></p><video id="video" controls preload="metadata"></video><p><a id="sourceLink">원본 파일 열기</a>. 로컬 재생이 차단되면 프레임 단위 탐색이 가능한 플레이어에서 이 원본을 여세요. 원본 화면과 음성을 모두 확인하기 전에는 검수 확인을 하지 마세요.</p>
<div class="panel"><button id="previous">이전 원본 프레임</button><button id="next">다음 원본 프레임</button><button id="pause">일시정지</button><span id="clock"></span><p>원본 프레임의 실제 시각으로 이동하며 FPS 반올림을 사용하지 않습니다. 브라우저 탐색이 부정확하면 프레임 단위 원본 플레이어로 확인하세요. 미리보기 이동에만 최대 0.0001초의 보정이 적용되며 저장되는 프레임·경계 시각은 바뀌지 않습니다.</p></div>
<p id="storage"></p><p id="status" role="status"></p><p id="seedWarning" class="banner" hidden></p><p id="validation" class="banner" hidden></p><p id="diagnostic"></p><div id="cards"></div>
<div class="panel"><h2>기사 구간 JSON 편집</h2><p>배열에서 기사를 추가·삭제·병합할 수 있습니다. article_id는 중복 없이 유지하고 title, start_frame_index, end_frame_index_exclusive를 지정하세요. 초안의 겹침은 편집 중 허용하되 경고로 표시합니다. 검수본 다운로드에는 정렬되고 겹치지 않는 구간이 필요합니다. 카드 편집·다운로드 전에 JSON을 적용하세요. 페이지를 이동해도 미적용 JSON 입력을 보존합니다.</p><textarea id="editor" spellcheck="false" aria-label="기사 구간 JSON"></textarea><button id="apply">JSON 적용</button></div>
<div class="panel"><h2>사람 검수 결과 다운로드</h2><label>검수자 <input id="reviewer" autocomplete="name"></label><label><input type="checkbox" id="confirm">모델 제안만 수용한 것이 아니라, 모든 기사 구간·내용·경계와 별도의 원본 앞뒤 3초 문맥을 원본 영상과 음성으로 직접 확인했습니다.</label><label><input type="checkbox" id="complete">누락 기사와 빈 구간을 포함한 전체 분석 범위를 검수했고, 제출 목록이 원본 프레임 [0, 타임라인 끝) 범위의 모든 기사 구간을 빠짐없이 담고 있음을 확인했습니다.</label><p>검수 범위는 전체 분석 구간의 기사 분리·내용·경계입니다. 장면 전환, 얼굴 박스, STT 교정은 포함하지 않습니다. 모델 보조 출처와 independent_reference:false를 유지하며 독립 정확도 정답으로 간주하지 않습니다.</p><button id="download">human_review.json 다운로드</button></div>
<details><summary>보존된 원래 제안 값</summary><pre id="proposals"></pre></details><script id="payload" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('payload').textContent),A=D.asset,F=D.frames,N=F.length,T=F.map(x=>x.time_sec).concat([A.duration_sec]),$=id=>document.getElementById(id),v=$('video'),key='kbc-refinement-v1:'+A.source_sha256+':'+A.video_origin_sec+':'+A.duration_sec;
let segments=JSON.parse(JSON.stringify(D.proposals.articles)),dirty=false,storageOK=true,contextEnd=null;
function message(s){$('status').textContent=s;}
function save(){try{localStorage.setItem(key,JSON.stringify({segments,editor:$('editor').value,dirty,reviewer:$('reviewer').value}));storageOK=true;$('storage').textContent='초안과 JSON 입력을 이 브라우저에 자동 저장했습니다. 다른 환경으로 옮기려면 검수 JSON을 다운로드하세요.';}catch(e){storageOK=false;$('storage').textContent='경고: 브라우저 로컬 저장소를 사용할 수 없습니다. 페이지를 이동하기 전에 JSON을 복사하세요.';}}
function validate(items,allowOverlap=false){if(!Array.isArray(items))throw Error('JSON 배열이 필요합니다');let end=-1;const ids=new Set();for(const a of items){if(!a||typeof a!=='object'||Array.isArray(a))throw Error('각 기사 구간은 객체여야 합니다');const s=a.start_frame_index,e=a.end_frame_index_exclusive;if(!Number.isInteger(s)||!Number.isInteger(e)||s<0||s>=e||e>N||(!allowOverlap&&s<end))throw Error('원본 프레임 범위가 잘못되었거나 겹치거나 순서가 맞지 않습니다');end=e;const id=String(a.article_id??'');if(!id.trim()||ids.has(id))throw Error('중복 없는 article_id가 필요합니다');ids.add(id);if(typeof a.title!=='string')throw Error('title은 텍스트여야 합니다');}return items;}
function currentFrame(){let lo=0,hi=N,t=v.currentTime-A.video_origin_sec;while(lo<hi){const m=(lo+hi)>>1;if(T[m]<=t)lo=m+1;else hi=m;}return Math.max(0,Math.min(N-1,lo-1));}
function seekTime(t){save();v.pause();contextEnd=null;v.currentTime=A.video_origin_sec+Math.max(0,Math.min(A.duration_sec,t));v.scrollIntoView({behavior:'auto',block:'start'});}
function seekFrame(i){i=Math.max(0,Math.min(N,i));/* Preview only: stay strictly inside the selected native frame. Saved indices and T remain untouched. */const epsilon=i<N?Math.min(0.0001,(T[i+1]-T[i])/2):0;seekTime(T[i]+epsilon);}
function playBoundaryContext(t,name){const cs=Math.max(0,t-3),ce=Math.min(A.duration_sec,t+3);seekTime(cs);contextEnd=A.video_origin_sec+ce;message(name+' 원본 문맥: '+cs.toFixed(3)+' ~ '+ce.toFixed(3)+'초 (분석 기준). 원본 문맥, 컷에 추가 안 됨.');v.play().catch(e=>message(e.message));}
function derived(a){const b=JSON.parse(JSON.stringify(a));b.start_sec=T[b.start_frame_index];b.end_sec=T[b.end_frame_index_exclusive];return b;}
function sync(){dirty=false;$('editor').value=JSON.stringify(segments,null,2);save();}
function change(i,k,value){if(dirty){message('먼저 저장된 JSON 입력을 적용하세요. 입력 내용은 보존되어 있습니다.');render();return;}const copy=JSON.parse(JSON.stringify(segments));copy[i][k]=value;try{validate(copy,true);segments=copy.map(derived);$('confirm').checked=false;$('complete').checked=false;sync();render();}catch(e){message(e.message);render();}}
function button(text,fn,parent){const b=document.createElement('button');b.textContent=text;b.onclick=fn;parent.appendChild(b);}
function render(){try{validate(segments);$('validation').hidden=true;}catch(e){$('validation').hidden=false;$('validation').textContent='초안 충돌: '+e.message+'. 검수본 다운로드 전에 수정하세요. 현재 초안과 JSON 입력은 저장되어 있습니다.';}const root=$('cards');root.replaceChildren();segments.forEach((a,i)=>{const c=document.createElement('article'),h=document.createElement('h2');h.textContent=String(a.article_id);c.appendChild(h);const title=document.createElement('input');title.className='title';title.value=a.title;title.setAttribute('aria-label','기사 제목');title.onchange=()=>change(i,'title',title.value);c.appendChild(title);
for(const [field,name] of [['start_frame_index','시작 (포함)'],['end_frame_index_exclusive','종료 (제외)']]){const row=document.createElement('div'),label=document.createElement('label'),input=document.createElement('input');label.textContent=name+' 원본 프레임 ';input.type='number';input.min=0;input.max=N;input.step=1;input.value=a[field];input.onchange=()=>change(i,field,Number(input.value));label.appendChild(input);row.appendChild(label);button('이전 프레임으로 수정 (-1)',()=>change(i,field,a[field]-1),row);button('다음 프레임으로 수정 (+1)',()=>change(i,field,a[field]+1),row);if(field==='start_frame_index'){button('시작 포함 프레임 보기',()=>seekFrame(a.start_frame_index),row);button('시작 앞뒤 3초 원본 문맥 재생',()=>playBoundaryContext(T[a.start_frame_index],'시작 경계'),row);}else{button('마지막 포함 프레임',()=>seekFrame(a.end_frame_index_exclusive-1),row);button('다음 프레임(제외)',()=>seekFrame(a.end_frame_index_exclusive),row);button('종료 앞뒤 3초 원본 문맥 재생',()=>playBoundaryContext(T[a.end_frame_index_exclusive],'종료 경계'),row);}c.appendChild(row);}
const p=document.createElement('p');p.textContent='기사 컷: ['+T[a.start_frame_index].toFixed(6)+', '+T[a.end_frame_index_exclusive].toFixed(6)+')초 (분석 기준). 종료 프레임은 제외되며 마지막 포함 프레임은 '+(a.end_frame_index_exclusive-1)+'입니다.';c.appendChild(p);const context=document.createElement('p');context.className='context';context.textContent='원본 문맥, 컷에 추가 안 됨: 시작·종료 경계 각각 앞 3초부터 뒤 3초까지 최대 6초를 재생합니다. 분석 구간 양끝에서는 짧아집니다. 종료값은 다음 기사에 속할 수 있으므로 마지막 포함 프레임과 구별하세요.';c.appendChild(context);const evidence=(D.audio_evidence||[]).find(x=>String(x.article_id)===String(a.article_id));if(evidence){const d=document.createElement('details'),s=document.createElement('summary'),pre=document.createElement('pre');s.textContent='초안 경계 음성·STT 진단 (독립 정답 아님, 경계 편집 시 자동 갱신 안 됨)';pre.textContent=JSON.stringify(evidence,null,2);d.append(s,pre);c.appendChild(d);}if(Array.isArray(a.warnings)&&a.warnings.length){const warning=document.createElement('p');warning.className='context';warning.textContent='원래 제안의 경고: '+a.warnings.join('; ');c.appendChild(warning);}root.appendChild(c);});}
$('asset').textContent='원본 '+A.asset_id+' | SHA256 '+A.source_sha256+' | 원본 currentTime = 분석 시각 + '+A.video_origin_sec+'초 | 원본 '+N+'프레임';v.src=D.source_uri;$('sourceLink').href=D.source_uri;$('proposals').textContent=JSON.stringify(D.proposals,null,2);$('editor').value=JSON.stringify(segments,null,2);
try{const raw=localStorage.getItem(key);if(raw){const old=JSON.parse(raw);validate(old.segments,true);segments=old.segments;$('editor').value=typeof old.editor==='string'?old.editor:JSON.stringify(segments,null,2);dirty=!!old.dirty;$('reviewer').value=old.reviewer||'';message('저장된 초안과 미적용 JSON을 복원했습니다. 검수 확인 항목은 다시 직접 확인해야 합니다.');}}catch(e){message('초안 복원 실패: '+e.message);}
$('editor').oninput=()=>{dirty=true;$('confirm').checked=false;$('complete').checked=false;save();};$('reviewer').oninput=save;$('confirm').onchange=save;$('complete').onchange=save;
$('apply').onclick=()=>{try{segments=validate(JSON.parse($('editor').value),true).map(derived);$('confirm').checked=false;$('complete').checked=false;sync();render();message('JSON을 적용했습니다. 변경 사항을 원본 영상·음성으로 다시 확인하세요.');}catch(e){message('적용하지 못함: '+e.message);save();}};
$('previous').onclick=()=>seekFrame(currentFrame()-1);$('next').onclick=()=>seekFrame(currentFrame()+1);$('pause').onclick=()=>{v.pause();contextEnd=null;save();};v.ontimeupdate=()=>{$('clock').textContent='원본 '+v.currentTime.toFixed(6)+'초 | 분석 '+(v.currentTime-A.video_origin_sec).toFixed(6)+'초 | 프레임 '+currentFrame();if(contextEnd!==null&&v.currentTime>=contextEnd){v.pause();contextEnd=null;}};v.onerror=()=>message('원본 영상을 불러올 수 없거나 지원되지 않습니다. 원본 영상·음성을 직접 확인하지 않았다면 검수 완료를 선택하지 마세요.');v.onloadedmetadata=()=>{if(v.duration+.05<A.video_origin_sec+A.duration_sec)message('오류: 원본 영상 길이가 분석 타임라인보다 짧습니다. 제출하지 마세요.');};
$('download').onclick=()=>{try{if(dirty)throw Error('다운로드 전에 JSON을 적용하세요');validate(segments);const reviewer=$('reviewer').value.trim();if(!reviewer)throw Error('검수자를 입력하세요');if(!$('confirm').checked)throw Error('원본 영상과 음성 직접 확인이 필요합니다');if(!$('complete').checked)throw Error('전체 범위 기사 누락 여부 확인이 필요합니다');if(Number.isFinite(v.duration)&&v.duration+.05<A.video_origin_sec+A.duration_sec)throw Error('원본 길이가 타임라인보다 짧습니다');const reviewedAt=new Date().toISOString(),provenance={method:'model_assisted',independent_reference:false,warning:'Human-refined proposals, not independent reference labels'},human={reviewer,reviewed_at:reviewedAt,review_status:'reviewed',direct_original_video_audio_confirmed:true};const out={schema_version:'kbc.human_annotations.v1',source_sha256:A.source_sha256,human_review:human,modules:{articles:{complete:true,scope:[{start_frame_index:0,end_frame_index_exclusive:N}],seed_provenance:provenance,segments:segments.map(derived)}},source_identity:A,timeaxis:{unit:'native_frame',start_inclusive:true,end_exclusive:true,frame_count:N,video_origin_sec:A.video_origin_sec,analysis_duration_sec:A.duration_sec,source_currentTime_formula:'analysis_time_sec + video_origin_sec',frame_timeline:F},reviewer,reviewed_at:reviewedAt,review_status:'reviewed',direct_original_video_audio_confirmed:true,reviewed_scope:{module:'articles',all_submitted_segments:true,boundaries:true,content:true,original_context_seconds:3,other_modules:false,complete_article_coverage:true},seed_provenance:{method:'model_assisted',independent_reference:false,warning:'Human-refined proposals, not independent reference labels'},segments:segments.map(derived),proposed_values:D.proposals};const url=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='human_review.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);save();message('검수 JSON을 다운로드했습니다. 최종 영상이나 자동 정확도 점수가 아닙니다.');}catch(e){message(e.message);}};
try{validate(D.proposals.articles);}catch(e){$('seedWarning').hidden=false;$('seedWarning').textContent='원래 미검수 초안의 충돌: '+e.message+'. 원래 제안을 그대로 보존한 것이며 검수 정답으로 수용한 것이 아닙니다.';}if(D.audio_evidence_uri){const link=document.createElement('a');link.href=D.audio_evidence_uri;link.textContent='전체 audio_evidence.json 진단 열기';$('diagnostic').appendChild(link);}if(D.audio_evidence_warning)message(D.audio_evidence_warning);
window.addEventListener('beforeunload',e=>{save();if(!storageOK){e.preventDefault();e.returnValue='';}});render();save();
</script></html>'''


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    args = p.parse_args(argv)
    try:
        signals, frames, proposals, source = load_run(args.run_dir)
        payload = {'asset': signals['asset'], 'frames': frames, 'proposals': proposals, 'source_uri': source.as_uri()}
        # Optional diagnostics only; never overwrite candidates or turn energy
        # measurements / Whisper words into human ground truth.
        diagnostic = args.run_dir.resolve() / 'audio_evidence.json'
        if diagnostic.is_file():
            payload['audio_evidence_uri'] = diagnostic.as_uri()
            try:
                evidence = strict_json(diagnostic.read_text(encoding='utf-8-sig'))
                boundaries = evidence.get('boundaries') if isinstance(evidence, dict) else None
                if not isinstance(boundaries, list):
                    raise ValueError('audio evidence boundaries must be a list')
                compact = []
                for item in boundaries:
                    if not isinstance(item, dict):
                        continue
                    entry = {'article_id': item.get('article_id')}
                    for side in ('start', 'end'):
                        detail = item.get(side)
                        if isinstance(detail, dict):
                            entry[side] = {k: detail[k] for k in ('candidate_sec', 'candidate_frame_index', 'source_audio_window_sec', 'nearby_stt_words', 'estimated_word_crossings', 'warnings') if k in detail}
                    compact.append(entry)
                payload['audio_evidence'] = compact
            except (OSError, ValueError, TypeError) as exc:
                payload['audio_evidence_warning'] = 'Optional audio diagnostic unavailable: ' + str(exc)
        encoded = json.dumps(payload, ensure_ascii=False).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
        out = args.run_dir.resolve() / 'index.html'
        out.write_text(HTML.replace('__PAYLOAD__', encoded), encoding='utf-8')
        print(out)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.exit(2, 'Review generation blocked: ' + str(exc) + '\n')


if __name__ == '__main__':
    main()
