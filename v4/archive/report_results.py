"""Summarize inspected run artifacts. Execution diagnostics are never called accuracy."""
import argparse,collections,datetime,hashlib,json
from pathlib import Path
from evaluate_baseline import validate_document
ROOT=Path(__file__).resolve().parent;RUN=ROOT/'runs'/'baseline_20261103'
IDS=['l8kl_k2YpoY','a3MZn5k1evw','uVU5M3Y6IkY'];ARTICLES={'news_item','brief','interview','live_report','unknown'}
def read(p,default=None):return json.loads(p.read_text(encoding='utf-8-sig')) if p.exists() else default
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def build(verify_source=False):
    rows=[]
    for vid in IDS:
        base=RUN/'assets'/vid;a=read(base/'asset.json');stt=read(base/'stt.json',{});inp=read(RUN/'inputs'/f'{vid}.json',{'clips':[]})
        align=read(base/'audio_alignment.json',{});comp=read(base/'youtube_comparison.json',{})
        row={'asset_id':vid,'date':a['broadcast_date'],'split':a['split'],'source_duration_sec':a['duration_sec'],
             'stt_segments':len(stt.get('raw_segments',[])),'stt_words':len(stt.get('words',[])),
             'stt_quality':stt.get('quality'),'stt_elapsed_seconds':stt.get('elapsed_seconds'),
             'audio_duration_delta_sec':align.get('duration_delta_sec'),'youtube_comparison_status':comp.get('status'),
             'expected_clips_per_method':len(inp['clips']),'methods':{},'evaluation':read(RUN/'evaluation'/f'{vid}.json',{'status':'not_run'})}
        if verify_source:row['source_integrity']={'checked_at':datetime.datetime.now().astimezone().isoformat(),'sha256_matches':sha(Path(a['source_path']))==a['source_sha256']}
        for method in ['A','B','C']:
            raw=[read(p) for p in sorted((RUN/'raw'/method/vid).glob('*.json'))]
            pred=read(RUN/'predictions'/method/f'{vid}.json')
            validation=validate_document(pred,vid,method) if pred else []
            row['methods'][method]={'raw_clips_completed':len(raw),'expected_clips':len(inp['clips']),
                'seam_reanalysis_calls_completed':len(list((RUN/'seams'/method/vid).glob('*.json'))),
                'parse_failures':[r['clip_id'] for r in raw if r.get('parse_error')],
                'generation_limit_hits':[r['clip_id'] for r in raw if r.get('generation_limit_hit')],
                'inference_seconds_sum':round(sum(r.get('elapsed_seconds',0) for r in raw),2),
                'preprocessing_seconds_sum':round(sum(r.get('preprocessing_seconds',0) for r in raw),2),
                'torch_peak_allocated_gib':max((r.get('peak_vram_gib',0) for r in raw),default=None),
                'predicted_article_candidates':sum(s['type'] in ARTICLES for s in pred['segments']) if pred else None,
                'predicted_type_counts':dict(collections.Counter(s['type'] for s in pred['segments'])) if pred else {},
                'structural_validation':validation,
                'source_identity_matches':pred.get('source_sha256')==a['source_sha256'] and pred.get('duration_sec')==a['duration_sec'] if pred else None,
                'cross_clip_merges':sum(len(s.get('merge_evidence',[])) for s in pred['segments']) if pred else 0,
                'format_repaired_seams':len(pred.get('postprocessing',{}).get('repaired_seams',[])) if pred else 0,
                'warnings':pred.get('warnings',[]) if pred else [{'error':'predictions_not_generated'}]}
        clips=read(RUN/'review'/f'clips_C_{vid}.json',{'clips':[]})['clips']
        row['review_clips']={'count':len(clips),'files_present':all(Path(c['video_file']).is_file() for c in clips),
            'word_crossing_start_count':sum(bool(c['start_diagnostics']['crossing_words']) for c in clips),
            'word_crossing_end_count':sum(bool(c['end_diagnostics']['crossing_words']) for c in clips),
            'nearby_signoff_detected_count':sum(bool(c['end_diagnostics'].get('nearby_reporter_signoff_extension')) for c in clips)}
        rows.append(row)
    completed=sum(m['raw_clips_completed'] for r in rows for m in r['methods'].values())
    expected=sum(r['expected_clips_per_method']*3 for r in rows)
    failure_count=sum(len(m['parse_failures']) for r in rows for m in r['methods'].values())
    submission=read(RUN/'review_submission_receipt.json') or {}
    pending_gold=[r['asset_id'] for r in rows if r['evaluation'].get('status')!='evaluated']
    metrics_available=any(m.get('status')=='evaluated' for r in rows for m in r['evaluation'].get('methods',{}).values())
    interpretation_line=('[blocked] 사람 검수 정답을 이용한 평가 미완료: '+', '.join(pending_gold)+'. 해당 방송의 정확도 차이와 STT 기여도를 확정하지 않는다.' if pending_gold else '사람 검수 정답 대조 결과가 evaluation 파일에 있다. 개별 방법의 evaluated/invalid_prediction 상태를 확인해야 하며, 이 자료만으로 일반화나 LoRA 필요성을 확정하지 않는다.')
    obj={'generated_at':datetime.datetime.now().astimezone().isoformat(),'run_dir':str(RUN),
         'inference_completed_clips':completed,'inference_expected_clips':expected,'parse_failure_count':failure_count,
         'seam_reanalysis_calls_completed':sum(m['seam_reanalysis_calls_completed'] for r in rows for m in r['methods'].values()),
         'runtime_scope':'Per-clip generation sums exclude model loading and source-seam reanalysis; not end-to-end wall time',
         'inference_execution_complete':completed==expected and expected>0,
         'received_review_submission':submission,'accuracy_evaluation_available':metrics_available,'independent_reference_verified':False,'training_performed':False,'scheduled_tasks_created':False,
         'assets':rows,'experiment':read(RUN/'experiment.json'),'postprocess_protocol':read(RUN/'POSTPROCESS_PROTOCOL_FROZEN.json'),
         'interpretation':'Counts, runtime, ASR differences and model agreement are not accuracy. Human gold is required.'}
    old=read(RUN/'assets'/IDS[0]/'stt_failed_attempt01.json')
    if old:
        counter=collections.Counter(s['text'].strip() for s in old['raw_segments']);text,n=counter.most_common(1)[0]
        obj['preserved_failure']={'type':'repetitive_initial_asr','asset_id':IDS[0],'segments':len(old['raw_segments']),'most_repeated_text':text,'repeat_count':n,'file':'assets/'+IDS[0]+'/stt_failed_attempt01.json'}
    (RUN/'SUMMARY.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# KBC v4 실행 결과',f"\n집계 시각: {obj['generated_at']}",
      '\n## 현재 상태',f'- A/B/C 추론 파일: {completed}/{expected}. JSON 파싱 실패: {failure_count}건.',
      f"- C 기반 검수용 MP4: {sum(r['review_clips']['count'] for r in rows)}개.",
      '- 학습·LoRA·예약 작업 없음. 원본 Qwen은 4비트 NF4/FP16 추론이며 가중치 파일은 변경하지 않음.',
      '- 아래 출력 건수와 처리 시간은 정확도가 아님. 사람 검수 정답이 없는 방송은 평가 차단.',
      '\n## 방송별 실제 산출물']
    for r in rows:
        lines += [f"\n### {r['date']} / {r['asset_id']} / {r['split']}",
          f"- 원본 {r['source_duration_sec']:.3f}초, STT {r['stt_segments']}구간 / {r['stt_words']}단어, 입력 {r['expected_clips_per_method']}개.",
          f"- 오디오 길이 차이 {r['audio_duration_delta_sec']:+.6f}초. 사람 A/V 정밀 검수와는 별개.",
          f"- 자막 비교: {r['youtube_comparison_status']}. 정답 대비 WER가 아님.",
          f"- 평가 상태: {r['evaluation']['status']}."]
        for method,m in r['methods'].items():
            lines += [f"- {method}: 실행 {m['raw_clips_completed']}/{m['expected_clips']}, 기사 후보 {m['predicted_article_candidates']}, 파싱 실패 {len(m['parse_failures'])}, 클립 병합 {m['cross_clip_merges']}, 경고 {len(m['warnings'])}; 클립 추론 합계 {m['inference_seconds_sum']:.1f}초(적재·경계 재분석 제외), 추가 경계 분석 {m['seam_reanalysis_calls_completed']}회, torch peak allocated {m['torch_peak_allocated_gib']}GiB."]
        lines += [f"- C 검수 MP4 {r['review_clips']['count']}개, 원래 예측의 단어 중간 경계 경고 시작 {r['review_clips']['word_crossing_start_count']} / 종료 {r['review_clips']['word_crossing_end_count']}건."]
        if verify_source:lines.append(f"- 원본 SHA-256 재확인: {r['source_integrity']['sha256_matches']}.")
    lines += ['\n## 확인된 실패와 제한',
      '- 최초 Whisper 시도는 동일 문구 반복 환각이 발생해 실패본을 별도로 보존했다. 개발 영상에서 VAD·이전 텍스트 조건 해제·temperature fallback을 조정한 뒤 모든 방송에 동일 설정을 적용했다.',
      '- STT는 단어 시간을 제공하지만 강제 정렬 또는 사람 정답이 아니다. 초기 반복 억제 통과만으로 인식 정확도를 보장하지 않는다.',
      '- 경계 재분석 JSON의 코드 블록 표시는 별도 고정 후처리에서 정규화한다. 원본 응답과 최초 병합 결과는 보존하며 모든 A/B/C에 동일하게 적용한다.',
      '- 영상 입력은 2초 간격이므로 미세 경계는 모델 예측만으로 확정할 수 없다. 원본 프레임 변화, 음성 저에너지, 단어·기자 마무리 멘트 정보를 검수 보조로 저장했다.',
      '- 검수용 MP4의 보정/여유 구간은 A/B/C raw 예측 평가에 적용하지 않는다. 최종 방송용 자동 컷이라고 부르지 않는다.',
      '- 평가 방송은 과거 작업에서 관찰된 자료다. 완전한 미노출 검증이 아니며 새 방송일 검증이 추가로 필요하다.',
      '- 최적화된 causal_conv1d/flash-linear-attention 커널이 없어 현재 Qwen은 기본 PyTorch 경로를 사용한다. 속도 문제를 LoRA로 해결할 수 있다고 해석하지 않는다.',
      '\n## 구체적인 개발 영상 검수 후보',
      '- 10월 28일 C: 817.000초는 STT 단어와 다음 구절이 이어지는 지점이며 원본 818.017/820.019초 프레임도 캠퍼스 화면을 보인다. 경계가 이른지 직접 확인해야 한다.',
      '- 같은 영상의 946.500, 984.000, 1020.000초에도 STT 단어 중간 경계 후보가 있다. STT 단어 시간 자체도 추정치다.',
      '- 254.000~255.000초는 C 출력에서 미배정된 1초다. 의도된 전환 여백인지 확인이 필요하다.',
      '- 근거 프레임·발화·검수 질문 5건: `review/findings_dev_1028.md` 및 `.json`. 모두 AI 검수 후보이며 사람 정답이 아니다.',
      '\n## 수신된 검수 파일',
      ('- 10월 28일 다운로드 파일은 reviewed 표시와 검수 메타데이터가 있고 원본 연결·구조 검사도 통과했다. 다만 시간·유형·제목이 C 초안과 모두 동일하다. 이는 사람 검수가 없었다는 뜻은 아니지만, 파일만으로 독립성을 확인할 수는 없다. 원본을 `review/received/`에 보존하고 검수자 표시 파일 기준으로 조건부 비교했다. C와 동일한 참조에서 나온 만점을 독립적인 정확도 증거로 해석하지 않는다.' if submission.get('core_fields_identical_to_C_seed') else '- 수신 파일의 상태는 `review_submission_receipt.json`에서 확인한다.'),
      '\n## STT 기여도와 LoRA 판단',
      interpretation_line,
      '모델 출력 차이만으로 C가 더 정확하다고 주장하지 않는다. 정답 평가가 있더라도 별도의 일반화 검증 없이 LoRA 필요성을 확정하지 않는다.',
      '다음 순서는 원본 영상·음성 직접 검수 → 누락/중복/마무리 멘트 교정 → gold 저장 → A/B/C 평가 → 독립 방송일 재검증이다. 그 뒤에도 같은 종류의 오류가 반복될 때만 별도 승인을 받고 학습을 검토한다.',
      '\n## 바로 확인할 위치',
      '- 사람 검수 화면: `review/index.html`',
      '- 기사 영상: `review/clips/`',
      '- 원본 시간 CSV: `review/timecodes_C_영상ID.csv`',
      '- 상세 예측: `predictions/A`, `predictions/B`, `predictions/C`',
      '- 원본 모델 응답/시간/메모리: `raw/`',
      '- 정답 대조 상태: `evaluation/`',
      '- 전체 기계 판독 요약: `SUMMARY.json`',
      '- 실행 명령과 검수 절차: 상위 v4의 `README.md`',
      '- 데이터 재사용 구조: 상위 v4의 `PLATFORM_METADATA.md`와 `catalog.sqlite`']
    if metrics_available:
        lines+=['\n## 검수자 표시 참조 기준의 조건부 수치',
                '10월 28일 참조의 시간·유형·제목은 C 초안과 동일하다. 따라서 C의 1.0 및 0초 오차는 동일 참조와의 일치이며, 독립 정확도 또는 STT의 실제 개선량을 입증하지 않는다.']
        for r in rows:
            for method,m in r['evaluation'].get('methods',{}).items():
                if m.get('status')!='evaluated':continue
                x=m['interval_iou_0_5'];b=m['matched_boundary_errors_sec']
                lines.append(f"- {r['date']} {method}: IoU≥0.5 정밀도 {x['precision']:.4f}, 재현율 {x['recall']:.4f}, F1 {x['f1']:.4f}; 매칭 구간 시작 MAE {b['start']['mae']:.3f}초, 종료 MAE {b['end']['mae']:.3f}초.")
    (RUN/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'completed':completed,'expected':expected,'parse_failures':failure_count,'report':str(RUN/'REPORT.md')},ensure_ascii=False))
    return obj
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--verify-source',action='store_true');a=ap.parse_args();build(a.verify_source)
