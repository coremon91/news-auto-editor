"""Uniform, no-model/no-gold JSON fence repair for cached seam decisions. Original outputs retained."""
import argparse,ast,datetime,hashlib,json,os,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent;RUN=ROOT/'runs'/'baseline_20261103'
IDS=['l8kl_k2YpoY','a3MZn5k1evw','uVU5M3Y6IkY']
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,o):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def decision(text):
    t=text.strip()
    if t.startswith('```'):t=re.sub(r'^```(?:json)?\s*','',t,flags=re.IGNORECASE);t=re.sub(r'\s*```$','',t)
    try:
        o=json.loads(t);v=o.get('same_article');return v if isinstance(v,bool) else None
    except (ValueError,AttributeError,TypeError):return None

def freeze():
    assert decision('```json\n{"same_article":false}\n```') is False
    assert decision('{"same_article":true}') is True
    assert decision('```JSON\n{"same_article":true}\n```') is True
    assert decision('{"same_article":"true"}') is None
    assert decision('unstructured text') is None
    experiment=read(RUN/'experiment.json');assert digest(ROOT/'infer_qwen.py')==experiment['code_sha256'],'Frozen inference code changed'
    protocol={'version':'seam-json-fence-normalization/1','code_sha256':digest(Path(__file__)),
        'experiment_sha256':digest(RUN/'experiment.json'),'model_calls':0,'gold_input':False,'raw_outputs_preserved':True}
    p=RUN/'POSTPROCESS_PROTOCOL_FROZEN.json'
    if p.exists():assert read(p)['protocol']==protocol,'Postprocess changed; create a new versioned experiment'
    else:
        if (RUN/'EVAL_PROTOCOL_FROZEN.json').exists():raise RuntimeError('Do not introduce new postprocessing after evaluation inference begins')
        write(p,{'frozen_at':datetime.datetime.now().astimezone().isoformat(),'protocol':protocol})
    return protocol

def process(asset='all',methods=('A','B','C')):
    protocol=freeze();tree=ast.parse((ROOT/'infer_qwen.py').read_text(encoding='utf-8-sig'))
    names={'now','read','write','stitch'}
    ns={'datetime':datetime,'json':json,'os':os,'Path':Path,'RUN':RUN}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'infer_qwen.py','exec'),ns)
    original_read=ns['read'];original_write=ns['write'];results=[]
    for vid in IDS:
        if asset not in ('all',vid):continue
        for method in methods:
            predpath=RUN/'predictions'/method/f'{vid}.json'
            if not predpath.exists():continue
            old=read(predpath)
            if any(w.get('error')=='not_run' for w in old.get('warnings',[])):continue
            repaired=[]
            for p in sorted((RUN/'seams'/method/vid).glob('*.json')):
                obj=read(p);parsed=decision(obj.get('raw_text',''));cached=obj.get('same_article')
                if isinstance(cached,bool):
                    if isinstance(parsed,bool) and cached!=parsed:raise RuntimeError('Unexpected conflicting cached seam value')
                    continue
                if isinstance(parsed,bool):
                    new=dict(obj,same_article=parsed,normalization='JSON code fences removed; no semantic rewriting',
                             original_decision=cached,original_file_sha256=digest(p))
                    dest=RUN/'seam_decisions_normalized'/method/vid/p.name;write(dest,new)
                    repaired.append({'seam_sec':obj['seam_sec'],'same_article':parsed,'source':str(p)})
            archive=RUN/'predictions_before_postprocess'/method/f'{vid}.json'
            if not archive.exists():write(archive,old)
            before=read(archive)
            def patched_read(p):
                p=Path(p)
                if p.is_relative_to(RUN/'seams'):
                    normalized=RUN/'seam_decisions_normalized'/p.relative_to(RUN/'seams')
                    if normalized.exists():return original_read(normalized)
                return original_read(p)
            def patched_write(p,obj):
                obj['postprocessing']={**protocol,'repaired_seams':repaired,'original_prediction':str(archive)}
                original_write(p,obj)
            ns['read']=patched_read;ns['write']=patched_write
            new=ns['stitch'](vid,method)
            row={'asset_id':vid,'method':method,'repaired_decisions':repaired,'segments_before':len(before['segments']),
                 'segments_after':len(new['segments']),'warnings_before':len(before.get('warnings',[])),
                 'warnings_after':len(new.get('warnings',[]))}
            write(RUN/'postprocessing'/method/f'{vid}.json',row);results.append(row)
    print(json.dumps({'protocol':protocol,'processed':results},ensure_ascii=False))
    return results
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--asset',default='all');ap.add_argument('--methods',nargs='+',choices=['A','B','C'],default=['A','B','C']);ap.add_argument('--freeze-only',action='store_true');a=ap.parse_args()
    if a.freeze_only:print(json.dumps(freeze(),ensure_ascii=False))
    else:process(a.asset,a.methods)
