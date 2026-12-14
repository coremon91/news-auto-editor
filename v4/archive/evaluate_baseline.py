#!/usr/bin/env python3
"""Evaluate baseline predictions against reviewed human labels only."""
from __future__ import annotations
import argparse,json,math,statistics
from datetime import datetime,timezone
from pathlib import Path
from typing import Any

METHODS=("A","B","C")
SCORED_TYPES={"news_item","brief","interview","live_report"}
EXCLUDED_TYPES={"cold_open","anchor_opening","outro"}
EPS=1e-12

def _finite(v:Any)->bool:return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(float(v))
def _issue(path,message,level="error"):return {"level":level,"path":path,"message":message}
def _ratio(a,b):return a/b if b else None
def _pct(values,q):
    if not values:return None
    v=sorted(values); p=(len(v)-1)*q; lo=int(p); hi=math.ceil(p)
    return v[lo] if lo==hi else v[lo]+(v[hi]-v[lo])*(p-lo)
def _prf(matches,pred,gold):
    p,r=_ratio(matches,pred),_ratio(matches,gold)
    f1=0.0 if matches==0 and gold>0 else (2*p*r/(p+r) if p is not None and r is not None and p+r else None)
    return {"matched":matches,"predicted":pred,"gold":gold,"precision":p,"recall":r,"f1":f1}

def validate_document(doc:Any,expected_asset_id:str|None=None,expected_method:str|None=None,require_human_gold=False):
    issues=[]
    if not isinstance(doc,dict):return [_issue("$","document must be an object")]
    if expected_asset_id is not None and doc.get("asset_id")!=expected_asset_id:issues.append(_issue("asset_id","does not match requested asset id"))
    if expected_method is not None and doc.get("method")!=expected_method:issues.append(_issue("method","does not match method being evaluated"))
    duration=doc.get("duration_sec")
    if duration is not None and (not _finite(duration) or float(duration)<0):issues.append(_issue("duration_sec","must be null or a finite nonnegative number"))
    valid_duration=float(duration) if _finite(duration) and float(duration)>=0 else None
    segs=doc.get("segments")
    if not isinstance(segs,list):return issues+[_issue("segments","must be an array")]
    if require_human_gold:
        if doc.get("review_status")!="reviewed":issues.append(_issue("review_status","human gold must have review_status='reviewed'"))
        if not isinstance(doc.get("reviewer"),str) or not doc["reviewer"].strip():issues.append(_issue("reviewer","human gold requires a nonempty reviewer"))
        stamp=doc.get("reviewed_at")
        if not isinstance(stamp,str) or not stamp.strip():issues.append(_issue("reviewed_at","human gold requires reviewed_at"))
        else:
            try:datetime.fromisoformat(stamp.replace("Z","+00:00"))
            except ValueError:issues.append(_issue("reviewed_at","must be ISO-8601 timestamp"))
        sources=doc.get("review_sources")
        if not isinstance(sources,list) or not sources:issues.append(_issue("review_sources","human gold requires nonempty review_sources"))
        else:
            for i,s in enumerate(sources):
                if not isinstance(s,dict):issues.append(_issue(f"review_sources[{i}]","must be an object"));continue
                for f in ("source_video","source_audio"):
                    if not isinstance(s.get(f),str) or not s[f].strip():issues.append(_issue(f"review_sources[{i}].{f}","must be a nonempty string"))
    last_start=last_end=None
    for i,s in enumerate(segs):
        x=f"segments[{i}]"
        if not isinstance(s,dict):issues.append(_issue(x,"must be an object"));continue
        a,b=s.get("article_start_sec"),s.get("article_end_sec")
        if not _finite(a) or float(a)<0:issues.append(_issue(x+".article_start_sec","must be a finite nonnegative number"))
        if not _finite(b) or float(b)<0:issues.append(_issue(x+".article_end_sec","must be a finite nonnegative number"))
        if _finite(a) and _finite(b):
            if float(b)<=float(a):issues.append(_issue(x,"article_end_sec must be greater than article_start_sec"))
            if valid_duration is not None and float(b)>valid_duration:issues.append(_issue(x+".article_end_sec","must not exceed document duration_sec"))
            if last_start is not None and float(a)<last_start:issues.append(_issue(x,"segments are not ordered by start time","warning"))
            if last_end is not None and float(a)<last_end:issues.append(_issue(x,"overlaps previous segment","warning"))
            last_start,last_end=float(a),float(b)
        for f in ("anchor_intro_end_sec","reporter_start_sec","reporter_end_sec"):
            v=s.get(f)
            if v is not None and (not _finite(v) or float(v)<0):issues.append(_issue(x+"."+f,"must be null or a finite nonnegative number"))
            elif v is not None and _finite(a) and _finite(b) and not (float(a)<=float(v)<=float(b)):issues.append(_issue(x+"."+f,"must lie within its parent article range"))
        rs,re=s.get("reporter_start_sec"),s.get("reporter_end_sec")
        if _finite(rs) and _finite(re) and float(re)<float(rs):issues.append(_issue(x,"reporter_end_sec cannot precede reporter_start_sec"))
        if not isinstance(s.get("type"),str) or not s["type"].strip():issues.append(_issue(x+".type","must be a nonempty string"))
        elif s["type"] not in SCORED_TYPES|EXCLUDED_TYPES:
            issues.append(_issue(x+".type","reviewed human gold must classify unknown segment types" if require_human_gold else "unknown prediction remains an article candidate for scoring","error" if require_human_gold else "warning"))
    return issues

def _hungarian_max(w):
    rows=len(w);cols=len(w[0]) if w else 0;n=max(rows,cols)
    if not n:return []
    hi=max((z for r in w for z in r),default=0.0); c=[[hi-(w[i][j] if i<rows and j<cols else 0) for j in range(n)] for i in range(n)]
    u=v=[0.0]*(n+1);u=[0.0]*(n+1);v=[0.0]*(n+1);p=way=[0]*(n+1);p=[0]*(n+1);way=[0]*(n+1)
    for i in range(1,n+1):
        p[0]=i;j0=0;minv=[float("inf")]*(n+1);used=[False]*(n+1)
        while True:
            used[j0]=True;i0=p[j0];delta=float("inf");j1=0
            for j in range(1,n+1):
                if not used[j]:
                    cur=c[i0-1][j-1]-u[i0]-v[j]
                    if cur<minv[j]:minv[j]=cur;way[j]=j0
                    if minv[j]<delta:delta=minv[j];j1=j
            for j in range(n+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                else:minv[j]-=delta
            j0=j1
            if p[j0]==0:break
        while True:
            j1=way[j0];p[j0]=p[j1];j0=j1
            if j0==0:break
    return [(p[j]-1,j-1) for j in range(1,n+1) if p[j] and p[j]-1<rows and j-1<cols]
def _iou(a,b):
    left=max(float(a["article_start_sec"]),float(b["article_start_sec"]));right=min(float(a["article_end_sec"]),float(b["article_end_sec"]))
    union=max(float(a["article_end_sec"]),float(b["article_end_sec"]))-min(float(a["article_start_sec"]),float(b["article_start_sec"]))
    return max(0,right-left)/union if union else 0.0
def _case(i,s):return {"index":i,"start_sec":s["article_start_sec"],"end_sec":s["article_end_sec"],"title":s.get("title"),"type":s.get("type")}
def _boundary(pred,gold,field,tol):
    w=[[(1000+tol-abs(float(p[field])-float(g[field]))) if abs(float(p[field])-float(g[field]))<=tol else 0 for g in gold] for p in pred]
    pairs=[(i,j) for i,j in _hungarian_max(w) if w[i][j]>0]
    return _prf(len(pairs),len(pred),len(gold))|{"pairs":pairs}
def _scored(doc,include_unknown=False):
    allowed=SCORED_TYPES|({"unknown"} if include_unknown else set())
    return [s for s in doc["segments"] if s.get("type") in allowed]

def evaluate_method(prediction,gold):
    # Unknown predictions are retained as article candidates so they cannot evade false-positive accounting.
    pred,truth=_scored(prediction,include_unknown=True),_scored(gold);weights=[[_iou(p,g) for g in truth] for p in pred]
    raw=[(i,j,weights[i][j]) for i,j in _hungarian_max(weights) if weights[i][j]>EPS];pairs=[x for x in raw if x[2]>=.5]
    pi={i for i,_,_ in pairs};gi={j for _,j,_ in pairs}
    errs={f:[abs(float(pred[i][f])-float(truth[j][f])) for i,j,_ in pairs] for f in ("article_start_sec","article_end_sec")}
    transitions={}
    pair_by_gold={j:i for i,j,_ in pairs}
    for f in ("anchor_intro_end_sec","reporter_start_sec"):
        known_gold=[j for j,g in enumerate(truth) if g.get(f) is not None]
        detected=[];missed_no_interval=[];missed_prediction_unknown=[]
        for j in known_gold:
            i=pair_by_gold.get(j)
            if i is None:missed_no_interval.append(j)
            elif pred[i].get(f) is None:missed_prediction_unknown.append(j)
            else:detected.append((i,j,abs(float(pred[i][f])-float(truth[j][f]))))
        e=[q for _,_,q in detected]
        transitions[f]={"gold_known":len(known_gold),"gold_unknown_unscored":len(truth)-len(known_gold),"prediction_known_on_matched_gold":len(detected),"missed_no_interval_match":len(missed_no_interval),"missed_prediction_unknown":len(missed_prediction_unknown),"missed_gold_indices":missed_no_interval+missed_prediction_unknown,"mae_sec":statistics.fmean(e) if e else None,"median_sec":statistics.median(e) if e else None,"p95_sec":_pct(e,.95),"recall_by_tolerance_sec":{str(t):_ratio(sum(q<=t for _,_,q in detected),len(known_gold)) for t in (1,2,5)}}
    over=lambda i,j:weights[i][j]>=.1
    return {"status":"evaluated","scored_types":sorted(SCORED_TYPES),"prediction_candidate_types":sorted(SCORED_TYPES|{"unknown"}),"excluded_types":sorted(EXCLUDED_TYPES),"counts":{"prediction_scored_segments":len(pred),"gold_scored_segments":len(truth)},"interval_iou_0_5":_prf(len(pairs),len(pred),len(truth))|{"matches":[{"prediction_index":i,"gold_index":j,"iou":q} for i,j,q in pairs]},"boundary_metrics":{str(t):{"start":_boundary(pred,truth,"article_start_sec",t),"end":_boundary(pred,truth,"article_end_sec",t)} for t in (1,2,5)},"matched_boundary_errors_sec":{"start":{"mae":statistics.fmean(errs["article_start_sec"]) if errs["article_start_sec"] else None,"median":statistics.median(errs["article_start_sec"]) if errs["article_start_sec"] else None,"p95":_pct(errs["article_start_sec"],.95)},"end":{"mae":statistics.fmean(errs["article_end_sec"]) if errs["article_end_sec"] else None,"median":statistics.median(errs["article_end_sec"]) if errs["article_end_sec"] else None,"p95":_pct(errs["article_end_sec"],.95)}},"transition_errors_sec":transitions,"candidate_cases":{"missed":[_case(j,truth[j]) for j in range(len(truth)) if j not in gi],"spurious":[_case(i,pred[i]) for i in range(len(pred)) if i not in pi],"split":[{"gold":_case(j,truth[j]),"predictions":[_case(i,pred[i]) for i in range(len(pred)) if over(i,j)]} for j in range(len(truth)) if sum(over(i,j) for i in range(len(pred)))>=2],"merge":[{"prediction":_case(i,pred[i]),"gold":[_case(j,truth[j]) for j in range(len(truth)) if over(i,j)]} for i in range(len(pred)) if sum(over(i,j) for j in range(len(truth)))>=2]}}
def _load(p):
    with p.open(encoding="utf-8") as h:return json.load(h)
def _source_identity_issues(doc,asset):
    if not isinstance(doc,dict):return [_issue("$","document must be an object for source identity binding")]
    if not isinstance(asset,dict):return [_issue("assets","asset metadata must be an object")]
    issues=[];expected_sha=asset.get("source_sha256");expected_duration=asset.get("duration_sec")
    if not isinstance(expected_sha,str) or not expected_sha:issues.append(_issue("assets.source_sha256","asset metadata lacks source_sha256"))
    if not _finite(expected_duration) or float(expected_duration)<0:issues.append(_issue("assets.duration_sec","asset metadata lacks finite duration_sec"))
    if asset.get("asset_id")!=doc.get("asset_id"):issues.append(_issue("asset_id","does not match asset metadata"))
    actual_sha=doc.get("source_sha256")
    if not isinstance(actual_sha,str) or not actual_sha:issues.append(_issue("source_sha256","missing; required when asset metadata exists"))
    elif isinstance(expected_sha,str) and expected_sha and actual_sha!=expected_sha:issues.append(_issue("source_sha256","does not match asset metadata"))
    actual_duration=doc.get("duration_sec")
    if not _finite(actual_duration) or float(actual_duration)<0:issues.append(_issue("duration_sec","missing or non-finite; required when asset metadata exists"))
    elif _finite(expected_duration) and abs(float(actual_duration)-float(expected_duration))>0.001:issues.append(_issue("duration_sec","does not match asset metadata"))
    return issues
def evaluate_run(run_dir:Path,asset_id:str,methods=METHODS):
    run_dir=Path(run_dir);out={"asset_id":asset_id,"run_dir":str(run_dir),"evaluated_at":datetime.now(timezone.utc).isoformat(),"methods":{},"source_identity_verified":False};gp=run_dir/"review"/f"gold_{asset_id}.json"
    if not gp.is_file():return out|{"status":"blocked_human_gold","reason":"reviewed human gold file is missing"}
    try:gold=_load(gp)
    except (OSError,json.JSONDecodeError) as e:return out|{"status":"blocked_human_gold","reason":f"cannot read human gold: {e}"}
    asset_file=run_dir/"assets"/asset_id/"asset.json";asset=None
    if asset_file.is_file():
        try:asset=_load(asset_file)
        except (OSError,json.JSONDecodeError) as e:return out|{"status":"blocked_human_gold","reason":f"cannot read asset metadata: {e}"}
    issues=validate_document(gold,asset_id,require_human_gold=True)
    if asset is not None:issues+=_source_identity_issues(gold,asset)
    errors=[x for x in issues if x["level"]=="error"]
    if errors:return out|{"status":"blocked_human_gold","reason":"human gold is provisional, invalid, or fails source identity binding","gold_validation":issues}
    out|={"status":"evaluated","source_identity_verified":asset is not None,"gold_validation_warnings":[x for x in issues if x["level"]=="warning"]}
    for m in methods:
        pp=run_dir/"predictions"/m/f"{asset_id}.json"
        if not pp.is_file():out["methods"][m]={"status":"blocked_prediction","reason":"prediction file is missing"};continue
        try:pred=_load(pp)
        except (OSError,json.JSONDecodeError) as e:out["methods"][m]={"status":"blocked_prediction","reason":f"cannot read prediction: {e}"};continue
        issues=validate_document(pred,asset_id,m)
        if asset is not None:issues+=_source_identity_issues(pred,asset)
        errors=[x for x in issues if x["level"]=="error"]
        out["methods"][m]=({"status":"invalid_prediction","source_identity_verified":False,"validation":issues} if errors else evaluate_method(pred,gold)|{"source_identity_verified":asset is not None,"validation_warnings":[x for x in issues if x["level"]=="warning"]})
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--run-dir",type=Path,default=Path(__file__).resolve().parent/"runs"/"baseline_20261103");p.add_argument("--asset-id",required=True);p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS));a=p.parse_args();r=evaluate_run(a.run_dir,a.asset_id,tuple(a.methods));dest=a.run_dir/"evaluation"/f"{a.asset_id}.json";dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8");print(dest)
if __name__=="__main__":main()
