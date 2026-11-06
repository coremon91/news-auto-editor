"""Inspect and preserve a review submission; never promote it to independent gold automatically."""
import argparse,datetime,hashlib,json,shutil
from pathlib import Path
from evaluate_baseline import validate_document
ROOT=Path(__file__).resolve().parent; RUN=ROOT/'runs'/'baseline_20261103'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('file',type=Path);a=ap.parse_args();g=read(a.file)
    vid=g.get('asset_id');assert vid in ('l8kl_k2YpoY','a3MZn5k1evw','uVU5M3Y6IkY')
    seed=read(RUN/'predictions'/'C'/f'{vid}.json');asset=read(RUN/'assets'/vid/'asset.json')
    issues=validate_document(g,vid,require_human_gold=True)
    fields=('article_start_sec','article_end_sec','anchor_intro_end_sec','reporter_start_sec','reporter_end_sec','type','title')
    project=lambda rows:[{k:s.get(k) for k in fields} for s in rows]
    same=project(g.get('segments',[]))==project(seed['segments'])
    source_ok=g.get('source_sha256')==asset['source_sha256'] and g.get('duration_sec')==asset['duration_sec']
    dest=RUN/'review'/'received'/f'gold_{vid}_{sha(a.file)[:12]}.json';dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():shutil.copyfile(a.file,dest)
    assert sha(dest)==sha(a.file)
    result={'observed_at':datetime.datetime.now().astimezone().isoformat(),'asset_id':vid,
        'original_file':str(a.file),'preserved_copy':str(dest),'file_sha256':sha(dest),
        'declared_review_status':g.get('review_status'),'declared_reviewed_at':g.get('reviewed_at'),
        'reviewer_present':bool(str(g.get('reviewer','')).strip()),'source_identity_matches':source_ok,
        'schema_issues':issues,'segment_count':len(g.get('segments',[])),
        'core_fields_identical_to_C_seed':same,'automatically_promoted_to_gold':False,
        'independence':'not established by this automated inspection',
        'note':'The file is marked reviewed. Identical fields do not prove that no human review occurred, but they do not by themselves establish an independent reference. Preserve the submission without claiming independent accuracy.'}
    (RUN/'review_submission_receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
