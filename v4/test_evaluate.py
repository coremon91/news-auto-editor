import json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from evaluate_baseline import evaluate_run,validate_document
ASSET="l8kl_k2YpoY"
def seg(a,b,**x):return {"article_start_sec":a,"article_end_sec":b,"anchor_intro_end_sec":None,"reporter_start_sec":None,"reporter_end_sec":None,"title":"x","type":"news_item"}|x
def gold(s):return {"asset_id":ASSET,"review_status":"reviewed","reviewer":"human","reviewed_at":"2026-11-03T00:00:00Z","review_sources":[{"source_video":"video","source_audio":"audio"}],"segments":s}
def put(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj),encoding="utf-8")
class Tests(unittest.TestCase):
 def test_no_gold_gate(self):
  with tempfile.TemporaryDirectory() as d:r=evaluate_run(Path(d),ASSET)
  self.assertEqual(r["status"],"blocked_human_gold");self.assertNotIn("interval_iou_0_5",json.dumps(r))
 def test_provisional_gold_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);x=gold([seg(0,10)]);x["review_status"]="provisional";put(r/"review"/f"gold_{ASSET}.json",x);result=evaluate_run(r,ASSET)
  self.assertEqual(result["status"],"blocked_human_gold")
 def test_schema_allows_unreviewed_but_human_gold_rejects_it(self):
  schema=json.loads((Path(__file__).parent/"labels.schema.json").read_text(encoding="utf-8"));self.assertIn("unreviewed",schema["properties"]["review_status"]["enum"]);self.assertIn("unreviewed",schema["properties"]["segments"]["items"]["properties"]["review_status"]["enum"])
  x=gold([seg(0,10,review_status="unreviewed")]);x["review_status"]="unreviewed";issues=validate_document(x,ASSET,require_human_gold=True)
  self.assertTrue(any(i["path"]=="review_status" and i["level"]=="error" for i in issues))
 def test_matching_no_double_count(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"review"/f"gold_{ASSET}.json",gold([seg(0,10),seg(10,20)]));put(r/"predictions"/"A"/f"{ASSET}.json",{"asset_id":ASSET,"method":"A","segments":[seg(0,20)]});x=evaluate_run(r,ASSET,("A",))["methods"]["A"]
  self.assertEqual(x["interval_iou_0_5"]["matched"],1);self.assertEqual(x["interval_iou_0_5"]["gold"],2);self.assertEqual(len(x["candidate_cases"]["merge"]),1);self.assertFalse(evaluate_run(r,ASSET,("A",))["source_identity_verified"])
 def test_nonfinite_and_reversed_invalid(self):
  issues=validate_document({"asset_id":ASSET,"method":"A","segments":[seg(float("nan"),2),seg(8,7)]})
  self.assertTrue(any("finite" in x["message"] for x in issues));self.assertTrue(any("greater" in x["message"] for x in issues))
 def test_extra_prediction_and_unknown_transition(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"review"/f"gold_{ASSET}.json",gold([seg(0,10,anchor_intro_end_sec=2)]));put(r/"predictions"/"A"/f"{ASSET}.json",{"asset_id":ASSET,"method":"A","segments":[seg(0,10),seg(20,30)]});x=evaluate_run(r,ASSET,("A",))["methods"]["A"]
  t=x["transition_errors_sec"]["anchor_intro_end_sec"];self.assertEqual(len(x["candidate_cases"]["spurious"]),1);self.assertIsNone(t["mae_sec"]);self.assertEqual(t["missed_prediction_unknown"],1);self.assertEqual(t["recall_by_tolerance_sec"]["1"],0.0)
 def test_zero_matches_with_gold_has_zero_f1(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"review"/f"gold_{ASSET}.json",gold([seg(0,10)]));put(r/"predictions"/"A"/f"{ASSET}.json",{"asset_id":ASSET,"method":"A","segments":[]});x=evaluate_run(r,ASSET,("A",))["methods"]["A"]["interval_iou_0_5"]
  self.assertIsNone(x["precision"]);self.assertEqual(x["recall"],0.0);self.assertEqual(x["f1"],0.0)
 def test_duration_and_transition_parent_range_validation(self):
  doc={"asset_id":ASSET,"method":"A","duration_sec":10,"segments":[seg(1,11,anchor_intro_end_sec=0,reporter_start_sec=12)]}
  messages=[x["message"] for x in validate_document(doc)]
  self.assertTrue(any("duration_sec" in x for x in messages));self.assertEqual(sum("parent article range" in x for x in messages),2)
 def test_transition_recall_covers_all_known_gold(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"review"/f"gold_{ASSET}.json",gold([seg(0,10,anchor_intro_end_sec=2),seg(20,30,anchor_intro_end_sec=22),seg(40,50)]));put(r/"predictions"/"A"/f"{ASSET}.json",{"asset_id":ASSET,"method":"A","segments":[seg(0,10,anchor_intro_end_sec=2)]});t=evaluate_run(r,ASSET,("A",))["methods"]["A"]["transition_errors_sec"]["anchor_intro_end_sec"]
  self.assertEqual(t["gold_known"],2);self.assertEqual(t["gold_unknown_unscored"],1);self.assertEqual(t["missed_no_interval_match"],1);self.assertEqual(t["recall_by_tolerance_sec"]["1"],0.5)
 def test_spurious_unknown_prediction_reduces_precision(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"review"/f"gold_{ASSET}.json",gold([seg(0,10)]));put(r/"predictions"/"A"/f"{ASSET}.json",{"asset_id":ASSET,"method":"A","segments":[seg(0,10),seg(20,30,type="unknown")]});x=evaluate_run(r,ASSET,("A",))["methods"]["A"]
  self.assertEqual(x["interval_iou_0_5"]["matched"],1);self.assertEqual(x["interval_iou_0_5"]["predicted"],2);self.assertEqual(x["interval_iou_0_5"]["precision"],0.5);self.assertEqual(x["candidate_cases"]["spurious"][0]["type"],"unknown");self.assertTrue(x["validation_warnings"])
 def test_reviewed_gold_unknown_requires_classification(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"review"/f"gold_{ASSET}.json",gold([seg(0,10,type="unknown")]))
   x=evaluate_run(r,ASSET)
  self.assertEqual(x["status"],"blocked_human_gold")
 def test_asset_metadata_binds_gold_and_prediction_identity(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"assets"/ASSET/"asset.json",{"asset_id":ASSET,"source_sha256":"source-sha","duration_sec":40});g=gold([seg(0,10)]);g.update(source_sha256="source-sha",duration_sec=40);p={"asset_id":ASSET,"method":"A","source_sha256":"source-sha","duration_sec":40,"segments":[seg(0,10)]};put(r/"review"/f"gold_{ASSET}.json",g);put(r/"predictions"/"A"/f"{ASSET}.json",p);x=evaluate_run(r,ASSET,("A",))
  self.assertTrue(x["source_identity_verified"]);self.assertTrue(x["methods"]["A"]["source_identity_verified"])
 def test_asset_metadata_blocks_mismatched_gold_and_prediction(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"assets"/ASSET/"asset.json",{"asset_id":ASSET,"source_sha256":"source-sha","duration_sec":40});g=gold([seg(0,10)]);g.update(source_sha256="wrong",duration_sec=40);put(r/"review"/f"gold_{ASSET}.json",g);blocked=evaluate_run(r,ASSET,("A",))
   g.update(source_sha256="source-sha");p={"asset_id":ASSET,"method":"A","source_sha256":"wrong","duration_sec":40,"segments":[seg(0,10)]};put(r/"review"/f"gold_{ASSET}.json",g);put(r/"predictions"/"A"/f"{ASSET}.json",p);invalid=evaluate_run(r,ASSET,("A",))
  self.assertEqual(blocked["status"],"blocked_human_gold");self.assertFalse(blocked["source_identity_verified"]);self.assertEqual(invalid["methods"]["A"]["status"],"invalid_prediction")
 def test_asset_metadata_blocks_missing_gold_sha_and_duration_mismatch(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"assets"/ASSET/"asset.json",{"asset_id":ASSET,"source_sha256":"source-sha","duration_sec":40});g=gold([seg(0,10)]);put(r/"review"/f"gold_{ASSET}.json",g);missing=evaluate_run(r,ASSET,("A",))
   g.update(source_sha256="source-sha",duration_sec=40);p={"asset_id":ASSET,"method":"A","source_sha256":"source-sha","duration_sec":39,"segments":[seg(0,10)]};put(r/"review"/f"gold_{ASSET}.json",g);put(r/"predictions"/"A"/f"{ASSET}.json",p);mismatch=evaluate_run(r,ASSET,("A",))
  self.assertEqual(missing["status"],"blocked_human_gold");self.assertEqual(mismatch["methods"]["A"]["status"],"invalid_prediction");self.assertTrue(any(x["path"]=="duration_sec" for x in mismatch["methods"]["A"]["validation"]))
 def test_excluded_types_not_scored(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);put(r/"review"/f"gold_{ASSET}.json",gold([seg(0,5,type="cold_open"),seg(5,10)]));put(r/"predictions"/"A"/f"{ASSET}.json",{"asset_id":ASSET,"method":"A","segments":[seg(5,10)]});x=evaluate_run(r,ASSET,("A",))["methods"]["A"]
  self.assertEqual(x["interval_iou_0_5"]["f1"],1.0)
if __name__=="__main__":unittest.main()
