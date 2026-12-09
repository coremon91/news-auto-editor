"""자체 검색 DB 테스트. 실제 LLM 대신 목 태거를 쓴다.

실행: python -m pytest v4/test_search_db.py  (또는 python v4/test_search_db.py)
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import search_db  # noqa: E402
from search_db import ArticleIn, BroadcastIn, SearchDB, broadcast_from_record  # noqa: E402
from search_tagger import (  # noqa: E402
    ArticleText,
    OpenAICompatibleTagger,
    TagResult,
    build_prompt,
    parse_tag_response,
)
from search_text import SimpleAnalyzer, compact, hangul_bigrams  # noqa: E402

try:
    from search_text import KiwiAnalyzer

    KiwiAnalyzer()
    HAVE_KIWI = True
except Exception:  # noqa: BLE001
    HAVE_KIWI = False

RECORD = Path(__file__).parent / "records" / "2026-10-28"


class MockTagger:
    """제목에 든 단어로 정해진 태그를 돌려주는 목."""

    name = "mock/1"

    def __init__(self, table: dict[str, TagResult], fail_on: str | None = None) -> None:
        self.table = table
        self.fail_on = fail_on
        self.calls: list[ArticleText] = []

    def tag(self, article: ArticleText) -> TagResult:
        self.calls.append(article)
        if self.fail_on and self.fail_on in article.title:
            raise RuntimeError("model down")
        for key, result in self.table.items():
            if key in article.title:
                return result
        return TagResult(categories=["기타"])


TAGS = {
    "화재": TagResult(
        categories=["사건사고"], places=["광산구"], keywords=["화재", "공장"],
        summary="광산구 공장에서 불이 나 1명이 다쳤다.",
    ),
    "예산": TagResult(
        categories=["정치", "경제"], people=["강기정"], titles=["광주시장"], places=["광주"],
        keywords=["예산", "무상급식"], summary="광주시장이 무상급식 예산을 두고 의회와 맞섰다.",
    ),
    "비": TagResult(categories=["날씨"], places=["전남"], keywords=["호우"], summary="전남에 비."),
    "교통사고": TagResult(categories=["사건사고", "교통"], places=["북구"], keywords=["교통사고"]),
}


def broadcast(video_id: str, date: str, split: str, articles: list[tuple[str, str]]) -> BroadcastIn:
    arts = [
        ArticleIn(
            article_id=f"article_{i:02d}", title=t, transcript=tr, start_sec=i * 100.0,
            end_sec=i * 100.0 + 90, anchor="female" if i % 2 else "male",
            clip_path=f"D:/clips/{video_id}/article_{i:02d}.mp4", review_status="reviewed",
        )
        for i, (t, tr) in enumerate(articles, 1)
    ]
    return BroadcastIn(
        video_id=video_id, url=f"https://www.youtube.com/watch?v={video_id}",
        broadcast_date=date, title=f"KBC 뉴스 {date}", split=split, articles=arts,
    )


def sample_db(path: str, analyzer=None) -> SearchDB:
    db = SearchDB(path, analyzer or SimpleAnalyzer())
    db.upsert_broadcast(broadcast("vidTRAIN", "2026-10-20", "train", [
        ("광산구 공장 화재", "오늘 새벽 광산구의 한 공장에서 불이 나 직원 1명이 다쳤습니다."),
        ("무상급식 예산 갈등", "강기정 광주시장은 무상급식 예산을 두고 시의회와 대립하고 있습니다."),
        ("내일 전남 많은 비", "내일 전남 지역에 많은 비가 내리겠습니다."),
    ]))
    db.upsert_broadcast(broadcast("vidEVAL", "2026-10-28", "eval", [
        ("북구 교통사고", "북구 교차로에서 차량 두 대가 부딪혔습니다."),
        ("내년도 시 살림 발표", "광주시장이 내년도 예산안을 발표했습니다."),
    ]))
    r = db.tag_articles(MockTagger(TAGS))
    assert r == {"tagged": 5, "failed": []}, r
    return db


class TextTests(unittest.TestCase):
    def test_compact_and_bigrams(self):
        self.assertEqual(compact("사건 사고"), "사건사고")
        self.assertEqual(compact(" 광주 시장! "), "광주시장")
        self.assertEqual(hangul_bigrams("광주시장"), ["광주", "주시", "시장"])

    def test_simple_analyzer_strips_particles(self):
        toks = SimpleAnalyzer().morphs("광주시장은 예산을 발표했다")
        self.assertIn("광주시장", toks)
        self.assertIn("예산", toks)


class TaggerTests(unittest.TestCase):
    def test_parse_handles_think_and_fence(self):
        text = (
            "<think>음... 사건사고 같다</think>\n```json\n"
            '{"categories": ["사건 사고", "우주"], "people": ["홍길동", "홍길동"],'
            ' "titles": "광주시장", "places": ["광주"], "keywords": [1, "화재"], "summary": " 요약 "}\n```'
        )
        r = parse_tag_response(text)
        self.assertEqual(r.categories, ["사건사고"])  # 목록 밖 '우주' 제거, 공백 정규화
        self.assertEqual(r.people, ["홍길동"])
        self.assertEqual(r.titles, ["광주시장"])
        self.assertEqual(r.keywords, ["화재"])
        self.assertEqual(r.summary, "요약")

    def test_parse_unknown_categories_fall_back(self):
        self.assertEqual(parse_tag_response('{"categories": ["없는분류"]}').categories, ["기타"])
        with self.assertRaises(ValueError):
            parse_tag_response("모르겠습니다")

    def test_openai_compatible_tagger_uses_complete(self):
        t = OpenAICompatibleTagger("qwen3:14b")
        seen = {}

        def fake_complete(prompt):
            seen["prompt"] = prompt
            return '{"categories": ["날씨"], "summary": "비"}'

        t.complete = fake_complete
        r = t.tag(ArticleText("전남 비", "많은 비가 오겠습니다", "2026-10-28"))
        self.assertEqual(r.categories, ["날씨"])
        self.assertIn("많은 비가", seen["prompt"])
        self.assertIn("사건사고", seen["prompt"])
        self.assertEqual(t.name, "openai-compatible:qwen3:14b")

    def test_prompt_truncates_long_transcript(self):
        p = build_prompt(ArticleText("t", "가" * 10000), max_chars=100)
        self.assertLess(p.count("가"), 150)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "s.sqlite")
        self.db = sample_db(self.path)

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def titles(self, hits):
        return [h.title for h in hits]

    def test_category_query_not_in_text(self):
        # "사건 사고"는 어느 본문에도 없지만 분류 태그로 찾힌다.
        hits = self.db.search("사건 사고")
        self.assertEqual(set(self.titles(hits)), {"광산구 공장 화재", "북구 교통사고"})
        self.assertTrue(any("category:사건사고" in m for m in hits[0].matched))

    def test_title_keyword(self):
        hits = self.db.search("광주시장")
        self.assertEqual(self.titles(hits)[0], "무상급식 예산 갈등")  # 태그 + 본문 일치가 위
        self.assertIn("내년도 시 살림 발표", self.titles(hits))  # 본문만 일치

    def test_spaced_title_matches_via_bigrams(self):
        hits = self.db.search("광주 시장")
        self.assertIn("무상급식 예산 갈등", self.titles(hits))

    def test_multi_term_is_and(self):
        hits = self.db.search("사건사고 광산구")
        self.assertEqual(self.titles(hits), ["광산구 공장 화재"])
        self.assertEqual(self.db.search("날씨 광주시장"), [])

    def test_text_with_particles(self):
        self.assertEqual(self.titles(self.db.search("교차로")), ["북구 교통사고"])
        self.assertEqual(self.titles(self.db.search("시의회")), ["무상급식 예산 갈등"])

    def test_for_training_excludes_eval_broadcasts(self):
        self.assertEqual(len(self.db.search("사건 사고")), 2)
        hits = self.db.search("사건 사고", for_training=True)
        self.assertEqual(self.titles(hits), ["광산구 공장 화재"])
        self.assertTrue(all(h.split != "eval" for h in self.db.search("예산", for_training=True)))

    def test_leakage_filters(self):
        self.assertEqual(self.db.search("예산", exclude_video_ids=["vidTRAIN", "vidEVAL"]), [])
        hits = self.db.search("예산", exclude_dates=["2026-10-28"])
        self.assertEqual({h.video_id for h in hits}, {"vidTRAIN"})
        hits = self.db.search("예산", date_from="2026-10-25")
        self.assertEqual({h.video_id for h in hits}, {"vidEVAL"})

    def test_category_and_anchor_filters(self):
        hits = self.db.search("광주시장", category="경제")
        self.assertEqual(self.titles(hits), ["무상급식 예산 갈등"])
        hits = self.db.search("예산", anchor="male")
        self.assertTrue(hits and all(h.anchor == "male" for h in hits))
        self.assertEqual(self.db.search("예산", anchor="female"), [])

    def test_hit_carries_metadata(self):
        h = self.db.search("화재")[0]
        self.assertEqual(h.video_id, "vidTRAIN")
        self.assertEqual(h.broadcast_date, "2026-10-20")
        self.assertEqual(h.broadcast_title, "KBC 뉴스 2026-10-20")
        self.assertEqual((h.start_sec, h.end_sec), (100.0, 190.0))
        self.assertEqual(h.summary, "광산구 공장에서 불이 나 1명이 다쳤다.")
        self.assertEqual(h.clip_path, "D:/clips/vidTRAIN/article_01.mp4")
        self.assertEqual(h.link, "https://www.youtube.com/watch?v=vidTRAIN&t=100s")
        self.assertEqual(h.tags["category"], ["사건사고"])
        text = search_db.format_hit(1, h)
        for s in ("[사건사고]", "2026-10-20", "00:01:40–00:03:10", "요약:", "클립:", "여성 앵커"):
            self.assertIn(s, text)

    def test_reingest_unchanged_keeps_tags_changed_clears(self):
        b = broadcast("vidTRAIN", "2026-10-20", "train", [
            ("광산구 공장 화재", "오늘 새벽 광산구의 한 공장에서 불이 나 직원 1명이 다쳤습니다."),
            ("무상급식 예산 갈등", "바뀐 전사문입니다."),
        ])
        stats = self.db.upsert_broadcast(b)
        self.assertEqual(stats, {"inserted": 0, "updated": 1, "unchanged": 1, "removed": 1})
        self.assertEqual(self.db.untagged(), ["vidTRAIN:article_02"])
        self.assertEqual(self.titles(self.db.search("사건 사고", for_training=True)), ["광산구 공장 화재"])
        self.assertEqual(self.db.search("호우"), [])  # 삭제된 기사는 색인에서도 빠진다

    def test_tagging_failure_is_isolated(self):
        self.db.upsert_broadcast(broadcast("vidNEW", "2026-11-01", "train", [
            ("고장 기사", "x"), ("정상 화재", "y"),
        ]))
        r = self.db.tag_articles(MockTagger(TAGS, fail_on="고장"))
        self.assertEqual(r["tagged"], 1)
        self.assertEqual(r["failed"][0]["uid"], "vidNEW:article_01")
        self.assertEqual(self.db.untagged(), ["vidNEW:article_01"])

    def test_set_split_and_stats(self):
        self.db.set_split("vidTRAIN", "eval")
        self.assertEqual(self.db.search("화재", for_training=True), [])
        s = self.db.stats()
        self.assertEqual((s["broadcasts"], s["articles"], s["tagged_articles"]), (2, 5, 5))
        with self.assertRaises(KeyError):
            self.db.set_split("nope", "eval")

    def test_validation(self):
        bad = broadcast("v", "2026-01-01", "train", [("a", "b")])
        bad.articles[0].end_sec = bad.articles[0].start_sec
        with self.assertRaises(ValueError):
            self.db.upsert_broadcast(bad)
        bad = broadcast("v", "2026-01-01", "train", [("a", "b")])
        bad.articles[0].anchor = "unknown"
        with self.assertRaises(ValueError):
            self.db.upsert_broadcast(bad)

    def test_query_syntax_is_safe(self):
        for q in ('"', "a OR b", "NEAR(", "*", "화재 AND", "   "):
            self.db.search(q)  # FTS5 문법 오류가 나면 안 된다

    def test_analyzer_change_triggers_reindex(self):
        self.db.close()

        class Other(SimpleAnalyzer):
            name = "other/1"

        db2 = SearchDB(self.path, Other())
        self.assertEqual(db2.stats()["analyzer"], "other/1")
        self.assertTrue(db2.search("화재"))
        db2.close()
        self.db = SearchDB(self.path, SimpleAnalyzer())


@unittest.skipUnless(HAVE_KIWI, "kiwipiepy not installed")
class KiwiSearchTests(unittest.TestCase):
    def test_kiwi_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            db = sample_db(str(Path(d) / "k.sqlite"), KiwiAnalyzer())
            self.assertEqual(db.stats()["analyzer"], "kiwi/1")
            self.assertEqual(
                {h.title for h in db.search("사건 사고")}, {"광산구 공장 화재", "북구 교통사고"}
            )
            self.assertIn("무상급식 예산 갈등", [h.title for h in db.search("광주시장")])
            self.assertEqual([h.title for h in db.search("교차로")], ["북구 교통사고"])
            db.close()


@unittest.skipUnless((RECORD / "final" / "manifest.json").exists(), "record missing")
class RecordIngestTests(unittest.TestCase):
    def test_reviewed_record_ingest(self):
        b = broadcast_from_record(RECORD, title="KBC 뉴스", split="dev")
        self.assertEqual(b.video_id, "l8kl_k2YpoY")
        self.assertEqual(b.broadcast_date, "2026-10-28")
        self.assertEqual(b.url, "https://www.youtube.com/watch?v=l8kl_k2YpoY")
        self.assertEqual(len(b.articles), 15)
        a = b.articles[0]
        self.assertEqual(a.article_id, "article_01")
        self.assertAlmostEqual(a.start_sec, 59.226)
        self.assertIn("2호선", a.transcript)
        self.assertTrue(a.clip_path.endswith("article_01.mp4"))
        with tempfile.TemporaryDirectory() as d:
            with SearchDB(str(Path(d) / "r.sqlite"), SimpleAnalyzer()) as db:
                db.upsert_broadcast(b)
                hits = db.search("도시철도")
                self.assertEqual(hits[0].article_id, "article_01")
                # 평가용으로 지정하면 학습 검색에서 빠진다
                db.set_split("l8kl_k2YpoY", "eval")
                self.assertEqual(db.search("도시철도", for_training=True), [])

    def test_anchor_csv_and_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = Path(d) / "anchors.csv"
            csv_path.write_text("article_id,anchor\narticle_01,female\narticle_02,male\n", encoding="utf-8")
            b = broadcast_from_record(RECORD, anchors=search_db.load_anchor_csv(csv_path))
            self.assertEqual([a.anchor for a in b.articles[:3]], ["female", "male", None])
            doc = search_db.broadcast_to_json(b)
            self.assertEqual(search_db.broadcast_from_json(json.loads(json.dumps(doc))), b)


class CliTests(unittest.TestCase):
    def run_cli(self, *argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = search_db.main(list(argv))
        return code, buf.getvalue()

    def test_cli_ingest_and_search(self):
        with tempfile.TemporaryDirectory() as d:
            db_path = str(Path(d) / "c.sqlite")
            doc = search_db.broadcast_to_json(broadcast("vidCLI", "2026-11-02", "train", [
                ("남구 아파트 화재", "남구의 한 아파트에서 불이 났습니다."),
            ]))
            f = Path(d) / "in.json"
            f.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            base = ("--db", db_path, "--analyzer", "simple")
            self.assertEqual(self.run_cli(*base, "ingest-json", str(f))[0], 0)
            with SearchDB(db_path, SimpleAnalyzer()) as db:
                db.tag_articles(MockTagger(TAGS))
            code, out = self.run_cli(*base, "search", "사건", "사고")
            self.assertEqual(code, 0)
            self.assertIn("남구 아파트 화재", out)
            self.assertIn("vidCLI", out)
            code, out = self.run_cli(*base, "search", "화재", "--json", "--for-training")
            rows = json.loads(out)
            self.assertEqual(rows[0]["link"], "https://www.youtube.com/watch?v=vidCLI&t=100s")
            self.run_cli(*base, "set-split", "vidCLI", "eval")
            self.assertIn("검색 결과가 없습니다", self.run_cli(*base, "search", "화재", "--for-training")[1])
            self.assertIn('"articles": 1', self.run_cli(*base, "stats")[1])


if __name__ == "__main__":
    unittest.main()
