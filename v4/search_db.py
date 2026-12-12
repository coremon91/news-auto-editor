"""자체 뉴스 검색 DB (계획 5단계).

처리한 방송·기사를 로컬 SQLite에 저장하고 키워드로 찾는다.

- broadcasts: 영상 ID·URL·방송일·제목·split(train/validation/eval ...)·원본 SHA
- articles:   기사별 시작·끝 초, 전사문, 담당 앵커(female/male), 클립 경로, 요약
- tags:       로컬 LLM이 붙인 분류 태그와 인물·직함·지명·기관·핵심어
- articles_fts: FTS5 전문 색인 (형태소 토큰 + 한글 2-gram)

검색은 검색어를 단어로 나눠 단어마다 "태그 일치 또는 본문 일치"를 요구하고(AND),
검색어 전체를 붙인 형태("사건 사고" -> "사건사고")가 태그와 같으면 그것만으로도 찾는다.
그래서 본문에 그대로 나오지 않는 분류어로도 기사가 나온다.

평가용 방송(split이 eval/test/held_out)은 `for_training=True`(CLI `--for-training`)일 때
결과에서 빠진다. 학습·과거 사례 검색은 반드시 이 옵션으로 부른다.

사용 예:
  python search_db.py --db news_search.sqlite ingest-record records/2026-10-28 --split dev
  python search_db.py --db news_search.sqlite tag --model qwen3:14b
  python search_db.py --db news_search.sqlite search "사건 사고"
  python search_db.py --db news_search.sqlite search "광주시장" --for-training --json
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sqlite3
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

sys.path.insert(0, str(Path(__file__).parent))
from search_tagger import ArticleText, OpenAICompatibleTagger, Tagger  # noqa: E402
from search_text import (  # noqa: E402
    Analyzer,
    compact,
    default_analyzer,
    fts_phrase,
    hangul_bigrams,
    join_tokens,
)

SCHEMA_VERSION = "kbc.search-db/1"
INGEST_SCHEMA = "kbc.search-ingest/1"
EVAL_SPLITS = frozenset({"eval", "test", "held_out", "heldout", "holdout"})
ANCHORS = frozenset({"female", "male"})

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS broadcasts(
  video_id TEXT PRIMARY KEY,
  url TEXT,
  broadcast_date TEXT,
  title TEXT,
  split TEXT NOT NULL DEFAULT 'unassigned',
  source_sha256 TEXT,
  duration_sec REAL,
  ingested_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS articles(
  uid TEXT PRIMARY KEY,
  video_id TEXT NOT NULL REFERENCES broadcasts(video_id) ON DELETE CASCADE,
  article_id TEXT NOT NULL,
  title TEXT,
  start_sec REAL NOT NULL,
  end_sec REAL NOT NULL,
  anchor TEXT CHECK(anchor IS NULL OR anchor IN ('female','male')),
  transcript TEXT NOT NULL DEFAULT '',
  clip_path TEXT,
  review_status TEXT,
  content_sha256 TEXT NOT NULL,
  summary TEXT,
  tagger TEXT,
  tagged_at TEXT,
  UNIQUE(video_id, article_id)
);
CREATE INDEX IF NOT EXISTS articles_video ON articles(video_id);
CREATE TABLE IF NOT EXISTS tags(
  uid TEXT NOT NULL REFERENCES articles(uid) ON DELETE CASCADE,
  kind TEXT NOT NULL,
  value TEXT NOT NULL,
  norm TEXT NOT NULL,
  PRIMARY KEY(uid, kind, norm)
);
CREATE INDEX IF NOT EXISTS tags_norm ON tags(norm);
CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(
  uid UNINDEXED, morph, gram, tokenize='unicode61 remove_diacritics 0'
);
"""


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# 데이터 모델


@dataclass
class ArticleIn:
    article_id: str
    start_sec: float
    end_sec: float
    title: str = ""
    transcript: str = ""
    anchor: str | None = None
    clip_path: str | None = None
    review_status: str | None = None


@dataclass
class BroadcastIn:
    video_id: str
    url: str | None = None
    broadcast_date: str | None = None
    title: str | None = None
    split: str = "unassigned"
    source_sha256: str | None = None
    duration_sec: float | None = None
    articles: list[ArticleIn] = field(default_factory=list)


@dataclass
class SearchHit:
    uid: str
    video_id: str
    article_id: str
    url: str | None
    broadcast_date: str | None
    broadcast_title: str | None
    split: str
    title: str
    start_sec: float
    end_sec: float
    anchor: str | None
    summary: str | None
    clip_path: str | None
    tags: dict[str, list[str]]
    matched: list[str]
    score: float

    @property
    def link(self) -> str | None:
        if not self.url:
            return None
        sep = "&" if "?" in self.url else "?"
        return f"{self.url}{sep}t={int(self.start_sec)}s"


def _validate(b: BroadcastIn) -> None:
    if not b.video_id:
        raise ValueError("video_id is required")
    seen: set[str] = set()
    for a in b.articles:
        if not a.article_id or a.article_id in seen:
            raise ValueError(f"article_id missing or duplicated: {a.article_id!r}")
        seen.add(a.article_id)
        if not (a.end_sec > a.start_sec >= 0):
            raise ValueError(f"{a.article_id}: end_sec must be greater than start_sec >= 0")
        if a.anchor is not None and a.anchor not in ANCHORS:
            raise ValueError(f"{a.article_id}: anchor must be female/male/null, got {a.anchor!r}")


def broadcast_from_json(doc: dict) -> BroadcastIn:
    if doc.get("schema_version") != INGEST_SCHEMA:
        raise ValueError(f"schema_version must be {INGEST_SCHEMA}")
    b = dict(doc["broadcast"])
    arts = [ArticleIn(**a) for a in doc.get("articles", [])]
    return BroadcastIn(articles=arts, **b)


def broadcast_to_json(b: BroadcastIn) -> dict:
    d = asdict(b)
    arts = d.pop("articles")
    return {"schema_version": INGEST_SCHEMA, "broadcast": d, "articles": arts}


# ---------------------------------------------------------------------------
# v4 기록 폴더 -> 적재 형식


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8-sig"))


def transcript_for(sentences: Sequence[dict], start: float, end: float) -> str:
    """문장 중간점이 [start, end) 안에 있는 STT 문장을 이어 붙인다."""
    out = []
    for s in sentences:
        mid = (float(s["start_sec"]) + float(s["end_sec"])) / 2
        if start <= mid < end:
            out.append(str(s.get("text", "")).strip())
    return " ".join(t for t in out if t)


def broadcast_from_record(
    record_dir: Path,
    *,
    title: str | None = None,
    split: str | None = None,
    anchors: dict[str, str] | None = None,
) -> BroadcastIn:
    """v4/records/<날짜> 폴더(final/manifest.json + stt_aligned.json)를 읽는다.

    사람 검수 확정본(final/manifest.json)의 기사 구간만 쓴다. 클립 경로는 manifest의
    video_file(PC 경로)을 그대로 저장한다.
    """
    record_dir = Path(record_dir)
    manifest = _read_json(record_dir / "final" / "manifest.json")
    asset: dict = {}
    for name in ("article_candidates.json", "signals.json", "evaluation.json"):
        p = record_dir / name
        if p.exists():
            asset = _read_json(p).get("asset") or {}
            if asset:
                break
    stt_path = record_dir / "stt_aligned.json"
    sentences = _read_json(stt_path).get("sentences", []) if stt_path.exists() else []
    video_id = asset.get("asset_id") or Path(manifest.get("source_path", "")).stem
    anchors = anchors or {}
    arts = []
    for c in manifest.get("clips", []):
        start, end = float(c["requested_start_sec"]), float(c["requested_end_sec"])
        arts.append(
            ArticleIn(
                article_id=c["article_id"],
                title=c.get("title") or "",
                start_sec=start,
                end_sec=end,
                transcript=transcript_for(sentences, start, end),
                anchor=anchors.get(c["article_id"]),
                clip_path=c.get("video_file"),
                review_status=c.get("status") or manifest.get("review_status"),
            )
        )
    return BroadcastIn(
        video_id=video_id,
        url=asset.get("source_url") or f"https://www.youtube.com/watch?v={video_id}",
        broadcast_date=asset.get("broadcast_date") or record_dir.name,
        title=title,
        split=split or asset.get("split") or "unassigned",
        source_sha256=manifest.get("source_sha256") or asset.get("source_sha256"),
        duration_sec=asset.get("duration_sec"),
        articles=arts,
    )


def load_anchor_csv(path: Path) -> dict[str, str]:
    """article_id,anchor 형식 CSV (anchor = female/male)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["article_id"]: r["anchor"].strip() for r in csv.DictReader(f) if r.get("anchor")}


# ---------------------------------------------------------------------------
# DB


class SearchDB:
    def __init__(self, path: str | Path, analyzer: Analyzer | None = None) -> None:
        self.path = str(path)
        self.con = sqlite3.connect(self.path)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys=ON")
        self.con.executescript(SCHEMA)
        self.analyzer = analyzer or default_analyzer()
        self._check_meta()

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> "SearchDB":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _check_meta(self) -> None:
        meta = dict(self.con.execute("SELECT key, value FROM meta").fetchall())
        if not meta:
            with self.con:
                self.con.executemany(
                    "INSERT INTO meta(key, value) VALUES (?, ?)",
                    [("schema_version", SCHEMA_VERSION), ("analyzer", self.analyzer.name)],
                )
            return
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError(f"DB schema {meta.get('schema_version')} != {SCHEMA_VERSION}")
        if meta.get("analyzer") != self.analyzer.name:
            # 색인과 검색어 분석기가 다르면 검색이 어긋난다. 재색인으로 맞춘다.
            self.reindex()

    # -- 적재 ---------------------------------------------------------------

    def upsert_broadcast(self, b: BroadcastIn, *, replace_articles: bool = True) -> dict:
        """방송과 기사를 넣는다. 제목·전사문이 바뀐 기사만 태그를 지워 재태깅 대상으로 만든다."""
        _validate(b)
        stats = {"inserted": 0, "updated": 0, "unchanged": 0, "removed": 0}
        with self.con:
            self.con.execute(
                """INSERT INTO broadcasts(video_id,url,broadcast_date,title,split,source_sha256,
                     duration_sec,ingested_at) VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(video_id) DO UPDATE SET url=excluded.url,
                     broadcast_date=excluded.broadcast_date,
                     title=COALESCE(excluded.title, broadcasts.title), split=excluded.split,
                     source_sha256=excluded.source_sha256, duration_sec=excluded.duration_sec,
                     ingested_at=excluded.ingested_at""",
                (b.video_id, b.url, b.broadcast_date, b.title, b.split or "unassigned",
                 b.source_sha256, b.duration_sec, now()),
            )
            keep = set()
            for a in b.articles:
                uid = f"{b.video_id}:{a.article_id}"
                keep.add(uid)
                content = hashlib.sha256(
                    json.dumps([a.title, a.transcript], ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                row = self.con.execute(
                    "SELECT content_sha256 FROM articles WHERE uid=?", (uid,)
                ).fetchone()
                if row is None:
                    self.con.execute(
                        """INSERT INTO articles(uid,video_id,article_id,title,start_sec,end_sec,
                             anchor,transcript,clip_path,review_status,content_sha256)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                        (uid, b.video_id, a.article_id, a.title, a.start_sec, a.end_sec,
                         a.anchor, a.transcript, a.clip_path, a.review_status, content),
                    )
                    stats["inserted"] += 1
                else:
                    changed = row["content_sha256"] != content
                    self.con.execute(
                        """UPDATE articles SET title=?,start_sec=?,end_sec=?,anchor=?,transcript=?,
                             clip_path=?,review_status=?,content_sha256=? WHERE uid=?""",
                        (a.title, a.start_sec, a.end_sec, a.anchor, a.transcript, a.clip_path,
                         a.review_status, content, uid),
                    )
                    if changed:
                        self._clear_tags(uid)
                    stats["updated" if changed else "unchanged"] += 1
                self._index(uid)
            if replace_articles:
                stale = [
                    r["uid"]
                    for r in self.con.execute(
                        "SELECT uid FROM articles WHERE video_id=?", (b.video_id,)
                    )
                    if r["uid"] not in keep
                ]
                for uid in stale:
                    self.con.execute("DELETE FROM articles_fts WHERE uid=?", (uid,))
                    self.con.execute("DELETE FROM articles WHERE uid=?", (uid,))
                stats["removed"] = len(stale)
        return stats

    def set_split(self, video_id: str, split: str) -> None:
        with self.con:
            cur = self.con.execute(
                "UPDATE broadcasts SET split=? WHERE video_id=?", (split, video_id)
            )
        if cur.rowcount == 0:
            raise KeyError(video_id)

    def _clear_tags(self, uid: str) -> None:
        self.con.execute("DELETE FROM tags WHERE uid=?", (uid,))
        self.con.execute(
            "UPDATE articles SET summary=NULL, tagger=NULL, tagged_at=NULL WHERE uid=?", (uid,)
        )

    def _index(self, uid: str) -> None:
        a = self.con.execute(
            "SELECT title, transcript, summary FROM articles WHERE uid=?", (uid,)
        ).fetchone()
        tag_values = [r["value"] for r in self.con.execute("SELECT value FROM tags WHERE uid=?", (uid,))]
        text = "\n".join([a["title"] or "", a["summary"] or "", " ".join(tag_values), a["transcript"] or ""])
        self.con.execute("DELETE FROM articles_fts WHERE uid=?", (uid,))
        self.con.execute(
            "INSERT INTO articles_fts(uid, morph, gram) VALUES (?,?,?)",
            (uid, join_tokens(self.analyzer.morphs(text)), join_tokens(hangul_bigrams(text))),
        )

    def reindex(self) -> int:
        with self.con:
            self.con.execute("DELETE FROM articles_fts")
            uids = [r["uid"] for r in self.con.execute("SELECT uid FROM articles")]
            for uid in uids:
                self._index(uid)
            self.con.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('analyzer', ?)",
                (self.analyzer.name,),
            )
        return len(uids)

    # -- 태깅 ---------------------------------------------------------------

    def untagged(self, limit: int | None = None) -> list[str]:
        sql = "SELECT uid FROM articles WHERE tagged_at IS NULL ORDER BY uid"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [r["uid"] for r in self.con.execute(sql)]

    def tag_articles(
        self,
        tagger: Tagger,
        uids: Iterable[str] | None = None,
        *,
        retag: bool = False,
        on_error: str = "skip",
    ) -> dict:
        """태거로 태그·요약을 붙인다. 실패한 기사는 기본적으로 건너뛰고 기록만 남긴다."""
        if uids is None:
            uids = (
                [r["uid"] for r in self.con.execute("SELECT uid FROM articles ORDER BY uid")]
                if retag
                else self.untagged()
            )
        done, failed = 0, []
        for uid in uids:
            row = self.con.execute(
                """SELECT a.title, a.transcript, b.broadcast_date FROM articles a
                   JOIN broadcasts b USING(video_id) WHERE a.uid=?""",
                (uid,),
            ).fetchone()
            if row is None:
                raise KeyError(uid)
            try:
                result = tagger.tag(
                    ArticleText(row["title"] or "", row["transcript"] or "", row["broadcast_date"])
                )
            except Exception as e:  # noqa: BLE001 - 모델 오류는 기사 단위로 격리
                if on_error == "raise":
                    raise
                failed.append({"uid": uid, "error": f"{type(e).__name__}: {e}"})
                continue
            with self.con:
                self.con.execute("DELETE FROM tags WHERE uid=?", (uid,))
                for kind, value in result.items():
                    norm = compact(value)
                    if norm:
                        self.con.execute(
                            "INSERT OR IGNORE INTO tags(uid, kind, value, norm) VALUES (?,?,?,?)",
                            (uid, kind, value, norm),
                        )
                self.con.execute(
                    "UPDATE articles SET summary=?, tagger=?, tagged_at=? WHERE uid=?",
                    (result.summary or None, tagger.name, now(), uid),
                )
                self._index(uid)
            done += 1
        return {"tagged": done, "failed": failed}

    # -- 검색 ---------------------------------------------------------------

    def _fts_match(self, term: str) -> str | None:
        """한 단어에 대한 FTS5 식: 형태소 일치 또는 2-gram 전부 일치."""
        morphs = self.analyzer.morphs(term)
        grams = hangul_bigrams(term)
        parts = []
        if morphs:
            parts.append("morph : (" + " AND ".join(fts_phrase(t) for t in morphs) + ")")
        if grams:
            parts.append("gram : (" + " AND ".join(fts_phrase(t) for t in grams) + ")")
        return " OR ".join(f"({p})" for p in parts) if parts else None

    def _text_hits(self, expr: str) -> dict[str, float]:
        rows = self.con.execute(
            "SELECT uid, bm25(articles_fts, 0.0, 2.0, 1.0) AS r FROM articles_fts "
            "WHERE articles_fts MATCH ?",
            (expr,),
        )
        return {r["uid"]: -float(r["r"]) for r in rows}  # bm25는 낮을수록 좋다

    def _tag_hits(self, norm: str) -> dict[str, tuple[float, str]]:
        """정확 일치는 3점, 부분 일치(2글자 이상)는 1점."""
        out: dict[str, tuple[float, str]] = {}
        if not norm:
            return out
        rows = self.con.execute(
            "SELECT uid, kind, value, norm FROM tags WHERE instr(norm, ?) > 0", (norm,)
        )
        for r in rows:
            exact = r["norm"] == norm
            if not exact and len(norm) < 2:
                continue
            score = 3.0 if exact else 1.0
            if r["kind"] == "category" and exact:
                score = 4.0
            prev = out.get(r["uid"])
            if prev is None or prev[0] < score:
                out[r["uid"]] = (score, f"{r['kind']}:{r['value']}")
        return out

    def search(
        self,
        query: str,
        *,
        for_training: bool = False,
        exclude_video_ids: Sequence[str] = (),
        exclude_dates: Sequence[str] = (),
        exclude_sha256: Sequence[str] = (),
        date_from: str | None = None,
        date_to: str | None = None,
        category: str | None = None,
        anchor: str | None = None,
        limit: int = 20,
    ) -> list[SearchHit]:
        terms = [t for t in query.split() if compact(t)]
        if not terms:
            return []
        scores: dict[str, float] = {}
        reasons: dict[str, list[str]] = {}

        def add(uid: str, score: float, why: str) -> None:
            scores[uid] = scores.get(uid, 0.0) + score
            reasons.setdefault(uid, [])
            if why not in reasons[uid]:
                reasons[uid].append(why)

        # 1) 단어별로 태그 또는 본문이 일치해야 한다 (AND).
        per_term: list[set[str]] = []
        for term in terms:
            matched: set[str] = set()
            for uid, (s, why) in self._tag_hits(compact(term)).items():
                add(uid, s, f"태그 {why}")
                matched.add(uid)
            expr = self._fts_match(term)
            if expr:
                for uid, s in self._text_hits(expr).items():
                    add(uid, min(s, 3.0), f"본문 '{term}'")
                    matched.add(uid)
            per_term.append(matched)
        candidates = set.intersection(*per_term) if per_term else set()

        # 2) 띄어 쓴 검색어 전체가 하나의 태그와 같으면 그것만으로도 인정 ("사건 사고").
        if len(terms) > 1:
            for uid, (s, why) in self._tag_hits(compact(query)).items():
                add(uid, s + 2.0, f"태그 {why}")
                candidates.add(uid)

        if not candidates:
            return []

        # 3) 필터와 메타데이터.
        where = ["a.uid IN (%s)" % ",".join("?" * len(candidates))]
        params: list = list(candidates)
        if for_training:
            where.append("lower(b.split) NOT IN (%s)" % ",".join("?" * len(EVAL_SPLITS)))
            params.extend(sorted(EVAL_SPLITS))
        for col, values in (
            ("b.video_id", exclude_video_ids),
            ("b.broadcast_date", exclude_dates),
            ("b.source_sha256", exclude_sha256),
        ):
            if values:
                where.append(f"({col} IS NULL OR {col} NOT IN (%s))" % ",".join("?" * len(values)))
                params.extend(values)
        if date_from:
            where.append("b.broadcast_date >= ?")
            params.append(date_from)
        if date_to:
            where.append("b.broadcast_date <= ?")
            params.append(date_to)
        if anchor:
            where.append("a.anchor = ?")
            params.append(anchor)
        if category:
            where.append("EXISTS (SELECT 1 FROM tags t WHERE t.uid=a.uid AND t.kind='category' AND t.norm=?)")
            params.append(compact(category))
        rows = self.con.execute(
            f"""SELECT a.*, b.url, b.broadcast_date, b.title AS broadcast_title, b.split
                FROM articles a JOIN broadcasts b USING(video_id) WHERE {' AND '.join(where)}""",
            params,
        ).fetchall()
        hits = [self._hit(r, scores[r["uid"]], reasons[r["uid"]]) for r in rows]
        # 점수 내림차순, 같은 점수면 최근 방송·앞 구간 먼저 (안정 정렬 3회).
        hits.sort(key=lambda h: h.start_sec)
        hits.sort(key=lambda h: h.broadcast_date or "", reverse=True)
        hits.sort(key=lambda h: -h.score)
        return hits[:limit]

    def _hit(self, r: sqlite3.Row, score: float, matched: list[str]) -> SearchHit:
        tags: dict[str, list[str]] = {}
        rows = self.con.execute(
            "SELECT kind, value FROM tags WHERE uid=? ORDER BY kind, rowid", (r["uid"],)
        )
        for t in rows:
            tags.setdefault(t["kind"], []).append(t["value"])
        return SearchHit(
            uid=r["uid"], video_id=r["video_id"], article_id=r["article_id"], url=r["url"],
            broadcast_date=r["broadcast_date"], broadcast_title=r["broadcast_title"],
            split=r["split"], title=r["title"] or "", start_sec=r["start_sec"],
            end_sec=r["end_sec"], anchor=r["anchor"], summary=r["summary"],
            clip_path=r["clip_path"], tags=tags, matched=matched, score=round(score, 4),
        )

    def stats(self) -> dict:
        q = lambda sql: self.con.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "schema_version": SCHEMA_VERSION,
            "analyzer": self.analyzer.name,
            "broadcasts": q("SELECT count(*) FROM broadcasts"),
            "articles": q("SELECT count(*) FROM articles"),
            "tagged_articles": q("SELECT count(*) FROM articles WHERE tagged_at IS NOT NULL"),
            "splits": dict(
                self.con.execute("SELECT split, count(*) FROM broadcasts GROUP BY split").fetchall()
            ),
        }


# ---------------------------------------------------------------------------
# 출력


ANCHOR_KO = {"female": "여성 앵커", "male": "남성 앵커"}


def format_hit(i: int, h: SearchHit) -> str:
    cats = ", ".join(h.tags.get("category", [])) or "미분류"
    lines = [
        f"{i}. [{cats}] {h.title}",
        f"   방송일 {h.broadcast_date or '미상'} · 구간 {fmt_time(h.start_sec)}–{fmt_time(h.end_sec)}"
        f" ({h.end_sec - h.start_sec:.0f}초)"
        + (f" · {ANCHOR_KO.get(h.anchor, h.anchor)}" if h.anchor else "")
        + (" · 평가용" if (h.split or "").lower() in EVAL_SPLITS else ""),
        f"   영상 {h.video_id}" + (f" · {h.broadcast_title}" if h.broadcast_title else "")
        + (f" · {h.link}" if h.link else ""),
    ]
    if h.summary:
        lines.append(f"   요약: {h.summary}")
    keys = [v for k in ("title", "person", "place", "organization", "keyword") for v in h.tags.get(k, [])]
    if keys:
        lines.append("   키워드: " + ", ".join(keys[:12]))
    if h.clip_path:
        lines.append(f"   클립: {h.clip_path}")
    lines.append("   근거: " + "; ".join(h.matched[:5]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="자체 뉴스 검색 DB")
    p.add_argument("--db", default=str(Path(__file__).parent / "news_search.sqlite"))
    p.add_argument("--analyzer", choices=("auto", "kiwi", "simple"), default="auto",
                   help="형태소 분석기 (auto: kiwipiepy가 있으면 사용)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest-json", help=f"{INGEST_SCHEMA} JSON 파일 적재")
    s.add_argument("files", nargs="+", type=Path)

    s = sub.add_parser("ingest-record", help="v4/records/<날짜> 검수 확정본 적재")
    s.add_argument("record_dirs", nargs="+", type=Path)
    s.add_argument("--title", help="방송 제목 (영상 하나일 때)")
    s.add_argument("--split", help="train/validation/eval/dev ... (기본: 기록의 split)")
    s.add_argument("--anchors", type=Path, help="article_id,anchor(female/male) CSV")

    s = sub.add_parser("set-split", help="방송 split 변경 (예: eval 지정)")
    s.add_argument("video_id")
    s.add_argument("split")

    s = sub.add_parser("tag", help="로컬 LLM으로 태그·요약 붙이기")
    s.add_argument("--model", required=True, help="서버의 모델 이름 (예: qwen3:14b)")
    s.add_argument("--base-url", default="http://localhost:11434/v1",
                   help="OpenAI 호환 엔드포인트 (Ollama/llama.cpp/vLLM)")
    s.add_argument("--retag", action="store_true", help="이미 태깅된 기사도 다시")
    s.add_argument("--limit", type=int)

    s = sub.add_parser("search", help="키워드 검색")
    s.add_argument("query", nargs="+")
    s.add_argument("--for-training", action="store_true",
                   help="평가용(eval/test/held_out) 방송 제외 — 학습·사례 검색용")
    s.add_argument("--exclude-video", action="append", default=[])
    s.add_argument("--exclude-date", action="append", default=[])
    s.add_argument("--from", dest="date_from")
    s.add_argument("--to", dest="date_to")
    s.add_argument("--category")
    s.add_argument("--anchor", choices=sorted(ANCHORS))
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--json", action="store_true")

    sub.add_parser("reindex", help="전문 색인 다시 만들기")
    sub.add_parser("stats", help="DB 요약")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with SearchDB(args.db, default_analyzer(args.analyzer)) as db:
        if args.cmd == "ingest-json":
            for f in args.files:
                b = broadcast_from_json(_read_json(f))
                print(f"{b.video_id}: {db.upsert_broadcast(b)}")
        elif args.cmd == "ingest-record":
            anchors = load_anchor_csv(args.anchors) if args.anchors else None
            for d in args.record_dirs:
                b = broadcast_from_record(d, title=args.title, split=args.split, anchors=anchors)
                print(f"{b.video_id} ({b.broadcast_date}, split={b.split}): {db.upsert_broadcast(b)}")
        elif args.cmd == "set-split":
            db.set_split(args.video_id, args.split)
            print(f"{args.video_id}: split={args.split}")
        elif args.cmd == "tag":
            tagger = OpenAICompatibleTagger(args.model, args.base_url)
            uids = None if args.retag else db.untagged(args.limit)
            r = db.tag_articles(tagger, uids, retag=args.retag)
            print(json.dumps(r, ensure_ascii=False, indent=2))
            return 1 if r["failed"] else 0
        elif args.cmd == "search":
            hits = db.search(
                " ".join(args.query), for_training=args.for_training,
                exclude_video_ids=args.exclude_video, exclude_dates=args.exclude_date,
                date_from=args.date_from, date_to=args.date_to, category=args.category,
                anchor=args.anchor, limit=args.limit,
            )
            if args.json:
                print(json.dumps([{**asdict(h), "link": h.link} for h in hits], ensure_ascii=False, indent=2))
            elif not hits:
                print("검색 결과가 없습니다.")
            else:
                print("\n\n".join(format_hit(i, h) for i, h in enumerate(hits, 1)))
        elif args.cmd == "reindex":
            print(f"reindexed {db.reindex()} articles")
        elif args.cmd == "stats":
            print(json.dumps(db.stats(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
