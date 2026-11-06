#!/usr/bin/env python3
"""Build a reusable, model-independent SQLite catalog from baseline asset metadata.

Reads JSON metadata only. It never opens source media, loads models, contacts a
network, trains, or writes to source asset directories.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "kbc.catalog/1"
ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / "runs" / "baseline_20261103"
METHODS = ("A", "B", "C")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript("""
    CREATE TABLE IF NOT EXISTS catalog_meta (
      key TEXT PRIMARY KEY, value TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS assets (
      asset_id TEXT PRIMARY KEY,
      source_sha256 TEXT NOT NULL UNIQUE,
      source_path TEXT NOT NULL,
      source_url TEXT,
      broadcast_date TEXT,
      split TEXT,
      duration_sec REAL,
      time_axis TEXT NOT NULL,
      asset_schema_version TEXT,
      source_bytes INTEGER,
      cataloged_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS artifacts (
      asset_id TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
      artifact_key TEXT NOT NULL,
      kind TEXT NOT NULL,
      file_path TEXT NOT NULL,
      file_sha256 TEXT NOT NULL,
      lineage_json TEXT NOT NULL,
      model_revision TEXT,
      review_status TEXT,
      cataloged_at TEXT NOT NULL,
      PRIMARY KEY (asset_id, artifact_key)
    );
    CREATE TABLE IF NOT EXISTS frames (
      asset_id TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
      frame_ordinal INTEGER NOT NULL,
      file_path TEXT NOT NULL,
      time_sec REAL NOT NULL,
      source_frame_index INTEGER,
      nominal_sec REAL,
      PRIMARY KEY (asset_id, frame_ordinal)
    );
    CREATE TABLE IF NOT EXISTS stt_segments (
      asset_id TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
      segment_index INTEGER NOT NULL,
      source_segment_id INTEGER,
      start_sec REAL NOT NULL,
      end_sec REAL NOT NULL,
      text TEXT NOT NULL,
      word_count INTEGER NOT NULL,
      avg_logprob REAL,
      no_speech_prob REAL,
      compression_ratio REAL,
      PRIMARY KEY (asset_id, segment_index)
    );
    CREATE TABLE IF NOT EXISTS analysis_results (
      asset_id TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
      method TEXT NOT NULL,
      file_path TEXT NOT NULL,
      file_sha256 TEXT NOT NULL,
      result_schema_version TEXT,
      source_sha256 TEXT,
      review_status TEXT,
      completed_at TEXT,
      segment_count INTEGER NOT NULL,
      cataloged_at TEXT NOT NULL,
      PRIMARY KEY (asset_id, method)
    );
    CREATE TABLE IF NOT EXISTS gold_references (
      asset_id TEXT PRIMARY KEY REFERENCES assets(asset_id) ON DELETE CASCADE,
      file_path TEXT NOT NULL,
      file_sha256 TEXT NOT NULL,
      review_status TEXT,
      reviewer TEXT,
      reviewed_at TEXT,
      source_sha256 TEXT,
      reference_state TEXT NOT NULL,
      cataloged_at TEXT NOT NULL
    );
    """)
    return connection


def guard_source(connection: sqlite3.Connection, asset_id: str, source_sha: str) -> None:
    existing = connection.execute("SELECT source_sha256 FROM assets WHERE asset_id=?", (asset_id,)).fetchone()
    if existing and existing[0] != source_sha:
        raise RuntimeError(f"source SHA changed for {asset_id}; refusing to alter cataloged source asset")
    owner = connection.execute("SELECT asset_id FROM assets WHERE source_sha256=?", (source_sha,)).fetchone()
    if owner and owner[0] != asset_id:
        raise RuntimeError(f"source SHA already belongs to different asset {owner[0]}")


def upsert_asset(connection: sqlite3.Connection, data: dict[str, Any], asset_path: Path) -> None:
    required = ("asset_id", "source_sha256", "source_path", "time_axis")
    missing = [key for key in required if not isinstance(data.get(key), str) or not data[key]]
    if missing:
        raise ValueError(f"asset metadata missing {missing}: {asset_path}")
    asset_id, source_sha = data["asset_id"], data["source_sha256"]
    guard_source(connection, asset_id, source_sha)
    connection.execute("""
      INSERT INTO assets(asset_id,source_sha256,source_path,source_url,broadcast_date,split,duration_sec,time_axis,asset_schema_version,source_bytes,cataloged_at)
      VALUES(?,?,?,?,?,?,?,?,?,?,?)
      ON CONFLICT(asset_id) DO UPDATE SET
        source_path=excluded.source_path,source_url=excluded.source_url,broadcast_date=excluded.broadcast_date,
        split=excluded.split,duration_sec=excluded.duration_sec,time_axis=excluded.time_axis,
        asset_schema_version=excluded.asset_schema_version,source_bytes=excluded.source_bytes,cataloged_at=excluded.cataloged_at
    """, (asset_id, source_sha, data["source_path"], data.get("source_url"), data.get("broadcast_date"), data.get("split"),
          data.get("duration_sec"), data["time_axis"], data.get("schema_version"), data.get("source_bytes"), now()))
    record_artifact(connection, asset_id, "asset_metadata", "asset_metadata", asset_path,
                    {"source_sha256": source_sha, "time_axis": data["time_axis"]}, None, None)


def record_artifact(connection: sqlite3.Connection, asset_id: str, key: str, kind: str, path: Path,
                    lineage: dict[str, Any], model_revision: str | None, review_status: str | None) -> None:
    connection.execute("""
      INSERT INTO artifacts(asset_id,artifact_key,kind,file_path,file_sha256,lineage_json,model_revision,review_status,cataloged_at)
      VALUES(?,?,?,?,?,?,?,?,?)
      ON CONFLICT(asset_id,artifact_key) DO UPDATE SET
        kind=excluded.kind,file_path=excluded.file_path,file_sha256=excluded.file_sha256,lineage_json=excluded.lineage_json,
        model_revision=excluded.model_revision,review_status=excluded.review_status,cataloged_at=excluded.cataloged_at
    """, (asset_id, key, kind, str(path), digest(path), json_text(lineage), model_revision, review_status, now()))


def ingest_asset(connection: sqlite3.Connection, run_dir: Path, asset_dir: Path) -> dict[str, int]:
    asset_file = asset_dir / "asset.json"
    asset = read_json(asset_file)
    asset_id = asset.get("asset_id")
    if asset_id != asset_dir.name:
        raise ValueError(f"asset_id/path mismatch: {asset_file}")
    upsert_asset(connection, asset, asset_file)
    counts = {"assets": 1, "frames": 0, "stt_segments": 0, "analysis_results": 0, "gold_references": 0}

    alignment_file = asset_dir / "audio_alignment.json"
    if alignment_file.is_file():
        alignment = read_json(alignment_file)
        record_artifact(connection, asset_id, "audio_alignment", "audio_alignment", alignment_file, alignment, None, alignment.get("review_status"))

    frame_file = asset_dir / "frames" / "index.json"
    if frame_file.is_file():
        frame_index = read_json(frame_file)
        record_artifact(connection, asset_id, "frames_index", "frames_index", frame_file,
                        {"time_axis": asset["time_axis"], "sample_interval_sec": frame_index.get("sample_interval_sec"),
                         "color": frame_index.get("color"), "width": frame_index.get("width"), "height": frame_index.get("height")}, None, None)
        frames = frame_index.get("frames", [])
        if not isinstance(frames, list):
            raise ValueError(f"frames must be a list: {frame_file}")
        connection.execute("DELETE FROM frames WHERE asset_id=?", (asset_id,))
        for ordinal, frame in enumerate(frames):
            if not isinstance(frame, dict) or not isinstance(frame.get("time_sec"), (int, float)):
                raise ValueError(f"invalid frame {ordinal}: {frame_file}")
            connection.execute("INSERT INTO frames VALUES(?,?,?,?,?,?)", (asset_id, ordinal, str(frame.get("path", "")), frame["time_sec"], frame.get("source_frame_index"), frame.get("nominal_sec")))
        counts["frames"] = len(frames)

    stt_file = asset_dir / "stt.json"
    if stt_file.is_file():
        stt = read_json(stt_file)
        if stt.get("asset_id") != asset_id:
            raise ValueError(f"STT asset mismatch: {stt_file}")
        record_artifact(connection, asset_id, "stt", "stt", stt_file,
                        {"source_sha256": stt.get("source_sha256"), "time_axis": stt.get("time_axis"), "engine": stt.get("engine"), "settings": stt.get("settings")},
                        stt.get("model_revision"), stt.get("review_status"))
        raw = stt.get("raw_segments", [])
        if not isinstance(raw, list):
            raise ValueError(f"raw_segments must be a list: {stt_file}")
        connection.execute("DELETE FROM stt_segments WHERE asset_id=?", (asset_id,))
        for ordinal, segment in enumerate(raw):
            if not isinstance(segment, dict): raise ValueError(f"invalid STT segment {ordinal}: {stt_file}")
            connection.execute("INSERT INTO stt_segments VALUES(?,?,?,?,?,?,?,?,?,?)", (asset_id, ordinal, segment.get("id"), segment["start_sec"], segment["end_sec"], segment.get("text", ""), len(segment.get("words") or []), segment.get("avg_logprob"), segment.get("no_speech_prob"), segment.get("compression_ratio")))
        counts["stt_segments"] = len(raw)

    for method in METHODS:
        prediction_file = run_dir / "predictions" / method / f"{asset_id}.json"
        if not prediction_file.is_file(): continue
        prediction = read_json(prediction_file)
        if prediction.get("asset_id") != asset_id or prediction.get("method") != method:
            raise ValueError(f"prediction identity mismatch: {prediction_file}")
        connection.execute("""
          INSERT INTO analysis_results VALUES(?,?,?,?,?,?,?,?,?,?)
          ON CONFLICT(asset_id,method) DO UPDATE SET file_path=excluded.file_path,file_sha256=excluded.file_sha256,
          result_schema_version=excluded.result_schema_version,source_sha256=excluded.source_sha256,review_status=excluded.review_status,
          completed_at=excluded.completed_at,segment_count=excluded.segment_count,cataloged_at=excluded.cataloged_at
        """, (asset_id, method, str(prediction_file), digest(prediction_file), prediction.get("schema_version"), prediction.get("source_sha256"), prediction.get("review_status"), prediction.get("completed_at"), len(prediction.get("segments") or []), now()))
        counts["analysis_results"] += 1

    gold_file = run_dir / "review" / f"gold_{asset_id}.json"
    if gold_file.is_file():
        gold = read_json(gold_file)
        if gold.get("asset_id") != asset_id: raise ValueError(f"gold identity mismatch: {gold_file}")
        connection.execute("""
          INSERT INTO gold_references VALUES(?,?,?,?,?,?,?,?,?)
          ON CONFLICT(asset_id) DO UPDATE SET file_path=excluded.file_path,file_sha256=excluded.file_sha256,
          review_status=excluded.review_status,reviewer=excluded.reviewer,reviewed_at=excluded.reviewed_at,
          source_sha256=excluded.source_sha256,reference_state=excluded.reference_state,cataloged_at=excluded.cataloged_at
        """, (asset_id, str(gold_file), digest(gold_file), gold.get("review_status"), gold.get("reviewer"), gold.get("reviewed_at"), gold.get("source_sha256"), "reference_only_not_autoapproved", now()))
        counts["gold_references"] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a model-independent KBC asset catalog from metadata JSON.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog.sqlite")
    args = parser.parse_args()
    run_dir, catalog_path = args.run_dir.resolve(), args.catalog.resolve()
    assets_root = run_dir / "assets"
    if not assets_root.is_dir(): raise FileNotFoundError(f"assets directory missing: {assets_root}")
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    connection = connect(catalog_path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("INSERT INTO catalog_meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", ("schema_version", SCHEMA_VERSION))
        connection.execute("INSERT INTO catalog_meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", ("builder_path", str(Path(__file__).resolve())))
        connection.execute("INSERT INTO catalog_meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", ("last_cataloged_at", now()))
        totals = {"assets": 0, "frames": 0, "stt_segments": 0, "analysis_results": 0, "gold_references": 0}
        for asset_dir in sorted(path for path in assets_root.iterdir() if path.is_dir() and (path / "asset.json").is_file()):
            for key, value in ingest_asset(connection, run_dir, asset_dir).items(): totals[key] += value
        connection.commit()
        db_counts = {table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in ("assets", "artifacts", "frames", "stt_segments", "analysis_results", "gold_references")}
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    manifest = {"schema_version": SCHEMA_VERSION, "catalog_path": str(catalog_path), "run_dir": str(run_dir), "created_at": now(),
                "read_only_inputs": True, "model_loading": False, "training": False, "network": False,
                "run_observed_counts": totals, "catalog_table_counts": db_counts,
                "note": "Missing STT is legitimate during transcription; rerun to upsert newly completed metadata."}
    manifest_path = run_dir / "catalog_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
