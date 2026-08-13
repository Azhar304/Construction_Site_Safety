from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.services.violation_tracker import ViolationEvent


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True)


class EventStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    input_video TEXT NOT NULL,
                    output_video TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total_frames INTEGER DEFAULT 0,
                    total_events INTEGER DEFAULT 0,
                    violation_frames INTEGER DEFAULT 0,
                    llm_model TEXT,
                    summary_text TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    violation_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    frame_number INTEGER NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    first_seen_frame INTEGER NOT NULL,
                    confirmed_frame INTEGER NOT NULL,
                    duration_frames INTEGER NOT NULL,
                    duration_sec REAL NOT NULL,
                    track_id INTEGER,
                    track_key TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    bbox_json TEXT NOT NULL,
                    source TEXT NOT NULL,
                    snapshot_path TEXT NOT NULL,
                    alert_text TEXT,
                    llm_summary TEXT,
                    metadata_json TEXT,
                    FOREIGN KEY(run_id) REFERENCES runs(run_id)
                )
                """
            )
            conn.commit()

    def create_run(
        self,
        *,
        run_id: str,
        input_video: str,
        output_video: str,
        llm_model: str | None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (run_id, started_at, input_video, output_video, status, llm_model)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, _utc_now(), input_video, output_video, "running", llm_model),
            )
            conn.commit()

    def finish_run(
        self,
        *,
        run_id: str,
        total_frames: int,
        total_events: int,
        violation_frames: int,
        summary_text: str,
        status: str = "completed",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET ended_at = ?, status = ?, total_frames = ?, total_events = ?,
                    violation_frames = ?, summary_text = ?
                WHERE run_id = ?
                """,
                (
                    _utc_now(),
                    status,
                    total_frames,
                    total_events,
                    violation_frames,
                    summary_text,
                    run_id,
                ),
            )
            conn.commit()

    def insert_event(self, event: ViolationEvent) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO events (
                    run_id, created_at, event_id, violation_type, severity,
                    frame_number, timestamp_sec, first_seen_frame, confirmed_frame,
                    duration_frames, duration_sec, track_id, track_key, confidence,
                    bbox_json, source, snapshot_path, alert_text, llm_summary, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.run_id,
                    _utc_now(),
                    event.event_id,
                    event.violation_type,
                    event.severity,
                    event.frame_number,
                    event.timestamp_sec,
                    event.first_seen_frame,
                    event.confirmed_frame,
                    event.duration_frames,
                    event.duration_sec,
                    event.track_id,
                    event.track_key,
                    event.confidence,
                    _json(list(event.bbox)),
                    event.source,
                    event.snapshot_path,
                    event.alert_text,
                    event.llm_summary,
                    _json(event.metadata or {}),
                ),
            )
            conn.commit()

    def list_runs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY started_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def latest_run_id(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        return row["run_id"] if row else None

    def list_events(self, run_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM events WHERE run_id = ? ORDER BY frame_number ASC, id ASC",
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM events ORDER BY created_at DESC, id DESC"
                ).fetchall()

        events: list[dict[str, Any]] = []
        for row in rows:
            event = dict(row)
            event["bbox"] = json.loads(event.pop("bbox_json"))
            event["metadata"] = json.loads(event.pop("metadata_json") or "{}")
            events.append(event)
        return events
