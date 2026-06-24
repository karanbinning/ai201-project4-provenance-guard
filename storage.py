"""SQLite-backed storage: content records + structured audit log.

Two tables:
  * ``content``   — one row per submission (current status lives here so the
                    appeal endpoint can flip it to "under_review").
  * ``audit_log`` — append-only, one row per decision event (classification or
                    appeal). This is the canonical record graders read via
                    GET /log.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone

DB_PATH = "provenance.db"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS content (
                content_id    TEXT PRIMARY KEY,
                creator_id    TEXT NOT NULL,
                text          TEXT NOT NULL,
                attribution   TEXT NOT NULL,
                confidence    REAL NOT NULL,
                ai_likelihood REAL NOT NULL,
                llm_score     REAL NOT NULL,
                stylo_score   REAL NOT NULL,
                status        TEXT NOT NULL,
                created_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                content_id    TEXT NOT NULL,
                creator_id    TEXT,
                timestamp     TEXT NOT NULL,
                event_type    TEXT NOT NULL,   -- classification | appeal
                attribution   TEXT,
                confidence    REAL,
                ai_likelihood REAL,
                llm_score     REAL,
                stylo_score   REAL,
                status        TEXT,
                appeal_reasoning TEXT,
                details       TEXT             -- JSON blob (signals_used, etc.)
            );
            """
        )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def new_content_id() -> str:
    return str(uuid.uuid4())


def save_classification(
    *,
    content_id: str,
    creator_id: str,
    text: str,
    verdict,
    signals_used: list[str],
    llm_reasoning: str,
    stylo_metrics: dict,
) -> dict:
    """Persist a content row and append a classification event. Returns the
    audit entry that was written."""
    ts = now_iso()
    status = "classified"
    details = json.dumps(
        {
            "signals_used": signals_used,
            "weights": {"llm": 0.65, "stylo": 0.35},
            "signal_agreement": verdict.signal_agreement,
            "stylo_reliable": verdict.stylo_reliable,
            "llm_reasoning": llm_reasoning,
            "stylo_metrics": stylo_metrics,
        }
    )
    with _conn() as conn:
        conn.execute(
            """INSERT INTO content (content_id, creator_id, text, attribution,
                   confidence, ai_likelihood, llm_score, stylo_score, status,
                   created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (content_id, creator_id, text, verdict.attribution,
             verdict.confidence, verdict.ai_likelihood, verdict.llm_score,
             verdict.stylo_score, status, ts),
        )
        conn.execute(
            """INSERT INTO audit_log (content_id, creator_id, timestamp,
                   event_type, attribution, confidence, ai_likelihood,
                   llm_score, stylo_score, status, appeal_reasoning, details)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (content_id, creator_id, ts, "classification", verdict.attribution,
             verdict.confidence, verdict.ai_likelihood, verdict.llm_score,
             verdict.stylo_score, status, None, details),
        )
    return {
        "content_id": content_id,
        "creator_id": creator_id,
        "timestamp": ts,
        "event_type": "classification",
        "attribution": verdict.attribution,
        "confidence": verdict.confidence,
        "llm_score": verdict.llm_score,
        "stylo_score": verdict.stylo_score,
        "status": status,
    }


def get_content(content_id: str):
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM content WHERE content_id = ?", (content_id,)
        ).fetchone()
    return dict(row) if row else None


def record_appeal(content_id: str, creator_reasoning: str) -> dict | None:
    """Flip status to under_review and append an appeal event. Returns None if
    the content_id is unknown."""
    content = get_content(content_id)
    if content is None:
        return None
    ts = now_iso()
    new_status = "under_review"
    details = json.dumps(
        {
            "original_attribution": content["attribution"],
            "original_confidence": content["confidence"],
            "original_status": content["status"],
        }
    )
    with _conn() as conn:
        conn.execute(
            "UPDATE content SET status = ? WHERE content_id = ?",
            (new_status, content_id),
        )
        conn.execute(
            """INSERT INTO audit_log (content_id, creator_id, timestamp,
                   event_type, attribution, confidence, ai_likelihood,
                   llm_score, stylo_score, status, appeal_reasoning, details)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (content_id, content["creator_id"], ts, "appeal",
             content["attribution"], content["confidence"],
             content["ai_likelihood"], content["llm_score"],
             content["stylo_score"], new_status, creator_reasoning, details),
        )
    return {
        "content_id": content_id,
        "status": new_status,
        "original_attribution": content["attribution"],
        "original_confidence": content["confidence"],
        "appeal_reasoning": creator_reasoning,
        "timestamp": ts,
    }


def get_log(limit: int = 50) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        entry = dict(r)
        if entry.get("details"):
            try:
                entry["details"] = json.loads(entry["details"])
            except (ValueError, TypeError):
                pass
        out.append(entry)
    return out
