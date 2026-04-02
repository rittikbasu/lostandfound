from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from .models import BookmarkRecord


SCHEMA = """
CREATE TABLE IF NOT EXISTS bookmarks (
    bookmark_id TEXT PRIMARY KEY,
    tweet_id TEXT,
    tweet_url TEXT,
    author_handle TEXT,
    scraped_at TEXT,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS imports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    started_at TEXT DEFAULT CURRENT_TIMESTAMP,
    finished_at TEXT,
    status TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS scraper_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def upsert_bookmark(db_path: Path, record: BookmarkRecord) -> None:
    payload = record.model_dump_json()
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO bookmarks (
                bookmark_id,
                tweet_id,
                tweet_url,
                author_handle,
                scraped_at,
                payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(bookmark_id) DO UPDATE SET
                tweet_id = excluded.tweet_id,
                tweet_url = excluded.tweet_url,
                author_handle = excluded.author_handle,
                scraped_at = excluded.scraped_at,
                payload_json = excluded.payload_json
            """,
            (
                record.bookmark_id,
                record.tweet_id,
                record.tweet_url,
                record.author.handle,
                record.scraped_at,
                payload,
            ),
        )


def list_bookmarks(db_path: Path) -> list[BookmarkRecord]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT payload_json FROM bookmarks ORDER BY rowid DESC").fetchall()
    return [BookmarkRecord.model_validate(json.loads(row["payload_json"])) for row in rows]


def list_bookmark_ids(db_path: Path) -> set[str]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT bookmark_id FROM bookmarks").fetchall()
    return {row["bookmark_id"] for row in rows}


def count_bookmarks(db_path: Path) -> int:
    with connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS count FROM bookmarks").fetchone()
    return int(row["count"])


def delete_bookmarks_not_in(db_path: Path, keep_ids: set[str]) -> int:
    with connect(db_path) as conn:
        if not keep_ids:
            cursor = conn.execute("DELETE FROM bookmarks")
        else:
            placeholders = ",".join("?" for _ in keep_ids)
            cursor = conn.execute(
                f"DELETE FROM bookmarks WHERE bookmark_id NOT IN ({placeholders})",
                tuple(sorted(keep_ids)),
            )
        return int(cursor.rowcount or 0)


def rotate_db_backup(db_path: Path) -> Path | None:
    if not db_path.exists():
        return None
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_path = db_path.with_name(f"{db_path.stem}.{timestamp}.bak{db_path.suffix}")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.replace(backup_path)
    return backup_path


def start_import(db_path: Path, source: str, notes: dict | None = None) -> int:
    with connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO imports (source, status, notes) VALUES (?, ?, ?)",
            (source, "running", json.dumps(notes or {})),
        )
        return int(cursor.lastrowid)


def finish_import(db_path: Path, import_id: int, status: str, notes: dict | None = None) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """
            UPDATE imports
            SET finished_at = CURRENT_TIMESTAMP,
                status = ?,
                notes = ?
            WHERE id = ?
            """,
            (status, json.dumps(notes or {}), import_id),
        )


def save_scraper_state(db_path: Path, key: str, value: dict) -> None:
    payload = json.dumps(value)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO scraper_state (key, value_json, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (key, payload),
        )


def load_scraper_state(db_path: Path, key: str) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT value_json FROM scraper_state WHERE key = ?", (key,)).fetchone()
    if row is None:
        return None
    return json.loads(row["value_json"])
