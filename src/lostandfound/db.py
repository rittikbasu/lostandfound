from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from .models import BookmarkEmbeddingDocument, BookmarkRecord, ImageEmbeddingItem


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

CREATE TABLE IF NOT EXISTS embedding_documents (
    document_id TEXT PRIMARY KEY,
    bookmark_id TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_embedding_documents_bookmark_id
ON embedding_documents (bookmark_id);

CREATE TABLE IF NOT EXISTS image_embedding_items (
    media_id TEXT PRIMARY KEY,
    bookmark_id TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_image_embedding_items_bookmark_id
ON image_embedding_items (bookmark_id);

CREATE TABLE IF NOT EXISTS embedding_vectors (
    document_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (document_id, model_name)
);

CREATE INDEX IF NOT EXISTS idx_embedding_vectors_model_name
ON embedding_vectors (model_name);

CREATE TABLE IF NOT EXISTS image_embedding_vectors (
    media_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (media_id, model_name)
);

CREATE INDEX IF NOT EXISTS idx_image_embedding_vectors_model_name
ON image_embedding_vectors (model_name);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)

def upsert_bookmarks(db_path: Path, records: list[BookmarkRecord]) -> None:
    if not records:
        return
    rows = [
        (
            record.bookmark_id,
            record.tweet_id,
            record.tweet_url,
            record.author.handle,
            record.scraped_at,
            record.model_dump_json(),
        )
        for record in records
    ]
    with connect(db_path) as conn:
        conn.executemany(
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
            rows,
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


def upsert_embedding_document(db_path: Path, document: BookmarkEmbeddingDocument) -> None:
    payload = document.model_dump_json()
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO embedding_documents (
                document_id,
                bookmark_id,
                source_hash,
                payload_json
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(document_id) DO UPDATE SET
                bookmark_id = excluded.bookmark_id,
                source_hash = excluded.source_hash,
                payload_json = excluded.payload_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                document.document_id,
                document.bookmark_id,
                document.source_hash,
                payload,
            ),
        )


def list_embedding_documents(db_path: Path) -> list[BookmarkEmbeddingDocument]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT payload_json FROM embedding_documents ORDER BY rowid DESC").fetchall()
    return [BookmarkEmbeddingDocument.model_validate(json.loads(row["payload_json"])) for row in rows]


def get_embedding_document(db_path: Path, bookmark_id: str) -> BookmarkEmbeddingDocument | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT payload_json FROM embedding_documents WHERE bookmark_id = ? ORDER BY rowid DESC LIMIT 1",
            (bookmark_id,),
        ).fetchone()
    if row is None:
        return None
    return BookmarkEmbeddingDocument.model_validate(json.loads(row["payload_json"]))


def count_embedding_documents(db_path: Path) -> int:
    with connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS count FROM embedding_documents").fetchone()
    return int(row["count"])


def delete_embedding_documents_not_in(db_path: Path, keep_bookmark_ids: set[str]) -> int:
    with connect(db_path) as conn:
        if not keep_bookmark_ids:
            cursor = conn.execute("DELETE FROM embedding_documents")
        else:
            placeholders = ",".join("?" for _ in keep_bookmark_ids)
            cursor = conn.execute(
                f"DELETE FROM embedding_documents WHERE bookmark_id NOT IN ({placeholders})",
                tuple(sorted(keep_bookmark_ids)),
            )
        return int(cursor.rowcount or 0)


def upsert_image_embedding_item(db_path: Path, item: ImageEmbeddingItem) -> None:
    payload = item.model_dump_json()
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO image_embedding_items (
                media_id,
                bookmark_id,
                source_hash,
                payload_json
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(media_id) DO UPDATE SET
                bookmark_id = excluded.bookmark_id,
                source_hash = excluded.source_hash,
                payload_json = excluded.payload_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (item.media_id, item.bookmark_id, item.source_hash, payload),
        )


def list_image_embedding_items(db_path: Path) -> list[ImageEmbeddingItem]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT payload_json FROM image_embedding_items ORDER BY rowid DESC").fetchall()
    return [ImageEmbeddingItem.model_validate(json.loads(row["payload_json"])) for row in rows]


def count_image_embedding_items(db_path: Path) -> int:
    with connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS count FROM image_embedding_items").fetchone()
    return int(row["count"])


def delete_image_embedding_items_not_in(db_path: Path, keep_media_ids: set[str]) -> int:
    with connect(db_path) as conn:
        if not keep_media_ids:
            cursor = conn.execute("DELETE FROM image_embedding_items")
        else:
            placeholders = ",".join("?" for _ in keep_media_ids)
            cursor = conn.execute(
                f"DELETE FROM image_embedding_items WHERE media_id NOT IN ({placeholders})",
                tuple(sorted(keep_media_ids)),
            )
        return int(cursor.rowcount or 0)


def upsert_embedding_vector(
    db_path: Path,
    document_id: str,
    model_name: str,
    source_hash: str,
    dimensions: int,
    vector_blob: bytes,
) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO embedding_vectors (
                document_id,
                model_name,
                source_hash,
                dimensions,
                vector_blob
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(document_id, model_name) DO UPDATE SET
                source_hash = excluded.source_hash,
                dimensions = excluded.dimensions,
                vector_blob = excluded.vector_blob,
                updated_at = CURRENT_TIMESTAMP
            """,
            (document_id, model_name, source_hash, dimensions, vector_blob),
        )


def count_embedding_vectors(db_path: Path, model_name: str | None = None) -> int:
    with connect(db_path) as conn:
        if model_name is None:
            row = conn.execute("SELECT COUNT(*) AS count FROM embedding_vectors").fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) AS count FROM embedding_vectors WHERE model_name = ?",
                (model_name,),
            ).fetchone()
    return int(row["count"])


def get_embedding_vector_state(db_path: Path, model_name: str) -> dict[str, str]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT document_id, source_hash FROM embedding_vectors WHERE model_name = ?",
            (model_name,),
        ).fetchall()
    return {str(row["document_id"]): str(row["source_hash"]) for row in rows}


def list_embedding_vectors(db_path: Path, model_name: str) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT document_id, source_hash, dimensions, vector_blob
            FROM embedding_vectors
            WHERE model_name = ?
            ORDER BY rowid DESC
            """,
            (model_name,),
        ).fetchall()
    return rows


def list_embedding_vector_models(db_path: Path) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                model_name,
                COUNT(*) AS vector_count,
                MIN(dimensions) AS min_dimensions,
                MAX(dimensions) AS max_dimensions,
                MAX(updated_at) AS updated_at
            FROM embedding_vectors
            GROUP BY model_name
            ORDER BY model_name ASC
            """
        ).fetchall()
    return rows


def list_image_embedding_vector_models(db_path: Path) -> list[sqlite3.Row]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                model_name,
                COUNT(*) AS vector_count,
                MIN(dimensions) AS min_dimensions,
                MAX(dimensions) AS max_dimensions,
                MAX(updated_at) AS updated_at
            FROM image_embedding_vectors
            GROUP BY model_name
            ORDER BY model_name ASC
            """
        ).fetchall()
    return rows


def delete_embedding_vectors_not_in(db_path: Path, model_name: str, keep_document_ids: set[str]) -> int:
    with connect(db_path) as conn:
        if not keep_document_ids:
            cursor = conn.execute("DELETE FROM embedding_vectors WHERE model_name = ?", (model_name,))
        else:
            placeholders = ",".join("?" for _ in keep_document_ids)
            cursor = conn.execute(
                f"DELETE FROM embedding_vectors WHERE model_name = ? AND document_id NOT IN ({placeholders})",
                (model_name, *tuple(sorted(keep_document_ids))),
            )
        return int(cursor.rowcount or 0)


def upsert_image_embedding_vector(
    db_path: Path,
    media_id: str,
    model_name: str,
    source_hash: str,
    dimensions: int,
    vector_blob: bytes,
) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO image_embedding_vectors (
                media_id,
                model_name,
                source_hash,
                dimensions,
                vector_blob
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(media_id, model_name) DO UPDATE SET
                source_hash = excluded.source_hash,
                dimensions = excluded.dimensions,
                vector_blob = excluded.vector_blob,
                updated_at = CURRENT_TIMESTAMP
            """,
            (media_id, model_name, source_hash, dimensions, vector_blob),
        )


def count_image_embedding_vectors(db_path: Path, model_name: str | None = None) -> int:
    with connect(db_path) as conn:
        if model_name is None:
            row = conn.execute("SELECT COUNT(*) AS count FROM image_embedding_vectors").fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) AS count FROM image_embedding_vectors WHERE model_name = ?",
                (model_name,),
            ).fetchone()
    return int(row["count"])


def get_image_embedding_vector_state(db_path: Path, model_name: str) -> dict[str, str]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT media_id, source_hash FROM image_embedding_vectors WHERE model_name = ?",
            (model_name,),
        ).fetchall()
    return {str(row["media_id"]): str(row["source_hash"]) for row in rows}


def delete_image_embedding_vectors_not_in(db_path: Path, model_name: str, keep_media_ids: set[str]) -> int:
    with connect(db_path) as conn:
        if not keep_media_ids:
            cursor = conn.execute("DELETE FROM image_embedding_vectors WHERE model_name = ?", (model_name,))
        else:
            placeholders = ",".join("?" for _ in keep_media_ids)
            cursor = conn.execute(
                f"DELETE FROM image_embedding_vectors WHERE model_name = ? AND media_id NOT IN ({placeholders})",
                (model_name, *tuple(sorted(keep_media_ids))),
            )
        return int(cursor.rowcount or 0)
