from __future__ import annotations

import json
from dataclasses import dataclass
from collections import defaultdict

import numpy as np

from .db import connect
from .models import BookmarkEmbeddingDocument, BookmarkRecord, ImageEmbeddingItem


@dataclass
class SearchHit:
    score: float
    document: BookmarkEmbeddingDocument
    bookmark: BookmarkRecord


@dataclass
class ImageSearchHit:
    score: float
    item: ImageEmbeddingItem
    bookmark: BookmarkRecord


def load_search_index(db_path, model_name: str) -> tuple[list[BookmarkEmbeddingDocument], list[BookmarkRecord], np.ndarray]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                ed.payload_json AS document_payload,
                b.payload_json AS bookmark_payload,
                ev.vector_blob AS vector_blob,
                ev.dimensions AS dimensions
            FROM embedding_vectors ev
            JOIN embedding_documents ed
              ON ed.document_id = ev.document_id
            JOIN bookmarks b
              ON b.bookmark_id = ed.bookmark_id
            WHERE ev.model_name = ?
            ORDER BY ev.rowid DESC
            """,
            (model_name,),
        ).fetchall()

    documents: list[BookmarkEmbeddingDocument] = []
    bookmarks: list[BookmarkRecord] = []
    vectors: list[np.ndarray] = []
    for row in rows:
        dimensions = int(row["dimensions"])
        vector = np.frombuffer(row["vector_blob"], dtype=np.float32, count=dimensions)
        documents.append(BookmarkEmbeddingDocument.model_validate(json.loads(row["document_payload"])))
        bookmarks.append(BookmarkRecord.model_validate(json.loads(row["bookmark_payload"])))
        vectors.append(vector)

    if not vectors:
        return documents, bookmarks, np.zeros((0, 0), dtype=np.float32)

    matrix = np.vstack(vectors).astype(np.float32)
    return documents, bookmarks, matrix


def load_image_search_index(db_path, model_name: str) -> tuple[list[ImageEmbeddingItem], list[BookmarkRecord], np.ndarray]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                ii.payload_json AS item_payload,
                b.payload_json AS bookmark_payload,
                iv.vector_blob AS vector_blob,
                iv.dimensions AS dimensions
            FROM image_embedding_vectors iv
            JOIN image_embedding_items ii
              ON ii.media_id = iv.media_id
            JOIN bookmarks b
              ON b.bookmark_id = ii.bookmark_id
            WHERE iv.model_name = ?
            ORDER BY iv.rowid DESC
            """,
            (model_name,),
        ).fetchall()

    items: list[ImageEmbeddingItem] = []
    bookmarks: list[BookmarkRecord] = []
    vectors: list[np.ndarray] = []
    for row in rows:
        dimensions = int(row["dimensions"])
        vector = np.frombuffer(row["vector_blob"], dtype=np.float32, count=dimensions)
        items.append(ImageEmbeddingItem.model_validate(json.loads(row["item_payload"])))
        bookmarks.append(BookmarkRecord.model_validate(json.loads(row["bookmark_payload"])))
        vectors.append(vector)

    if not vectors:
        return items, bookmarks, np.zeros((0, 0), dtype=np.float32)

    matrix = np.vstack(vectors).astype(np.float32)
    return items, bookmarks, matrix


def exact_search(
    query_vector: np.ndarray,
    documents: list[BookmarkEmbeddingDocument],
    bookmarks: list[BookmarkRecord],
    matrix: np.ndarray,
    top_k: int = 10,
) -> list[SearchHit]:
    if matrix.size == 0:
        return []
    scores = matrix @ query_vector.astype(np.float32)
    top_k = max(1, min(top_k, len(scores)))
    indices = np.argpartition(scores, -top_k)[-top_k:]
    indices = indices[np.argsort(scores[indices])[::-1]]
    hits: list[SearchHit] = []
    for index in indices:
        hits.append(
            SearchHit(
                score=float(scores[index]),
                document=documents[index],
                bookmark=bookmarks[index],
            )
        )
    return hits


def exact_image_search(
    query_vector: np.ndarray,
    items: list[ImageEmbeddingItem],
    bookmarks: list[BookmarkRecord],
    matrix: np.ndarray,
    top_k: int = 10,
) -> list[ImageSearchHit]:
    if matrix.size == 0:
        return []
    scores = matrix @ query_vector.astype(np.float32)
    top_k = max(1, min(top_k, len(scores)))
    indices = np.argpartition(scores, -top_k)[-top_k:]
    indices = indices[np.argsort(scores[indices])[::-1]]
    hits: list[ImageSearchHit] = []
    for index in indices:
        hits.append(
            ImageSearchHit(
                score=float(scores[index]),
                item=items[index],
                bookmark=bookmarks[index],
            )
        )
    return hits


def fuse_bookmark_hits(
    *,
    text_hits: list[SearchHit],
    image_hits: list[ImageSearchHit],
    top_k: int,
    text_weight: float = 0.75,
    image_weight: float = 0.25,
) -> list[dict]:
    merged: dict[str, dict] = {}

    for hit in text_hits:
        entry = merged.setdefault(
            hit.bookmark.bookmark_id,
            {
                "bookmark": hit.bookmark,
                "text_score": 0.0,
                "image_score": 0.0,
                "best_image_item": None,
            },
        )
        entry["text_score"] = max(entry["text_score"], hit.score)

    for hit in image_hits:
        entry = merged.setdefault(
            hit.bookmark.bookmark_id,
            {
                "bookmark": hit.bookmark,
                "text_score": 0.0,
                "image_score": 0.0,
                "best_image_item": None,
            },
        )
        if hit.score > entry["image_score"]:
            entry["image_score"] = hit.score
            entry["best_image_item"] = hit.item

    fused = []
    for bookmark_id, entry in merged.items():
        has_text = entry["text_score"] > 0.0
        has_image = entry["image_score"] > 0.0
        if has_text and has_image:
            final_score = entry["text_score"] * text_weight + entry["image_score"] * image_weight
        elif has_text:
            final_score = entry["text_score"]
        else:
            final_score = entry["image_score"]
        fused.append(
            {
                "bookmark_id": bookmark_id,
                "bookmark": entry["bookmark"],
                "score": final_score,
                "text_score": entry["text_score"],
                "image_score": entry["image_score"],
                "best_image_item": entry["best_image_item"],
            }
        )

    fused.sort(key=lambda item: item["score"], reverse=True)
    return fused[:top_k]

