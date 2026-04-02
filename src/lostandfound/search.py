from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .db import connect
from .models import BookmarkEmbeddingDocument, BookmarkRecord


@dataclass
class SearchHit:
    score: float
    document: BookmarkEmbeddingDocument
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
