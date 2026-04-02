from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterator

import mlx.core as mx
import numpy as np
from mlx_embeddings import load

from .models import BookmarkEmbeddingDocument


DEFAULT_EMBED_MODEL = "mlx-community/Qwen3-VL-Embedding-2B-4bit"
DEFAULT_EMBED_INSTRUCTION = "Represent the user's input."


@dataclass
class EmbeddingBatch:
    document_ids: list[str]
    source_hashes: list[str]
    vectors: np.ndarray


class MlxEmbeddingProvider:
    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL) -> None:
        self.model_name = model_name
        self._model = None
        self._processor = None

    def load(self) -> None:
        if self._model is None or self._processor is None:
            self._model, self._processor = load(self.model_name)

    def embed_documents(
        self,
        documents: list[BookmarkEmbeddingDocument],
        batch_size: int = 4,
    ) -> Iterator[EmbeddingBatch]:
        self.load()
        if not documents:
            return
        for start in range(0, len(documents), batch_size):
            chunk = documents[start : start + batch_size]
            texts = [document.content_text for document in chunk]
            vectors = self._embed_texts(texts)
            yield EmbeddingBatch(
                document_ids=[document.document_id for document in chunk],
                source_hashes=[document.source_hash for document in chunk],
                vectors=vectors,
            )

    def embed_query(self, query_text: str) -> np.ndarray:
        self.load()
        vector = self._embed_texts([query_text])
        return vector[0]

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        prepared = [self._prepare_text(text) for text in texts]
        encoded = self._processor.tokenizer(
            prepared,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=getattr(self._processor, "embedding_max_length", 8192),
        )
        output = self._model(
            input_ids=mx.array(encoded["input_ids"]),
            attention_mask=mx.array(encoded["attention_mask"]),
        )
        vectors = np.asarray(output.text_embeds, dtype=np.float32)
        return _l2_normalize(vectors)

    def _prepare_text(self, text: str) -> str:
        stripped = text.strip()
        if not stripped:
            stripped = "(empty)"
        return f"{DEFAULT_EMBED_INSTRUCTION}\n\n{stripped}"


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return vectors / norms
