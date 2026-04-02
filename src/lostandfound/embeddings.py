from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterator

import mlx.core as mx
import numpy as np
from mlx_embeddings import load
from transformers import Qwen3VLProcessor

from .models import BookmarkEmbeddingDocument, ImageEmbeddingItem


DEFAULT_EMBED_MODEL = "mlx-community/Qwen3-VL-Embedding-2B-4bit"
DEFAULT_EMBED_INSTRUCTION = "Represent the user's input."
DEFAULT_IMAGE_EMBED_INSTRUCTION = "Represent the bookmarked image for retrieval."
TEXT_DOCUMENT_PREP_VERSION = "text-doc-generic-instruction-v2"
IMAGE_DOCUMENT_PREP_VERSION = "image-doc-retrieval-instruction-v1"
MIXED_DOCUMENT_PREP_VERSION = "mixed-doc-multi-image-v2"


@dataclass
class EmbeddingBatch:
    document_ids: list[str]
    source_hashes: list[str]
    vectors: np.ndarray


@dataclass
class ImageEmbeddingBatch:
    media_ids: list[str]
    source_hashes: list[str]
    vectors: np.ndarray


@dataclass
class MixedEmbeddingBatch:
    document_ids: list[str]
    source_hashes: list[str]
    vectors: np.ndarray


class MlxEmbeddingProvider:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        *,
        image_min_pixels: int | None = None,
        image_max_pixels: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.image_min_pixels = image_min_pixels
        self.image_max_pixels = image_max_pixels
        self._model = None
        self._processor = None
        self._multimodal_processor = None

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
                source_hashes=[self.text_vector_source_hash(document.source_hash) for document in chunk],
                vectors=vectors,
            )

    def embed_query(self, query_text: str) -> np.ndarray:
        self.load()
        vector = self._embed_texts([query_text])
        return vector[0]

    def embed_mixed_query(self, query_text: str) -> np.ndarray:
        self.load()
        self._load_multimodal_processor()
        vector = self._embed_multimodal_texts([query_text])
        return vector[0]

    def embed_images(
        self,
        items: list[ImageEmbeddingItem],
        local_paths: list[str],
        batch_size: int = 2,
    ) -> Iterator[ImageEmbeddingBatch]:
        self.load()
        self._load_multimodal_processor()
        if not items:
            return
        for start in range(0, len(items), batch_size):
            chunk_items = items[start : start + batch_size]
            chunk_paths = local_paths[start : start + batch_size]
            vectors = self._embed_image_paths(chunk_paths)
            yield ImageEmbeddingBatch(
                media_ids=[item.media_id for item in chunk_items],
                source_hashes=[self.image_vector_source_hash(item.source_hash) for item in chunk_items],
                vectors=vectors,
            )

    def embed_mixed_documents(
        self,
        documents: list[BookmarkEmbeddingDocument],
        image_paths_per_document: list[list[str]],
        batch_size: int = 4,
    ) -> Iterator[MixedEmbeddingBatch]:
        self.load()
        self._load_multimodal_processor()
        if not documents:
            return
        for start in range(0, len(documents), batch_size):
            chunk_docs = documents[start : start + batch_size]
            chunk_paths = image_paths_per_document[start : start + batch_size]
            vectors = self._embed_mixed_text_and_images(
                [document.content_text for document in chunk_docs],
                chunk_paths,
            )
            yield MixedEmbeddingBatch(
                document_ids=[document.document_id for document in chunk_docs],
                source_hashes=[self.mixed_vector_source_hash(document.source_hash) for document in chunk_docs],
                vectors=vectors,
            )

    def text_vector_source_hash(self, source_hash: str) -> str:
        return f"{source_hash}:{TEXT_DOCUMENT_PREP_VERSION}"

    def image_vector_source_hash(self, source_hash: str) -> str:
        return f"{source_hash}:{IMAGE_DOCUMENT_PREP_VERSION}:{self.image_min_pixels}:{self.image_max_pixels}"

    def mixed_vector_source_hash(self, source_hash: str) -> str:
        return f"{source_hash}:{MIXED_DOCUMENT_PREP_VERSION}:{self.image_min_pixels}:{self.image_max_pixels}"

    def _embed_texts(
        self,
        texts: list[str],
    ) -> np.ndarray:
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

    def _embed_image_paths(self, image_paths: list[str]) -> np.ndarray:
        conversations = []
        for image_path in image_paths:
            conversations.append(
                [
                    {"role": "system", "content": [{"type": "text", "text": DEFAULT_IMAGE_EMBED_INSTRUCTION}]},
                    {"role": "user", "content": [{"type": "image", "image": image_path}]},
                ]
            )
        prompts = self._multimodal_processor.apply_chat_template(
            conversations,
            tokenize=False,
            add_generation_prompt=True,
        )
        processor_kwargs = {
            "text": prompts,
            "images": image_paths,
            "return_tensors": "np",
            "padding": True,
        }
        if self.image_min_pixels is not None:
            processor_kwargs["min_pixels"] = self.image_min_pixels
        if self.image_max_pixels is not None:
            processor_kwargs["max_pixels"] = self.image_max_pixels
        inputs = self._multimodal_processor(**processor_kwargs)
        converted = {key: mx.array(value) if hasattr(value, "shape") else value for key, value in inputs.items()}
        output = self._model(**converted)
        vectors = np.asarray(output.text_embeds, dtype=np.float32)
        return _l2_normalize(vectors)

    def _embed_multimodal_texts(self, texts: list[str]) -> np.ndarray:
        conversations = []
        for text in texts:
            prepared = self._prepare_text(text)
            conversations.append(
                [
                    {"role": "system", "content": [{"type": "text", "text": DEFAULT_EMBED_INSTRUCTION}]},
                    {"role": "user", "content": [{"type": "text", "text": prepared}]},
                ]
            )
        prompts = self._multimodal_processor.apply_chat_template(
            conversations,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._multimodal_processor(
            text=prompts,
            return_tensors="np",
            padding=True,
        )
        converted = {key: mx.array(value) if hasattr(value, "shape") else value for key, value in inputs.items()}
        output = self._model(**converted)
        vectors = np.asarray(output.text_embeds, dtype=np.float32)
        return _l2_normalize(vectors)

    def _embed_mixed_text_and_images(self, texts: list[str], image_paths_per_document: list[list[str]]) -> np.ndarray:
        results: list[np.ndarray | None] = [None] * len(texts)

        text_only_indices = [index for index, paths in enumerate(image_paths_per_document) if not paths]
        if text_only_indices:
            text_only_vectors = self._embed_multimodal_texts([texts[index] for index in text_only_indices])
            for offset, index in enumerate(text_only_indices):
                results[index] = text_only_vectors[offset]

        image_indices = [index for index, paths in enumerate(image_paths_per_document) if paths]
        if image_indices:
            conversations = []
            image_batch_paths: list[list[str]] = []
            for index in image_indices:
                prepared = self._prepare_text(texts[index])
                image_paths = image_paths_per_document[index]
                image_batch_paths.append(image_paths)
                content = [{"type": "image", "image": image_path} for image_path in image_paths]
                content.append({"type": "text", "text": prepared})
                conversations.append(
                    [
                        {"role": "system", "content": [{"type": "text", "text": DEFAULT_IMAGE_EMBED_INSTRUCTION}]},
                        {"role": "user", "content": content},
                    ]
                )
            prompts = self._multimodal_processor.apply_chat_template(
                conversations,
                tokenize=False,
                add_generation_prompt=True,
            )
            processor_kwargs = {
                "text": prompts,
                "images": image_batch_paths,
                "return_tensors": "np",
                "padding": True,
            }
            if self.image_min_pixels is not None:
                processor_kwargs["min_pixels"] = self.image_min_pixels
            if self.image_max_pixels is not None:
                processor_kwargs["max_pixels"] = self.image_max_pixels
            inputs = self._multimodal_processor(**processor_kwargs)
            converted = {key: mx.array(value) if hasattr(value, "shape") else value for key, value in inputs.items()}
            output = self._model(**converted)
            image_vectors = _l2_normalize(np.asarray(output.text_embeds, dtype=np.float32))
            for offset, index in enumerate(image_indices):
                results[index] = image_vectors[offset]

        return np.vstack([vector for vector in results if vector is not None]).astype(np.float32)

    def _prepare_text(self, text: str) -> str:
        stripped = text.strip()
        if not stripped:
            stripped = "(empty)"
        return f"{DEFAULT_EMBED_INSTRUCTION}\n\n{stripped}"

    def _load_multimodal_processor(self) -> None:
        if self._multimodal_processor is not None:
            return
        repo = _official_processor_repo(self.model_name)
        self._multimodal_processor = Qwen3VLProcessor.from_pretrained(repo)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return vectors / norms


def _official_processor_repo(model_name: str) -> str:
    if "Qwen3-VL-Embedding-2B" in model_name:
        return "Qwen/Qwen3-VL-Embedding-2B"
    if "Qwen3-VL-Embedding-8B" in model_name:
        return "Qwen/Qwen3-VL-Embedding-8B"
    return "Qwen/Qwen3-VL-Embedding-2B"
