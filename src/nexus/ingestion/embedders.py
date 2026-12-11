"""Embedders: a deterministic local hashing embedder (default) and an optional real model."""

import hashlib
import math
import os
from collections.abc import Sequence
from typing import Any

from nexus.ingestion.interfaces import Embedder, Vector
from nexus.ingestion.text import tokenize


class HashingEmbedder:
    """Signed feature hashing of tokens into `dim` buckets, L2-normalised. No downloads."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> Vector:
        vec = [0.0] * self.dim
        for token in tokenize(text):
            n = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
            vec[n % self.dim] += 1.0 if (n >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm else vec


class SentenceTransformerEmbedder:
    """BAAI/bge-small-en-v1.5 via sentence-transformers. Install with `pip install -e ".[bge]"`."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError('sentence-transformers missing: pip install -e ".[bge]"') from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return self._model.encode(list(texts), normalize_embeddings=True).tolist()


class EmbeddingError(RuntimeError):
    """An embedding call failed. The message carries the error type only, never the text."""


class OpenAIEmbedder:
    """OpenAI text-embedding-3-small (1536 dimensions by default). Install with
    `pip install -e ".[openai]"`; the key comes from OPENAI_API_KEY in the environment.

    Text leaves the machine: policy clauses at ingestion, and every question at query time (the
    semantic cache embeds each one). Fine for the invented corpus; a real deployment needs a
    data-governance decision first."""

    BATCH = 64

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimensions: int | None = None,
        timeout_s: float = 30.0,
        client: Any | None = None,
    ) -> None:
        if client is None:
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError(
                    "NEXUS_EMBEDDER_BACKEND=openai needs OPENAI_API_KEY in the environment"
                )
            try:
                import openai
            except ImportError as exc:
                raise RuntimeError('openai missing: pip install -e ".[openai]"') from exc
            client = openai.OpenAI(timeout=timeout_s, max_retries=0)
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self.dim = dimensions or _OPENAI_DIMS.get(model, 1536)

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        out: list[Vector] = []
        items = list(texts)
        for start in range(0, len(items), self.BATCH):
            batch = items[start : start + self.BATCH]
            extra = {"dimensions": self._dimensions} if self._dimensions else {}
            try:
                response = self._client.embeddings.create(model=self._model, input=batch, **extra)
            except Exception as exc:
                raise EmbeddingError(f"{self._model}: {type(exc).__name__}") from exc
            rows = sorted(response.data, key=lambda d: d.index)
            if len(rows) != len(batch) or any(len(r.embedding) != self.dim for r in rows):
                raise EmbeddingError(f"{self._model}: unexpected response shape")
            out.extend(_unit(list(r.embedding)) for r in rows)
        return out


_OPENAI_DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}


def _unit(vec: list[float]) -> Vector:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


def make_embedder(
    backend: str, *, model: str = "text-embedding-3-small", dimensions: int | None = None
) -> Embedder:
    if backend == "bge":
        return SentenceTransformerEmbedder()
    if backend == "openai":
        return OpenAIEmbedder(model=model, dimensions=dimensions)
    return HashingEmbedder(dim=256)
