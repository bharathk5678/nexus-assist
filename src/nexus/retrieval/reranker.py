"""Rerankers read the question and a chunk together and return one relevance score per chunk."""

from collections.abc import Sequence
from typing import Protocol

from nexus.ingestion.models import Chunk
from nexus.ingestion.text import tokenize

_STOP = frozenset(
    {
        *("a", "an", "the", "is", "are", "of", "to", "for", "and", "or", "in", "on"),
        *("be", "it", "what", "how", "when", "does", "do", "can", "there", "any", "at"),
        *("by", "with"),
    }
)


class Reranker(Protocol):
    def score(self, question: str, chunks: Sequence[Chunk]) -> list[float]: ...


def _stem(token: str) -> str:
    if token[0].isdigit() or len(token) <= 4:
        return token
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _terms(text: str) -> list[str]:
    return [_stem(t) for t in tokenize(text) if t not in _STOP]


class LexicalOverlapReranker:
    """Deterministic cross scorer: unigram and bigram overlap of question and chunk.

    The chunk is read together with its doc id, so a question naming "HL-204" can match.
    """

    def score(self, question: str, chunks: Sequence[Chunk]) -> list[float]:
        q = _terms(question)
        q_uni, q_bi = set(q), set(zip(q, q[1:], strict=False))
        scores = []
        for chunk in chunks:
            c = _terms(f"{chunk.doc_id} {chunk.text}")
            uni = len(q_uni & set(c)) / len(q_uni) if q_uni else 0.0
            bi = len(q_bi & set(zip(c, c[1:], strict=False))) / len(q_bi) if q_bi else 0.0
            scores.append(0.7 * uni + 0.3 * bi)
        return scores


class BgeReranker:
    """BAAI/bge-reranker-base cross-encoder. Install with `pip install -e ".[bge]"`."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError('sentence-transformers missing: pip install -e ".[bge]"') from exc
        self._model = CrossEncoder(model_name)

    def score(self, question: str, chunks: Sequence[Chunk]) -> list[float]:
        pairs = [(question, f"{c.doc_id} {c.text}") for c in chunks]
        return [float(s) for s in self._model.predict(pairs)]


def make_reranker(backend: str) -> Reranker:
    return BgeReranker() if backend == "bge" else LexicalOverlapReranker()
