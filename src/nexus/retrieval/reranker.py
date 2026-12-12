"""Rerankers read the question and a chunk together and return one relevance score per chunk."""

import json
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol

from nexus.ingestion.models import Chunk
from nexus.ingestion.text import tokenize
from nexus.models.interface import LLM, ModelError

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


RERANK_SYSTEM = (
    "You judge which policy clauses directly answer a question. Score every clause from 0 to 10: "
    "10 states the answer, 5 is related but does not give the answer, 0 is unrelated. "
    'Reply with JSON only, a list like [{"id": 1, "score": 7}, ...] covering every id.'
)


class LLMReranker:
    """One model call scores all candidates together; scores are 0-10 divided by 10.

    Cheaper than one call per clause, and the model sees the competing clauses side by side,
    which is what the lexical scorer cannot do. If the call or the reply fails, the fallback
    (lexical) scores are used so a model outage never takes retrieval down.
    """

    def __init__(self, llm: LLM, fallback: Reranker | None = None) -> None:
        self._llm = llm
        self._fallback = fallback or LexicalOverlapReranker()
        self.fallbacks = 0  # how many times the fallback was used, for tests and logs

    def score(self, question: str, chunks: Sequence[Chunk]) -> list[float]:
        if not chunks:
            return []
        listing = "\n".join(
            f"{i}. [{c.doc_id} {c.clause_no}] {c.text}" for i, c in enumerate(chunks, 1)
        )
        user = f"Question: {question}\n\nClauses:\n{listing}"
        try:
            reply = self._llm.generate(RERANK_SYSTEM, user, 30 * len(chunks) + 50).text
            return _parse_scores(reply, len(chunks))
        except (ModelError, ValueError):
            self.fallbacks += 1
            return self._fallback.score(question, chunks)


DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """A local encoder that reads question and clause together and returns one logit per pair.

    No network at query time and no tokens spent: latency is CPU time on 20 short pairs. The
    model (a sentence-transformers CrossEncoder) loads on first use so importing this module and
    running the tests never needs torch. Logits go through a sigmoid to land in 0-1.
    """

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER, model: Any | None = None) -> None:
        self._model_name = model_name
        self._model = model

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "NEXUS_RERANKER_BACKEND=cross_encoder needs: pip install -e '.[encoder]'"
                ) from exc
            self._model = CrossEncoder(self._model_name)
        return self._model

    def warm_up(self) -> None:
        """Load the model now, so the first request does not pay for it."""
        self._load()

    def score(self, question: str, chunks: Sequence[Chunk]) -> list[float]:
        if not chunks:
            return []
        pairs = [(question, f"{c.doc_id} {c.clause_no}: {c.text}") for c in chunks]
        logits = self._load().predict(pairs, show_progress_bar=False)
        return [1 / (1 + math.exp(-float(x))) for x in logits]


def _parse_scores(reply: str, n: int) -> list[float]:
    """Take the first JSON list in the reply whose items are {"id", "score"} objects."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", reply):
        try:
            rows, _ = decoder.raw_decode(reply[match.start() :])
            by_id = {int(r["id"]): float(r["score"]) for r in rows}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue  # not the list we want, e.g. a "[HL-101 2.2]" citation in prose
        if set(by_id) != set(range(1, n + 1)):
            raise ValueError("reranker reply does not cover every clause")
        return [min(max(by_id[i], 0.0), 10.0) / 10 for i in range(1, n + 1)]
    raise ValueError("no score list in reranker reply")


def make_reranker(backend: str, llm: LLM | None = None, *, encoder_model: str = "") -> Reranker:
    if backend == "cross_encoder":
        return CrossEncoderReranker(encoder_model or DEFAULT_CROSS_ENCODER)
    if backend == "llm":
        if llm is None:
            raise ValueError("NEXUS_RERANKER_BACKEND=llm needs a model")
        return LLMReranker(llm)
    return LexicalOverlapReranker()
