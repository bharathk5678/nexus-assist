"""Reciprocal rank fusion: score = sum over result lists of 1 / (k + rank), rank from 1."""

from collections.abc import Sequence

from nexus.ingestion.models import Hit
from nexus.retrieval.models import Fused

RRF_K = 60


def reciprocal_rank_fusion(
    vector_hits: Sequence[Hit], keyword_hits: Sequence[Hit], k: int = RRF_K
) -> list[Fused]:
    scores: dict[str, float] = {}
    chunks = {}
    ranks: dict[str, dict[str, tuple[int, float]]] = {}
    for source, hits in (("vector", vector_hits), ("keyword", keyword_hits)):
        for rank, hit in enumerate(hits, start=1):
            cid = hit.chunk.chunk_id
            chunks[cid] = hit.chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(cid, {})[source] = (rank, hit.score)
    fused = []
    for cid, score in scores.items():
        v, kw = ranks[cid].get("vector"), ranks[cid].get("keyword")
        fused.append(
            Fused(
                chunks[cid],
                score,
                v[0] if v else None,
                kw[0] if kw else None,
                v[1] if v else None,
                kw[1] if kw else None,
            )
        )
    return sorted(fused, key=lambda f: (-f.rrf_score, f.chunk.chunk_id))
