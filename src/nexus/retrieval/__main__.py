"""`make retrieval-check`: recall@k per category over the answerable golden questions, at two
levels: the right document, and the exact clause (the one that holds the answer)."""

import json
import time
from collections import defaultdict
from collections.abc import Sequence

from nexus.ingestion.detect import detect_changes
from nexus.ingestion.models import Chunk
from nexus.ingestion.pipeline import build_components
from nexus.ingestion.scope import MetadataFilter
from nexus.models import make_models
from nexus.orchestrator.nodes import today
from nexus.retrieval.reranker import CrossEncoderReranker, Reranker, make_reranker
from nexus.retrieval.retriever import HybridRetriever
from nexus.settings import get_settings, policy_folders


class TimedReranker:
    """Wraps a reranker and records how long each score() call takes, in milliseconds."""

    def __init__(self, inner: Reranker) -> None:
        self._inner = inner
        self.ms: list[float] = []

    def score(self, question: str, chunks: Sequence[Chunk]) -> list[float]:
        start = time.perf_counter()
        out = self._inner.score(question, chunks)
        self.ms.append((time.perf_counter() - start) * 1000)
        return out


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def main() -> int:
    settings = get_settings()
    parts = build_components(settings)
    for folder in policy_folders(settings):
        for job in detect_changes(folder):
            parts.queue.enqueue(job)
    parts.worker.run()
    if parts.queue.dead_letters():
        print("Ingestion dead-lettered jobs; aborting.")
        return 1

    inner = make_reranker(
        settings.reranker_backend,
        make_models(settings).small,
        encoder_model=settings.cross_encoder_model,
    )
    if isinstance(inner, CrossEncoderReranker):
        inner.warm_up()  # model load is a one-time cost, kept out of the per-call timing
    reranker = TimedReranker(inner)
    retriever = HybridRetriever(
        embedder=parts.worker.embedder,
        vectors=parts.vectors,
        keywords=parts.keywords,
        docs=parts.docs,
        reranker=reranker,
        candidates=settings.retrieval_candidates,
        top_k=settings.retrieval_top_k,
    )
    lines = (settings.data_dir / settings.golden_file).read_text(encoding="utf-8").splitlines()
    questions = [json.loads(ln) for ln in lines if ln.strip()]

    hits: dict[str, int] = defaultdict(int)
    clause_hits: dict[str, int] = defaultdict(int)
    totals: dict[str, int] = defaultdict(int)
    misses: list[str] = []
    for q in questions:
        if not q.get("answerable", True):
            continue
        where = MetadataFilter(state=q.get("state"), as_of=settings.as_of_date or today())
        results = retriever.retrieve(q["question"], q["asker_group"], where=where)
        found = q["source_doc_id"] in {r.doc_id for r in results}
        exact = (q["source_doc_id"], q["source_clause"]) in {
            (r.doc_id, r.clause_no) for r in results
        }
        totals[q["category"]] += 1
        hits[q["category"]] += found
        clause_hits[q["category"]] += exact
        if not exact:
            got = ", ".join(f"{r.doc_id} {r.clause_no}" for r in results)
            misses.append(
                f"{q['id']} wanted {q['source_doc_id']} {q['source_clause']}"
                f" ({'doc found' if found else 'doc missed'}); got {got}"
            )

    k = settings.retrieval_top_k
    print(f"{'category':<14}{'n':>3}  doc@{k}  clause@{k}")
    for category in sorted(totals):
        n = totals[category]
        print(f"{category:<14}{n:>3}  {hits[category] / n:6.2f}  {clause_hits[category] / n:8.2f}")
    n = sum(totals.values())
    doc_rate, clause_rate = sum(hits.values()) / n, sum(clause_hits.values()) / n
    print(f"{'overall':<14}{n:>3}  {doc_rate:6.2f}  {clause_rate:8.2f}")
    if reranker.ms:
        print(
            f"rerank latency ({settings.reranker_backend}, {settings.retrieval_candidates} "
            f"candidates): p50 {_percentile(reranker.ms, 0.5):.0f} ms, "
            f"p95 {_percentile(reranker.ms, 0.95):.0f} ms, over {len(reranker.ms)} calls"
        )
    if misses:
        print("Clause misses:")
        for m in misses:
            print(f"  {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
