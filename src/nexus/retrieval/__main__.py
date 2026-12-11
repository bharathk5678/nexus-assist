"""`make retrieval-check`: recall@k per category over the answerable golden questions, at two
levels: the right document, and the exact clause (the one that holds the answer)."""

import json
from collections import defaultdict

from nexus.ingestion.detect import detect_changes
from nexus.ingestion.pipeline import build_components
from nexus.models import make_models
from nexus.retrieval.reranker import make_reranker
from nexus.retrieval.retriever import HybridRetriever
from nexus.settings import get_settings


def main() -> int:
    settings = get_settings()
    parts = build_components(settings)
    for job in detect_changes(settings.data_dir / "policies"):
        parts.queue.enqueue(job)
    parts.worker.run()
    if parts.queue.dead_letters():
        print("Ingestion dead-lettered jobs; aborting.")
        return 1

    retriever = HybridRetriever(
        embedder=parts.worker.embedder,
        vectors=parts.vectors,
        keywords=parts.keywords,
        docs=parts.docs,
        reranker=make_reranker(settings.reranker_backend, make_models(settings).small),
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
        results = retriever.retrieve(q["question"], q["asker_group"])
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
    if misses:
        print("Clause misses:")
        for m in misses:
            print(f"  {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
