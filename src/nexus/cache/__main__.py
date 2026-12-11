"""`make cache-check`: wrong-hit rate over near-miss question pairs at the configured threshold."""

import json
import math

from nexus.cache.memory import InMemorySemanticCache
from nexus.ingestion.embedders import make_embedder
from nexus.settings import get_settings


def main() -> int:
    settings = get_settings()
    pairs = json.loads((settings.data_dir / "cache_pairs.json").read_text(encoding="utf-8"))
    embedder = make_embedder(
        settings.embedder_backend,
        model=settings.openai_embedding_model,
        dimensions=settings.openai_embedding_dimensions,
    )
    threshold = settings.cache_similarity_threshold

    def similarity(a: str, b: str) -> float:
        va, vb = embedder.embed([a, b])
        return sum(x * y for x, y in zip(va, vb, strict=True)) / (
            math.sqrt(sum(x * x for x in va)) * math.sqrt(sum(y * y for y in vb))
        )

    def wrong_hit(a: str, b: str) -> bool:
        cache = InMemorySemanticCache(lambda _doc: 1, threshold=threshold)
        cache.store(embedder.embed([a])[0], "cached answer", "retail", ["DOC"], ttl=60)
        return cache.lookup(embedder.embed([b])[0], "retail") is not None

    near = [(p, similarity(p["a"], p["b"])) for p in pairs["near_misses"]]
    para = [(p, similarity(p["a"], p["b"])) for p in pairs["paraphrases"]]

    print(f"embedder={settings.embedder_backend}  threshold={threshold}")
    print("Near-miss pairs (these must NOT hit):")
    for p, sim in near:
        flag = "WRONG HIT" if wrong_hit(p["a"], p["b"]) else "miss (ok)"
        print(f"  {sim:.3f}  {flag:<10} {p['why']}")
    wrong = sum(wrong_hit(p["a"], p["b"]) for p, _ in near)
    print(f"Wrong-hit rate: {wrong}/{len(near)} = {wrong / len(near):.0%}")
    right = sum(sim >= threshold for _, sim in para)
    print(f"Paraphrase hit rate (should hit): {right}/{len(para)} = {right / len(para):.0%}")

    print("Threshold sweep (wrong-hit rate / paraphrase hit rate):")
    for t in (0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95):
        w = sum(sim >= t for _, sim in near) / len(near)
        h = sum(sim >= t for _, sim in para) / len(para)
        print(f"  {t:.2f}  wrong {w:.0%}  paraphrase {h:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
