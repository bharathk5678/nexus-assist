"""Build a ready orchestrator: ingest the policies into memory, wire the default components."""

from nexus.customer.services import CustomerServices, make_customer_services
from nexus.ingestion.detect import detect_changes
from nexus.ingestion.pipeline import Components, build_components
from nexus.models.factory import ModelSet, make_models
from nexus.observability.metrics import Metrics
from nexus.observability.setup import make_stats_client
from nexus.orchestrator.nodes import Deps
from nexus.orchestrator.orchestrator import Orchestrator
from nexus.quality.gate import FaithfulnessGate, QualityGate
from nexus.retrieval.reranker import CrossEncoderReranker, make_reranker
from nexus.retrieval.retriever import HybridRetriever
from nexus.routing.budget import ContextAssembler
from nexus.routing.router import RuleRouter
from nexus.settings import Settings, policy_folders


class CorpusError(RuntimeError):
    pass


def ingest_corpus(settings: Settings, parts: Components) -> None:
    """Ingest data/policies into the given components; refuse to start with a broken corpus."""
    folders = policy_folders(settings)
    jobs = [job for folder in folders for job in detect_changes(folder)]
    if not jobs:
        raise CorpusError(f"no policy documents found in {folders[0].resolve()}")
    for job in jobs:
        parts.queue.enqueue(job)
    parts.worker.run()
    dead = parts.queue.dead_letters()
    if dead:
        raise CorpusError("ingestion dead-lettered: " + "; ".join(d.reason for d in dead))


def build_orchestrator(
    settings: Settings,
    *,
    parts: Components | None = None,
    models: ModelSet | None = None,
    gate: QualityGate | None = None,
    metrics: Metrics | None = None,
    customer: CustomerServices | None = None,
) -> Orchestrator:
    """Defaults are all in-memory and fake. Pass `parts` to reuse already-ingested components."""
    if parts is None:
        parts = build_components(settings)
        ingest_corpus(settings, parts)
    embedder = parts.worker.embedder
    models = models or make_models(settings)
    reranker = make_reranker(
        settings.reranker_backend, models.small, encoder_model=settings.cross_encoder_model
    )
    if isinstance(reranker, CrossEncoderReranker):
        reranker.warm_up()  # load the encoder at startup, not on the first request
    retriever = HybridRetriever(
        embedder=embedder,
        vectors=parts.vectors,
        keywords=parts.keywords,
        docs=parts.docs,
        reranker=reranker,
        candidates=settings.retrieval_candidates,
        top_k=settings.retrieval_top_k,
    )
    return Orchestrator(
        Deps(
            settings=settings,
            embedder=embedder,
            cache=parts.cache,
            retriever=retriever,
            assembler=ContextAssembler.from_settings(settings),
            router=RuleRouter.from_settings(settings),
            models=models,
            gate=gate or FaithfulnessGate(),
            pii_action=settings.pii_action,
            metrics=metrics or Metrics(stats=make_stats_client(settings)),
            customer=customer or make_customer_services(settings),
        )
    )
