import os
from collections.abc import Callable
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from nexus.cache.guarded import GuardedCache
from nexus.cache.interfaces import VersionLookup
from nexus.cache.memory import InMemorySemanticCache
from nexus.ingestion.models import Job
from nexus.ingestion.parser import parse_front_matter
from nexus.ingestion.pipeline import Components, build_components
from nexus.settings import Settings

DATA = Path(__file__).resolve().parents[1] / "data"

# Tests must not depend on a developer's .env or shell: no env file, no NEXUS_* overrides.
Settings.model_config["env_file"] = None
# Module-scoped fixtures are built before the per-test cleanup below runs, so strip the
# overrides once here too (make exports .env into the environment).
for _name in [n for n in os.environ if n.startswith("NEXUS_")]:
    del os.environ[_name]


@pytest.fixture(autouse=True)
def _hermetic_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("NEXUS_"):
            monkeypatch.delenv(name)


def make_job(path: Path) -> Job:
    front, _ = parse_front_matter(path.read_text(encoding="utf-8"))
    return Job(front["doc_id"], int(front["version"]), path)


class RecordingCache(GuardedCache):
    """The real in-memory cache, plus a log of doc ids it was asked to invalidate."""

    def __init__(self, versions: VersionLookup) -> None:
        super().__init__(InMemorySemanticCache(versions))
        self.invalidated: list[str] = []

    def invalidate_by_doc(self, doc_id: str) -> int:
        self.invalidated.append(doc_id)
        return super().invalidate_by_doc(doc_id)


@pytest.fixture
def delays() -> list[float]:
    return []


@pytest.fixture
def rig(delays: list[float]) -> Callable[..., Components]:
    """Build ingestion components with a recording no-op sleep. Overrides pass through."""

    def build(**overrides: object) -> Components:
        overrides.setdefault("cache_factory", RecordingCache)
        return build_components(
            Settings(_env_file=None, data_dir=DATA), sleep=delays.append, **overrides
        )

    return build


@pytest.fixture(scope="session")
def _exporter() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)  # the global provider can only be set once per process
    return exporter


@pytest.fixture
def spans(_exporter: InMemorySpanExporter) -> InMemorySpanExporter:
    _exporter.clear()
    return _exporter


@pytest.fixture
def ingested(rig: Callable[..., Components]) -> Components:
    """All six policies ingested into fresh in-memory components."""
    return ingest_policies(rig())


def ingest_policies(parts: Components) -> Components:
    for path in sorted((DATA / "policies").glob("*.md")):
        parts.queue.enqueue(make_job(path))
    parts.worker.run()
    return parts
