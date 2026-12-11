import importlib

import pytest

from nexus.settings import Settings

PACKAGES = [
    "gateway",
    "guardrails",
    "ingestion",
    "retrieval",
    "cache",
    "models",
    "routing",
    "quality",
    "resilience",
    "observability",
    "orchestrator",
    "evals",
]


@pytest.mark.parametrize("name", PACKAGES)
def test_package_imports(name: str) -> None:
    importlib.import_module(f"nexus.{name}")


def test_settings_defaults_are_safe() -> None:
    s = Settings(_env_file=None)
    assert s.use_fake_models is True
    assert s.vector_store_backend == "memory"
    assert s.otel_enabled is False


def test_settings_read_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEXUS_MAX_RETRIES", "5")
    assert Settings(_env_file=None).max_retries == 5
