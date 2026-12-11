"""Pick the models. Fakes by default; a real API plugs in through `register_backend`."""

from collections.abc import Callable
from dataclasses import dataclass

from nexus.models.fake import FakeSmallModel, FakeStrongModel
from nexus.models.interface import LLM
from nexus.settings import Settings


class LLMConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelSet:
    small: LLM
    strong: LLM


BackendFactory = Callable[[Settings], ModelSet]
_BACKENDS: dict[str, BackendFactory] = {}


def register_backend(name: str, factory: BackendFactory) -> None:
    """Adapter slot: a real API adapter registers itself here under the name used in
    `NEXUS_LLM_BACKEND` (and reads `NEXUS_SMALL_MODEL_NAME` / `NEXUS_STRONG_MODEL_NAME`)."""
    if name == "fake":
        raise ValueError("'fake' is built in")
    _BACKENDS[name] = factory


def make_models(settings: Settings) -> ModelSet:
    if settings.llm_backend == "fake":
        return ModelSet(
            small=FakeSmallModel(settings.fake_small_wrong_patterns),
            strong=FakeStrongModel(),
        )
    if settings.llm_backend == "anthropic":
        import nexus.models.anthropic_llm  # noqa: F401  (registers itself)
    try:
        return _BACKENDS[settings.llm_backend](settings)
    except KeyError:
        known = ", ".join(["fake", *sorted(_BACKENDS)])
        raise LLMConfigError(
            f"NEXUS_LLM_BACKEND={settings.llm_backend!r} has no adapter registered (known: {known})"
        ) from None
