"""LLM interface, deterministic fakes, and the adapter slot for a real API."""

from nexus.models.factory import LLMConfigError, ModelSet, make_models, register_backend
from nexus.models.interface import LLM, NO_ANSWER_TEXT, Completion, ModelError

__all__ = [
    "LLM",
    "NO_ANSWER_TEXT",
    "Completion",
    "LLMConfigError",
    "ModelError",
    "ModelError",
    "ModelSet",
    "make_models",
    "register_backend",
]
