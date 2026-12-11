"""Anthropic adapter for the LLM interface. Selected with `NEXUS_LLM_BACKEND=anthropic`.

The API key is read by the SDK from `ANTHROPIC_API_KEY` in the environment; this module never
stores or logs it. Any SDK failure becomes `ModelError` so the orchestrator takes its fault path.
Install with `pip install -e '.[anthropic]'`.
"""

import os
from typing import Any

from nexus.models.factory import LLMConfigError, ModelSet, register_backend
from nexus.models.interface import Completion, ModelError
from nexus.settings import Settings

DEFAULT_SMALL = "claude-haiku-5-5"
DEFAULT_STRONG = "claude-sonnet-5-5"


class AnthropicLLM:
    def __init__(self, client: Any, name: str, timeout_s: float) -> None:
        self._client = client
        self.name = name
        self._timeout = timeout_s

    def generate(self, system: str, user: str, max_tokens: int) -> Completion:
        try:
            response = self._client.messages.create(
                model=self.name,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=self._timeout,
            )
        except Exception as exc:  # SDK errors: connection, timeout, 4xx/5xx, rate limit
            raise ModelError(f"{self.name}: {type(exc).__name__}") from exc
        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ).strip()
        if not text:
            raise ModelError(f"{self.name}: empty response (stop_reason={response.stop_reason})")
        return Completion(text, self.name)


def build_anthropic(settings: Settings, client: Any | None = None) -> ModelSet:
    if client is None:
        try:
            import anthropic
        except ImportError:
            raise LLMConfigError(
                "NEXUS_LLM_BACKEND=anthropic needs the SDK: pip install -e '.[anthropic]'"
            ) from None
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMConfigError(
                "NEXUS_LLM_BACKEND=anthropic needs ANTHROPIC_API_KEY in the environment"
            )
        try:
            client = anthropic.Anthropic(max_retries=0)  # retries belong to the resilience layer
        except Exception as exc:
            raise LLMConfigError(f"cannot create the Anthropic client ({exc})") from None
    return ModelSet(
        small=AnthropicLLM(
            client, settings.small_model_name or DEFAULT_SMALL, settings.llm_timeout_s
        ),
        strong=AnthropicLLM(
            client, settings.strong_model_name or DEFAULT_STRONG, settings.llm_timeout_s
        ),
    )


register_backend("anthropic", build_anthropic)
