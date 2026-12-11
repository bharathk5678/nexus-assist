from types import SimpleNamespace
from typing import Any

import pytest

from nexus.models import LLMConfigError, ModelError, make_models
from nexus.models.anthropic_llm import AnthropicLLM, build_anthropic
from nexus.orchestrator import build_orchestrator
from nexus.settings import Settings
from tests.conftest import DATA


def reply(text: str, stop: str = "end_turn") -> Any:
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop)


class StubClient:
    """Stands in for anthropic.Anthropic: replies by model name, or raises."""

    def __init__(self, replies: dict[str, Any]) -> None:
        self.replies, self.calls = replies, []
        self.messages = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        out = self.replies[kwargs["model"]]
        if isinstance(out, Exception):
            raise out
        return out


def test_request_shape_and_text_extraction() -> None:
    client = StubClient({"m": reply("620 [HL-101 2.1]")})
    done = AnthropicLLM(client, "m", 12.0).generate("sys", "usr", 300)
    assert (done.text, done.model) == ("620 [HL-101 2.1]", "m")
    call = client.calls[0]
    assert call["system"] == "sys" and call["messages"] == [{"role": "user", "content": "usr"}]
    assert call["max_tokens"] == 300 and "temperature" not in call and call["timeout"] == 12.0


def test_sdk_failures_and_empty_replies_become_model_error() -> None:
    boom = StubClient({"m": RuntimeError("secret-key-sk-123 in message")})
    with pytest.raises(ModelError) as caught:
        AnthropicLLM(boom, "m", 5).generate("s", "u", 10)
    assert "sk-123" not in str(caught.value)  # only the exception type is kept
    empty = StubClient({"m": reply("   ", stop="refusal")})
    with pytest.raises(ModelError, match="empty"):
        AnthropicLLM(empty, "m", 5).generate("s", "u", 10)


def test_default_tiers_and_overrides() -> None:
    models = build_anthropic(Settings(), client=StubClient({}))
    assert (models.small.name, models.strong.name) == ("claude-haiku-5-5", "claude-sonnet-5-5")
    custom = build_anthropic(
        Settings(small_model_name="a", strong_model_name="b"), client=StubClient({})
    )
    assert (custom.small.name, custom.strong.name) == ("a", "b")


def test_backend_is_selected_by_setting_and_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMConfigError):
        make_models(Settings(llm_backend="anthropic"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    models = make_models(Settings(llm_backend="anthropic"))
    assert models.small.name == "claude-haiku-5-5"


QUESTION = "What is the minimum credit score for a conforming mortgage?"


def run(replies: dict[str, Any]) -> tuple[Any, StubClient]:
    client = StubClient(replies)
    settings = Settings(data_dir=DATA, llm_backend="anthropic")
    models = build_anthropic(settings, client=client)
    pipeline = build_orchestrator(settings, models=models)
    return pipeline.ask(
        QUESTION, access_group="retail", session_id="s", user_id="u", correlation_id="cid-1"
    ), client


def test_unfaithful_small_draft_escalates_to_the_strong_model() -> None:
    result, client = run(
        {
            "claude-haiku-5-5": reply("The minimum is 777 [HL-101 2.1]."),  # 777 is not in context
            "claude-sonnet-5-5": reply("The minimum credit score is 620 [HL-101 2.1]."),
        }
    )
    assert [c["model"] for c in client.calls] == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    assert result.kind == "answer" and result.model == "claude-sonnet-5-5"
    assert "cascade" in result.steps


def test_both_unfaithful_gives_a_refusal_with_handoff_and_no_cache() -> None:
    bad = reply("It is 777 [HL-101 2.1].")
    result, client = run({"claude-haiku-5-5": bad, "claude-sonnet-5-5": bad})
    assert result.kind == "refusal" and result.correlation_id in result.answer
    assert len(client.calls) == 2  # one small, one strong, no more
