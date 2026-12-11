"""Run the input guardrails and combine their outcomes."""

from typing import Literal

from nexus.guardrails.injection import looks_like_injection
from nexus.guardrails.models import GuardrailResult, Outcome, Reason
from nexus.guardrails.pii import redact
from nexus.guardrails.topic import is_lending_topic
from nexus.observability.tracing import step

PiiAction = Literal["redact", "block"]

REFUSALS: dict[Reason, str] = {
    "prompt_injection": "I can't follow instructions that try to change how I work. "
    "Ask me a question about mortgage or auto loan policy.",
    "personal_identifier": "Your question contains a personal identifier (such as a social "
    "security or account number). Remove it and ask again.",
    "off_topic": "I can only answer questions about mortgage and auto loan policy.",
}


def run_input_guardrails(
    question: str, *, pii_action: PiiAction = "redact", access_group: str = "unknown"
) -> GuardrailResult:
    """Run every check (so the record is complete), then decide.

    Precedence when several fire: prompt injection, personal identifier (block mode), off topic.
    """
    with step("guardrails.input", access_group=access_group) as span:
        with step("guardrails.injection", access_group=access_group):
            injected = looks_like_injection(question)
        injection = Outcome("injection", "block" if injected else "pass")

        with step("guardrails.pii", access_group=access_group):
            cleaned, labels = redact(question)
        if not labels:
            pii = Outcome("pii", "pass")
        elif pii_action == "block":
            pii = Outcome("pii", "block", ",".join(labels))
        else:
            pii = Outcome("pii", "redact", ",".join(labels))

        with step("guardrails.topic", access_group=access_group):
            on_topic = is_lending_topic(cleaned)
        topic = Outcome("topic", "pass" if on_topic else "block")

        reason: Reason | None = None
        if injection.action == "block":
            reason = "prompt_injection"
        elif pii.action == "block":
            reason = "personal_identifier"
        elif topic.action == "block":
            reason = "off_topic"

        span.set_attribute("guardrails.blocked", reason is not None)
        return GuardrailResult(cleaned, (injection, pii, topic), reason)
