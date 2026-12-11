"""Guardrail results. Outcomes carry check names and labels only, never the user's text."""

from dataclasses import dataclass
from typing import Literal

Action = Literal["pass", "redact", "block"]
Reason = Literal["prompt_injection", "personal_identifier", "off_topic"]


@dataclass(frozen=True)
class Outcome:
    check: str
    action: Action
    detail: str = ""  # labels such as "ssn,account"; never the matched text


@dataclass(frozen=True)
class GuardrailResult:
    text: str  # the question after redaction; do not use it when blocked
    outcomes: tuple[Outcome, ...]
    reason: Reason | None = None  # set when the question is refused

    @property
    def blocked(self) -> bool:
        return self.reason is not None

    def summary(self) -> str:
        """Compact form for log lines, e.g. 'injection:pass,pii:redact(ssn),topic:pass'."""
        return ",".join(
            f"{o.check}:{o.action}" + (f"({o.detail})" if o.detail else "") for o in self.outcomes
        )
