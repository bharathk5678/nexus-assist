"""Personal identifiers: nine-digit numbers and account numbers.

Single definition shared with the cache guard. Money amounts use commas and dates use hyphens
between short groups, so neither matches. Policy ids such as HL-101 never match.
"""

import re

# (label, pattern), applied in this order. Earlier rules claim their text first, so
# "account 123456789" is labelled account, not ssn.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("account", re.compile(r"\b(?:acct|account)\b\D{0,15}\d{4,}", re.IGNORECASE)),
    ("ssn", re.compile(r"(?<!\d)\d{3}[- ]?\d{2}[- ]?\d{4}(?!\d)")),
    ("account", re.compile(r"(?<!\d)\d{4}[- ]\d{4}[- ]\d{4}(?:[- ]\d{1,4})?(?!\d)")),
    ("account", re.compile(r"(?<!\d)\d{8,17}(?!\d)")),
)


def find_pii(text: str) -> list[str]:
    """Labels of the identifier kinds present, in rule order, without duplicates."""
    return redact(text)[1]


def redact(text: str) -> tuple[str, list[str]]:
    """Replace identifiers with [REDACTED_<LABEL>]. Returns the new text and the labels hit."""
    labels: list[str] = []
    for label, pattern in _RULES:
        text, count = pattern.subn(f"[REDACTED_{label.upper()}]", text)
        if count and label not in labels:
            labels.append(label)
    return text, labels
