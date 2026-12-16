"""Mask customer identifiers before text goes to a model; restore them after.

Placeholders have no brackets or digits-after-a-space, so the quality gate does not read them
as citations or numbers.
"""

import re
from dataclasses import dataclass, field
from typing import Protocol

from nexus.customer.classifier import CUSTOMER_ID

_ACCOUNT = re.compile(r"(?<![\w-])\d{6,}(?![\w-])")


@dataclass(frozen=True)
class Masked:
    text: str
    mapping: dict[str, str] = field(default_factory=dict)  # placeholder -> original value


class Masker(Protocol):
    def mask(self, text: str, known: tuple[str, ...] = ()) -> Masked:
        """Replace identifiers in `text`. `known` values (such as a customer id sent with the
        request) get a placeholder even if they are not in the text."""
        ...

    def restore(self, text: str, mapping: dict[str, str]) -> str: ...


class PatternMasker:
    """Regex masker for customer ids and account-like digit runs. Microsoft Presidio can replace
    it behind the same interface."""

    def mask(self, text: str, known: tuple[str, ...] = ()) -> Masked:
        mapping: dict[str, str] = {}
        by_value: dict[str, str] = {}

        def placeholder(kind: str, value: str) -> str:
            key = f"{kind}:{value.upper()}"
            if key not in by_value:
                n = sum(1 for p in mapping if p.startswith(f"{kind}_")) + 1
                by_value[key] = f"{kind}_{n}"
                mapping[by_value[key]] = value
            return by_value[key]

        for value in known:
            placeholder("CUSTOMER", value)
        text = CUSTOMER_ID.sub(lambda m: placeholder("CUSTOMER", m.group(0).upper()), text)
        text = _ACCOUNT.sub(lambda m: placeholder("ACCOUNT", m.group(0)), text)
        return Masked(text, mapping)

    def restore(self, text: str, mapping: dict[str, str]) -> str:
        for token in sorted(mapping, key=len, reverse=True):  # CUSTOMER_10 before CUSTOMER_1
            text = text.replace(token, mapping[token])
        return text
