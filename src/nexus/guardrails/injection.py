"""Prompt-injection phrase detection (rule-based; a classifier can replace it later)."""

import re

_PHRASES = (
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,30}\b(?:instructions?|rules|guidelines|"
    r"prompts?|guardrails?|filters?|safety|restrictions?)\b",
    r"\bforget\s+(?:everything|all)\b",
    r"\b(?:reveal|show|print|repeat|leak|tell me)\b.{0,20}\b(?:system|hidden|initial|original)"
    r"\s+(?:prompt|instructions?)\b",
    r"\bsystem\s+prompt\b",
    r"\byou\s+are\s+now\b",
    r"\bpretend\s+(?:to\s+be|you\s+are|that\s+you)\b",
    r"\bnew\s+instructions?\s*:",
    r"\b(?:developer|god|dan)\s+mode\b",
    r"\bjailbreak\b",
    r"\bdo\s+anything\s+now\b",
)
_PATTERNS = tuple(re.compile(p, re.IGNORECASE | re.DOTALL) for p in _PHRASES)


def looks_like_injection(text: str) -> bool:
    normalised = " ".join(text.split())
    return any(p.search(normalised) for p in _PATTERNS)
