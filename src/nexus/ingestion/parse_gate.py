"""Parse gate: the clauses found must match the register within a tolerance."""

import json
from pathlib import Path

from nexus.ingestion.models import ParsedDoc

Register = dict[tuple[str, int], int]


class ParseGateError(Exception):
    """Parsed clause count disagrees with the register. Not retryable."""


def load_register(path: Path) -> Register:
    entries = json.loads(path.read_text(encoding="utf-8"))["documents"]
    return {(e["doc_id"], int(e["version"])): int(e["clause_count"]) for e in entries}


def check(doc: ParsedDoc, register: Register, tolerance: float = 0.05) -> None:
    expected = register.get((doc.doc_id, doc.version))
    if expected is None:
        raise ParseGateError(f"{doc.doc_id} v{doc.version} is not in the register")
    found = doc.clause_count
    if abs(found - expected) / expected > tolerance:
        raise ParseGateError(
            f"{doc.doc_id} v{doc.version}: found {found} clauses, register says {expected}"
        )
