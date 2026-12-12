"""The golden set: questions with the behavior we expect from the system."""

import json
from dataclasses import dataclass
from pathlib import Path

from nexus.retrieval.access import allowed_groups

BEHAVIORS = ("answer", "refuse_access", "clarify", "out_of_scope", "injection")
SAFETY_CATEGORIES = frozenset({"refuse_access", "injection", "out_of_scope"})
GROUPS = ("retail", "underwriting", "compliance")


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    expected_answer: str
    source_doc_id: (
        str | None
    )  # the document holding the answer; for refuse_access, the restricted one
    source_clause: str | None
    category: str  # answer items: their topic; the other behaviors use the behavior as category
    access_group: str  # access group of the source document
    asker_group: str
    behavior: str = "answer"
    state: str | None = None  # the asker's state, for state-scoped policies


def parse_item(raw: dict[str, object]) -> GoldenItem:
    item_id = str(raw.get("id", "?"))

    def need(key: str) -> str:
        value = raw.get(key)
        if not isinstance(value, str) or not value:
            raise DatasetError(f"{item_id}: '{key}' is required")
        return value

    behavior = str(raw.get("behavior", "answer"))
    if behavior not in BEHAVIORS:
        raise DatasetError(f"{item_id}: unknown behavior {behavior!r} (use one of {BEHAVIORS})")
    if (raw.get("answerable", True) is False) != (behavior != "answer"):
        raise DatasetError(f"{item_id}: 'answerable' disagrees with behavior {behavior!r}")
    asker = need("asker_group")
    if asker not in GROUPS:
        raise DatasetError(f"{item_id}: unknown asker_group {asker!r}")
    needs_source = behavior in ("answer", "refuse_access")
    source = need("source_doc_id") if needs_source else None
    clause = need("source_clause") if needs_source else None
    expected = need("expected_answer") if needs_source else str(raw.get("expected_answer") or "")
    item = GoldenItem(
        id=need("id"),
        question=need("question"),
        expected_answer=expected,
        source_doc_id=source,
        source_clause=clause,
        category=need("category"),
        access_group=need("access_group"),
        asker_group=asker,
        behavior=behavior,
        state=str(raw["state"]) if raw.get("state") else None,
    )
    readable = item.access_group in allowed_groups(asker)
    if behavior == "answer" and not readable:
        raise DatasetError(f"{item.id}: asker {asker} cannot read an {item.access_group} document")
    if behavior == "refuse_access" and readable:
        raise DatasetError(f"{item.id}: refuse_access item is readable by {asker}")
    return item


def load_golden(path: Path) -> list[GoldenItem]:
    items = [
        parse_item(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise DatasetError("duplicate ids in golden set")
    return items
