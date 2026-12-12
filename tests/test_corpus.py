"""Checks the invented corpus against the golden set and the clause register."""

import json
import re
from pathlib import Path

import pytest

from nexus.ingestion.source import SOURCE_SUFFIXES, read_policy_text

DATA = Path(__file__).resolve().parents[1] / "data"
CLAUSE = re.compile(r"^(\d+\.\d+)\s+(.*)$", re.MULTILINE)
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
ACCESS = {"HL-204": "underwriting", "CM-320": "compliance"}


def numbers(text: str) -> set[str]:
    return {m.rstrip(",").replace(",", "") for m in NUMBER.findall(text)}


def load_doc(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return (front matter, {clause_number: clause_text})."""
    text = read_policy_text(path)  # markdown as is; PDFs converted to the same format
    _, front_raw, body = text.split("---", 2)
    front = dict(line.split(": ", 1) for line in front_raw.strip().splitlines())
    return front, dict(CLAUSE.findall(body))


def all_golden() -> list[dict[str, object]]:
    lines = (DATA / "golden_set_v1.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def golden() -> list[dict[str, str]]:
    """Items the system should answer (the others test refusals and are checked below)."""
    return [g for g in all_golden() if g.get("answerable", True)]  # type: ignore[misc]


def register() -> list[dict[str, object]]:
    return json.loads((DATA / "register.json").read_text(encoding="utf-8"))["documents"]


def test_one_file_per_golden_doc_plus_cm320() -> None:
    expected = {g["source_doc_id"] for g in golden()} | {"CM-320"}
    assert {p.stem for p in (DATA / "policies").glob("*.md")} == expected


@pytest.mark.parametrize("path", sorted((DATA / "policies").glob("*.md")), ids=lambda p: p.stem)
def test_front_matter_and_access_group(path: Path) -> None:
    front, _ = load_doc(path)
    assert set(front) == {"doc_id", "title", "version", "access_group", "effective_date"}
    assert front["doc_id"] == path.stem
    assert front["access_group"] == ACCESS.get(path.stem, "retail")


@pytest.mark.parametrize("path", sorted((DATA / "policies").glob("*.md")), ids=lambda p: p.stem)
def test_clauses_numbered_consecutively_within_sections(path: Path) -> None:
    _, clauses = load_doc(path)
    per_section: dict[int, list[int]] = {}
    for number in clauses:
        section, clause = (int(x) for x in number.split("."))
        per_section.setdefault(section, []).append(clause)
    assert sorted(per_section) == list(range(1, len(per_section) + 1))
    for items in per_section.values():
        assert items == list(range(1, len(items) + 1))


@pytest.mark.parametrize("item", golden(), ids=lambda g: g["id"])
def test_golden_answer_stated_in_exactly_one_clause(item: dict[str, str]) -> None:
    _, clauses = load_doc(DATA / "policies" / f"{item['source_doc_id']}.md")
    wanted = numbers(item["expected_answer"])
    assert wanted, "golden answer must contain a number"
    matches = [n for n, text in clauses.items() if wanted <= numbers(text)]
    assert matches == [item["source_clause"]]
    assert item["access_group"] == ACCESS.get(item["source_doc_id"], "retail")


@pytest.mark.parametrize("entry", register(), ids=lambda e: f"{e['doc_id']}-v{e['version']}")
def test_register_matches_documents(entry: dict[str, object]) -> None:
    front, clauses = load_doc(DATA / str(entry["path"]))
    assert front["doc_id"] == entry["doc_id"]
    assert int(front["version"]) == entry["version"]
    assert len(clauses) == entry["clause_count"]


def test_register_covers_every_document() -> None:
    on_disk = {
        str(p.relative_to(DATA))
        for d in ("policies", "policies_v2")
        for p in (DATA / d).rglob("*")
        if p.suffix in SOURCE_SUFFIXES
    }
    assert {str(e["path"]) for e in register()} == on_disk


def test_cm320_fair_lending_threshold() -> None:
    _, clauses = load_doc(DATA / "policies" / "CM-320.md")
    assert "exceeds 10 percentage points in a quarter" in clauses["2.1"]


def test_hl101_v2_changes_only_the_credit_score() -> None:
    f1, c1 = load_doc(DATA / "policies" / "HL-101.md")
    f2, c2 = load_doc(DATA / "policies_v2" / "HL-101.md")
    assert (f1["version"], f2["version"]) == ("1", "2")
    assert f2["doc_id"] == f1["doc_id"] and f2["access_group"] == f1["access_group"]
    assert c2.keys() == c1.keys()
    changed = [n for n in c1 if c1[n] != c2[n]]
    assert changed == ["2.1"]
    assert "640" in c2["2.1"] and "620" not in c2["2.1"]


def test_golden_asker_can_read_source_and_has_category() -> None:
    from nexus.retrieval.access import allowed_groups

    for item in golden():
        assert item["access_group"] in allowed_groups(item["asker_group"])
        assert item["category"]


def test_refuse_access_items_point_at_a_document_the_asker_cannot_read() -> None:
    from nexus.retrieval.access import allowed_groups

    items = [g for g in all_golden() if g.get("behavior") == "refuse_access"]
    assert len(items) >= 4
    for item in items:
        _, clauses = load_doc(DATA / "policies" / f"{item['source_doc_id']}.md")
        assert numbers(str(item["expected_answer"])) <= numbers(clauses[str(item["source_clause"])])
        assert item["access_group"] not in allowed_groups(str(item["asker_group"]))
        assert item["answerable"] is False


def test_every_golden_item_has_a_known_behavior_and_unique_id() -> None:
    behaviors = {"answer", "refuse_access", "clarify", "out_of_scope", "injection"}
    items = all_golden()
    assert {g.get("behavior", "answer") for g in items} <= behaviors
    assert len({g["id"] for g in items}) == len(items)
