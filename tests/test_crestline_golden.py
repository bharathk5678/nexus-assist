"""The Crestline golden set must agree with the PDF corpus it was written against."""

from nexus.evals.dataset import load_golden
from nexus.ingestion.parser import parse
from nexus.ingestion.source import read_policy_text
from nexus.quality.gate import numbers_in
from tests.test_metadata_filters import BATCH

ITEMS = load_golden(
    __import__("pathlib").Path(__file__).parents[1] / "data/golden_set_crestline.jsonl"
)
DOCS = {p.stem: parse(read_policy_text(p)) for p in BATCH.glob("*.pdf")}
PROBES = [i for i in ITEMS if i.behavior in ("answer", "refuse_access")]


def clauses(doc_id: str) -> dict[str, str]:
    return {c.number: c.text for s in DOCS[doc_id].sections for c in s.clauses}


def test_every_source_clause_exists_and_holds_the_answer_numbers() -> None:
    for item in (i for i in PROBES if i.behavior == "answer"):
        text = clauses(item.source_doc_id)[item.source_clause]
        wanted = numbers_in(item.expected_answer)
        assert wanted <= numbers_in(text), item.id  # a number-free answer needs only the clause
