"""`make add-golden ARGS='...'`: append a failed production question to the golden set.

Every production failure becomes a regression test. Only the question text you pass in is
stored (the system never logs it), and personal identifiers in it are redacted first.
"""

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from nexus.evals.dataset import BEHAVIORS, GROUPS, DatasetError, load_golden, parse_item
from nexus.guardrails.pii import redact
from nexus.ingestion.parser import parse, parse_front_matter
from nexus.quality.gate import numbers_in
from nexus.settings import get_settings


def _policy(data_dir: Path, doc_id: str) -> tuple[str, dict[str, str]]:
    """The document's access group and its clauses (number -> text)."""
    for path in sorted((data_dir / "policies").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        front, _ = parse_front_matter(text)
        if front.get("doc_id") == doc_id:
            doc = parse(text)
            clauses = {c.number: c.text for s in doc.sections for c in s.clauses}
            return doc.access_group, clauses
    raise DatasetError(f"no policy document {doc_id!r} in {data_dir / 'policies'}")


def _next_id(golden: Path) -> str:
    numbers = [
        int(m.group(1))
        for line in golden.read_text(encoding="utf-8").splitlines()
        if (m := re.search(r'"id":\s*"g(\d+)"', line))
    ]
    return f"g{max(numbers, default=0) + 1:02d}"


def build_item(args: argparse.Namespace, data_dir: Path, golden: Path) -> dict[str, object]:
    question, redacted = redact(" ".join(args.question.split()))
    if redacted:
        print(f"note: redacted personal identifiers from the question ({', '.join(redacted)})")
    behavior = args.behavior
    if behavior in ("answer", "refuse_access"):
        if not (args.source_doc and args.source_clause and args.expected_answer):
            raise DatasetError(f"{behavior} needs --source-doc, --source-clause, --expected-answer")
        doc_group, clauses = _policy(data_dir, args.source_doc)
        clause = clauses.get(args.source_clause)
        if clause is None:
            raise DatasetError(f"{args.source_doc} has no clause {args.source_clause}")
        missing = numbers_in(args.expected_answer) - numbers_in(clause)
        if missing:
            raise DatasetError(
                f"numbers {sorted(missing)} in the expected answer are not in clause "
                f"{args.source_doc} {args.source_clause}"
            )
    else:
        doc_group = args.asker_group
    raw: dict[str, object] = {
        "id": _next_id(golden),
        "question": question,
        "expected_answer": args.expected_answer or "",
        "source_doc_id": args.source_doc if behavior in ("answer", "refuse_access") else None,
        "source_clause": args.source_clause if behavior in ("answer", "refuse_access") else None,
        "category": args.category or (behavior if behavior != "answer" else None),
        "access_group": doc_group,
        "asker_group": args.asker_group,
        "behavior": behavior,
        "answerable": behavior == "answer",
    }
    parse_item(raw)  # the same validation the loader applies
    wanted = (" ".join(question.lower().split()), args.asker_group)
    for existing in load_golden(golden):
        if (" ".join(existing.question.lower().split()), existing.asker_group) == wanted:
            raise DatasetError(f"already in the golden set as {existing.id}")
    return raw


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    p = argparse.ArgumentParser(prog="nexus.evals.add_golden", description=__doc__)
    p.add_argument("--question", required=True)
    p.add_argument("--asker-group", required=True, choices=GROUPS)
    p.add_argument("--behavior", default="answer", choices=BEHAVIORS)
    p.add_argument("--category", help="topic for answer items (eligibility, fees, ...)")
    p.add_argument("--expected-answer")
    p.add_argument("--source-doc")
    p.add_argument("--source-clause")
    p.add_argument("--golden", type=Path, default=settings.data_dir / settings.golden_file)
    p.add_argument("--data-dir", type=Path, default=settings.data_dir)
    args = p.parse_args(argv)
    try:
        if args.behavior == "answer" and not args.category:
            raise DatasetError("answer items need --category")
        raw = build_item(args, args.data_dir, args.golden)
    except DatasetError as exc:
        print(f"not added: {exc}", file=sys.stderr)
        return 1
    with args.golden.open("a", encoding="utf-8") as f:
        f.write(json.dumps(raw) + "\n")
    print(f"added {raw['id']} ({raw['behavior']}, {raw['category']}) to {args.golden}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
