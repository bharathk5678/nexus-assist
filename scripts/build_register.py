"""Regenerate data/register.json from every policy source (markdown and PDF).

A clause is a line starting 'N.N ' in the policy text. For PDFs the text is the converted form
(see nexus.ingestion.source), so the count there checks the parse, not the PDF independently.
"""

import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA.parent / "src"))

from nexus.ingestion.source import SOURCE_SUFFIXES, read_policy_text  # noqa: E402

CLAUSE = re.compile(r"^\d+\.\d+\s", re.MULTILINE)


def entry(path: Path) -> dict[str, object]:
    text = read_policy_text(path)
    front = dict(
        line.split(": ", 1) for line in text.split("---")[1].strip().splitlines() if ": " in line
    )
    return {
        "doc_id": front["doc_id"],
        "version": int(front["version"]),
        "clause_count": len(CLAUSE.findall(text)),
        "path": str(path.relative_to(DATA)),
    }


def main() -> None:
    def sources(folder: Path) -> list[Path]:
        return sorted(p for p in folder.rglob("*") if p.suffix.lower() in SOURCE_SUFFIXES)

    paths = sources(DATA / "policies") + sources(DATA / "policies_v2")
    register = {"documents": [entry(p) for p in paths]}
    (DATA / "register.json").write_text(json.dumps(register, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
