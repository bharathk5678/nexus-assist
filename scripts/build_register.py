"""Regenerate data/register.json from the markdown policies (clause = line starting 'N.N ')."""

import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
CLAUSE = re.compile(r"^\d+\.\d+\s", re.MULTILINE)


def entry(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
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
    paths = sorted((DATA / "policies").glob("*.md")) + sorted((DATA / "policies_v2").glob("*.md"))
    register = {"documents": [entry(p) for p in paths]}
    (DATA / "register.json").write_text(json.dumps(register, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
