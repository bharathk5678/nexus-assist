"""Read a policy source file as the markdown policy format, whatever it was written in.

Markdown files already are that format. A PDF is converted: its header block (Document ID,
Version, Title, Status, Effective Date, State Scope) becomes front matter, page furniture and
`[NOISE]` lines are dropped, and clauses are rebuilt from the numbering. The PDFs carry no access
group, so it comes from `access_groups.json` beside them; a document missing from that file fails
closed (it is not ingested) rather than defaulting to a group.
"""

import json
import re
from pathlib import Path

from nexus.ingestion.parser import ParseError

ACCESS_FILE = "access_groups.json"
SOURCE_SUFFIXES = (".md", ".pdf")

_DROP = re.compile(r"^(\[NOISE\]|Page \d+$)")
_SECTION = re.compile(r"^(\d+)\.\s+(\S.*)$")
_CLAUSE = re.compile(r"^(\d+)\.(\d+)\s+(\S.*)$")


def read_policy_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return pdf_to_policy_text(path)
    return path.read_text(encoding="utf-8")


def _pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("reading PDF policies needs: pip install -e '.[pdf]'") from exc
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def access_group_for(path: Path, doc_id: str) -> str:
    sidecar = path.parent / ACCESS_FILE
    if not sidecar.is_file():
        raise ParseError(f"no {ACCESS_FILE} beside {path.name}")
    groups = json.loads(sidecar.read_text(encoding="utf-8"))
    if doc_id not in groups:
        raise ParseError(f"{doc_id} has no access group in {ACCESS_FILE}")
    return str(groups[doc_id])


def pdf_to_policy_text(path: Path) -> str:
    lines = [ln.strip() for ln in _pdf_text(path).splitlines()]
    lines = [ln for ln in lines if ln and not _DROP.match(ln)]
    head = lines[:8]

    def field(pattern: str) -> str:
        for line in head:  # per line: a field never runs into the next line's text
            if found := re.search(pattern, line):
                return found.group(1).strip()
        raise ParseError(f"{path.name}: header field not found ({pattern})")

    doc_id = field(r"Document ID:\s*(\S+)")
    front = {
        "doc_id": doc_id,
        "title": field(r"Title:\s*(.+?)\s+Status:"),
        "version": field(r"Version:\s*(\d+)"),
        "status": field(r"Status:\s*(\w+)"),
        "effective_date": field(r"Effective Date:\s*(\d{4}-\d{2}-\d{2})"),
        "state_scope": field(r"State Scope:\s*(.+)$"),
        "access_group": access_group_for(path, doc_id),
    }

    out = ["---", *(f"{k}: {v}" for k, v in front.items()), "---", ""]
    section = minor = 0
    clause: list[str] | None = None  # the clause being built; flushed when the next one starts

    def flush() -> None:
        nonlocal clause
        if clause is not None:
            out.append(" ".join(clause))
            clause = None

    for line in lines:
        if (m := _SECTION.match(line)) and int(m[1]) == section + 1:
            flush()
            section, minor = int(m[1]), 0
            out += ["", f"## {section}. {m[2]}"]
        elif (m := _CLAUSE.match(line)) and (int(m[1]), int(m[2])) == (section, minor + 1):
            flush()
            minor += 1
            clause = [f"{section}.{minor} {m[3]}"]
        elif clause is not None:  # wrapped text, a sub-clause such as 1.1(a), or a table row
            clause.append(line)
    flush()
    if section == 0:
        raise ParseError(f"{path.name}: no numbered sections found")
    return "\n".join(out) + "\n"
