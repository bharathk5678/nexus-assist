"""Parse and clean the markdown policy format into a ParsedDoc."""

import re
import unicodedata

from nexus.ingestion.models import Clause, ParsedDoc, Section

_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_SECTION = re.compile(r"^##\s+(\d+)\.\s+(.*)$")
_CLAUSE = re.compile(r"^(\d+)\.(\d+)\s+(.*)$")
STATUSES = frozenset({"active", "superseded"})
_REQUIRED = {"doc_id", "title", "version", "access_group", "effective_date"}


class ParseError(ValueError):
    """The document does not follow the policy format."""


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Return (front matter, remaining body) from cleaned text."""
    match = _FRONT.match(text)
    if not match:
        raise ParseError("missing front matter")
    front: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep:
            front[key.strip()] = value.strip()
    missing = _REQUIRED - front.keys()
    if missing:
        raise ParseError(f"front matter missing {sorted(missing)}")
    if not front["version"].isdigit():
        raise ParseError("version must be an integer")
    status = front.get("status", "active")
    if status not in STATUSES:
        raise ParseError(f"status must be one of {sorted(STATUSES)}, not {status!r}")
    parse_state_scope(front.get("state_scope", "national"))
    return front, text[match.end() :]


def parse_state_scope(value: str) -> tuple[str, ...]:
    """'national' (or blank) means every state; otherwise a comma list of two-letter codes."""
    if value.strip().lower() in ("", "national"):
        return ()
    states = tuple(p.strip() for p in value.split(","))
    bad = [s for s in states if not re.fullmatch(r"[A-Z]{2}", s)]
    if bad:
        raise ParseError(f"state_scope has invalid state codes {bad}")
    return states


def parse(text: str) -> ParsedDoc:
    front, body = parse_front_matter(clean(text))
    raw: list[tuple[int, str, list[list[str]]]] = []  # section no, title, [[clause no, text]]
    for line in (ln.strip() for ln in body.splitlines()):
        if not line:
            continue
        if section := _SECTION.match(line):
            raw.append((int(section[1]), section[2].strip(), []))
        elif line.startswith("#"):
            continue
        elif clause := _CLAUSE.match(line):
            if not raw or int(clause[1]) != raw[-1][0]:
                raise ParseError(f"clause {clause[1]}.{clause[2]} is outside its section")
            raw[-1][2].append([f"{clause[1]}.{clause[2]}", clause[3].strip()])
        elif raw and raw[-1][2]:
            raw[-1][2][-1][1] += " " + line  # wrapped clause text
        else:
            raise ParseError("text found outside a clause")
    sections = tuple(
        Section(no, title, tuple(Clause(n, t) for n, t in clauses)) for no, title, clauses in raw
    )
    return ParsedDoc(
        doc_id=front["doc_id"],
        title=front["title"],
        version=int(front["version"]),
        access_group=front["access_group"],
        effective_date=front["effective_date"],
        sections=sections,
        status=front.get("status", "active"),
        state_scope=parse_state_scope(front.get("state_scope", "national")),
    )
