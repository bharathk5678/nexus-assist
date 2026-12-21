"""Change detection: turn policy files into jobs by reading their front matter."""

from pathlib import Path

from nexus.ingestion.models import Job
from nexus.ingestion.parser import clean, parse_front_matter
from nexus.ingestion.source import SOURCE_SUFFIXES, read_policy_text
from nexus.observability.tracing import step


def detect_changes(folder: Path) -> list[Job]:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in SOURCE_SUFFIXES)
    with step("ingest.detect", files=len(paths)):
        jobs = []
        for path in paths:
            front, _ = parse_front_matter(clean(read_policy_text(path)))
            jobs.append(Job(front["doc_id"], int(front["version"]), path))
        return jobs
