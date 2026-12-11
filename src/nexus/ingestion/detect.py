"""Change detection: turn policy files into jobs by reading their front matter."""

from pathlib import Path

from nexus.ingestion.models import Job
from nexus.ingestion.parser import clean, parse_front_matter
from nexus.observability.tracing import step


def detect_changes(folder: Path) -> list[Job]:
    with step("ingest.detect", files=len(list(folder.glob("*.md")))):
        jobs = []
        for path in sorted(folder.glob("*.md")):
            front, _ = parse_front_matter(clean(path.read_text(encoding="utf-8")))
            jobs.append(Job(front["doc_id"], int(front["version"]), path))
        return jobs
