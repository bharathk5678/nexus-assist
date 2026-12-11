"""`make ingest`: ingest data/policies/ and report chunk counts and dead-lettered jobs."""

import argparse
import sys
from pathlib import Path

from nexus.ingestion.detect import detect_changes
from nexus.ingestion.pipeline import build_components
from nexus.settings import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nexus.ingestion")
    parser.add_argument("--dir", type=Path, default=None, help="folder of policy markdown files")
    args = parser.parse_args(argv)
    settings = get_settings()
    folder = args.dir or settings.data_dir / "policies"

    parts = build_components(settings)
    jobs = detect_changes(folder)
    for job in jobs:
        parts.queue.enqueue(job)
    parts.worker.run()

    print(f"Ingested from {folder}:")
    for job in jobs:
        if parts.queue.is_done(job.key):
            print(f"  {job.doc_id} v{job.version}: {parts.vectors.count(job.doc_id)} chunks")
    dead = parts.queue.dead_letters()
    if dead:
        print("Dead-lettered jobs:")
        for d in dead:
            print(f"  {d.job.key}: {d.reason}")
    else:
        print("Dead-lettered jobs: none")
    return 1 if dead else 0


if __name__ == "__main__":
    sys.exit(main())
