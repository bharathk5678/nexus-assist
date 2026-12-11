"""In-process job queue with idempotency on doc_id + version and a dead-letter list."""

from collections import deque

from nexus.ingestion.models import DeadLetter, Job


class InMemoryJobQueue:
    def __init__(self) -> None:
        self._pending: deque[Job] = deque()
        self._done: set[str] = set()
        self._dead: list[DeadLetter] = []

    def enqueue(self, job: Job) -> bool:
        if job.key in self._done or any(j.key == job.key for j in self._pending):
            return False
        self._pending.append(job)
        return True

    def dequeue(self) -> Job | None:
        return self._pending.popleft() if self._pending else None

    def mark_done(self, job: Job) -> None:
        self._done.add(job.key)

    def is_done(self, key: str) -> bool:
        return key in self._done

    def dead_letter(self, job: Job, reason: str) -> None:
        self._dead.append(DeadLetter(job, reason))

    def dead_letters(self) -> list[DeadLetter]:
        return list(self._dead)
