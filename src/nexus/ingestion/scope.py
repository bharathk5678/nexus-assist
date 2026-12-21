"""Metadata filter applied inside the indexes, so excluded chunks never take a candidate slot."""

from dataclasses import dataclass

from nexus.ingestion.models import Chunk


@dataclass(frozen=True)
class MetadataFilter:
    """What the asker may be shown, beyond access group.

    - status: superseded documents are hidden (they stay stored, for audit).
    - effective date: a document not yet in force on `as_of` is hidden.
    - state: a state-scoped document is shown only when the asker's state is in its scope;
      national documents always apply. No state given means national documents only.
    """

    state: str | None = None
    as_of: str = ""  # ISO date; blank skips the effective-date check
    include_superseded: bool = False

    def allows(self, chunk: Chunk) -> bool:
        if chunk.status != "active" and not self.include_superseded:
            return False
        if self.as_of and chunk.effective_date and chunk.effective_date > self.as_of:
            return False
        return not chunk.state_scope or self.state in chunk.state_scope
