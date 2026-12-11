"""Context assembly under a token budget.

The answer reserve comes off the window first. The system prompt and the question are always
kept, then a summary of the history, then retrieved chunks from the highest rank down. The
top-ranked chunk matters more than history: if both cannot fit, history is dropped. Nothing is
ever cut part way through; everything left out is recorded.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from nexus.observability.tracing import step
from nexus.retrieval.models import RetrievedChunk
from nexus.routing.history import StubSummarizer, Summarizer, Turn
from nexus.routing.tokenizer import CharTokenizer, Tokenizer, make_tokenizer
from nexus.settings import Settings

SYSTEM_PROMPT = (
    "You answer bank loan officers' questions about mortgage and auto loan policy. "
    "Use only the policy clauses provided. Cite each claim as [DOC-ID clause]. "
    "If the clauses do not answer the question, say so."
)

HistoryStatus = Literal["none", "kept", "dropped"]


class BudgetError(Exception):
    """The question cannot be answered inside the context window."""

    def __init__(self, needed: int, available: int) -> None:
        self.needed = needed
        self.available = available
        super().__init__(
            f"context budget exceeded: the instructions, question and top policy clause need "
            f"{needed} tokens but only {available} are available. Shorten the question."
        )


@dataclass(frozen=True)
class BudgetRecord:
    window: int
    answer_reserve: int
    prompt_tokens: int
    kept: tuple[str, ...]  # chunk ids, best first
    dropped: tuple[str, ...]  # chunk ids, best first
    history: HistoryStatus


@dataclass(frozen=True)
class AssembledPrompt:
    system: str
    user: str
    chunks: tuple[RetrievedChunk, ...]  # the ones in the prompt, for citations
    record: BudgetRecord


def _clause_block(item: RetrievedChunk) -> str:
    title = f" {item.parent.title}" if item.parent else ""
    return f"[{item.doc_id} {item.clause_no}]{title}\n{item.chunk.text}"


def _user_message(question: str, summary: str, chunks: Sequence[RetrievedChunk]) -> str:
    parts = []
    if summary:
        parts.append(f"Conversation so far:\n{summary}")
    if chunks:
        parts.append("Policy clauses:\n" + "\n\n".join(_clause_block(c) for c in chunks))
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


class ContextAssembler:
    def __init__(
        self,
        window: int = 6000,
        answer_reserve: int = 800,
        tokenizer: Tokenizer | None = None,
        summarizer: Summarizer | None = None,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        if not 0 < answer_reserve < window:
            raise ValueError("answer reserve must be positive and smaller than the window")
        self.window = window
        self.answer_reserve = answer_reserve
        self.tokenizer = tokenizer or CharTokenizer()
        self.summarizer = summarizer or StubSummarizer()
        self.system_prompt = system_prompt

    @classmethod
    def from_settings(cls, settings: Settings) -> "ContextAssembler":
        return cls(
            window=settings.context_window_tokens,
            answer_reserve=settings.answer_reserve_tokens,
            tokenizer=make_tokenizer(settings.tokenizer_backend),
        )

    def assemble(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        history: Sequence[Turn] = (),
        access_group: str = "unknown",
    ) -> AssembledPrompt:
        """`chunks` must be ordered best first, as the retriever returns them."""
        with step("routing.budget", access_group=access_group) as span:
            available = self.window - self.answer_reserve
            kept = list(chunks[:1])

            needed = self._count(question, "", kept)
            if needed > available:
                span.set_attribute("budget.fits", False)
                raise BudgetError(needed, available)

            summary = self.summarizer.summarize(history) if history else ""
            status: HistoryStatus = "kept" if summary else "none"
            if summary and self._count(question, summary, kept) > available:
                summary, status = "", "dropped"

            for chunk in chunks[1:]:
                if self._count(question, summary, [*kept, chunk]) > available:
                    break  # stop here: a lower-ranked chunk never replaces a higher one
                kept.append(chunk)

            record = BudgetRecord(
                window=self.window,
                answer_reserve=self.answer_reserve,
                prompt_tokens=self._count(question, summary, kept),
                kept=tuple(c.chunk.chunk_id for c in kept),
                dropped=tuple(c.chunk.chunk_id for c in chunks[len(kept) :]),
                history=status,
            )
            span.set_attribute("budget.fits", True)
            span.set_attribute("budget.prompt_tokens", record.prompt_tokens)
            span.set_attribute("budget.kept", len(record.kept))
            span.set_attribute("budget.dropped", len(record.dropped))
            span.set_attribute("budget.history", status)
            return AssembledPrompt(
                self.system_prompt,
                _user_message(question, summary, kept),
                tuple(kept),
                record,
            )

    def _count(self, question: str, summary: str, chunks: Sequence[RetrievedChunk]) -> int:
        """Count the whole rendered prompt, so labels and separators are included."""
        return self.tokenizer.count(
            f"{self.system_prompt}\n\n{_user_message(question, summary, chunks)}"
        )
