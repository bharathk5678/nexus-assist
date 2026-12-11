import sys
import types
from collections.abc import Sequence

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nexus.gateway.app import create_app
from nexus.ingestion.models import Chunk, Parent
from nexus.retrieval.models import RetrievedChunk
from nexus.routing.budget import SYSTEM_PROMPT, BudgetError, ContextAssembler
from nexus.routing.history import StubSummarizer, Turn
from nexus.routing.tokenizer import CharTokenizer, make_tokenizer
from nexus.settings import Settings

QUESTION = "What is the minimum credit score for a conforming mortgage?"
HISTORY = [Turn("What is the rate lock period?", "45 days.")]


def make_chunk(rank: int, size: int = 200) -> RetrievedChunk:
    cid = f"HL-101@v1:c2.{rank}"
    chunk = Chunk(cid, "HL-101", 1, "retail", "p2", f"2.{rank}", f"clause{rank} " + "x" * size)
    parent = Parent("p2", "HL-101", 1, "retail", 2, "Eligibility", "section text")
    return RetrievedChunk(chunk, parent, 1.0 / rank, 0.0, rank, rank, 0.0, 0.0)


def ids(chunks: Sequence[RetrievedChunk]) -> tuple[str, ...]:
    return tuple(c.chunk.chunk_id for c in chunks)


def tokens(prompt_system: str, user: str) -> int:
    return CharTokenizer().count(f"{prompt_system}\n\n{user}")


def test_normal_fit_keeps_everything() -> None:
    chunks = [make_chunk(i) for i in range(1, 6)]
    out = ContextAssembler().assemble(QUESTION, chunks, HISTORY)
    assert out.system == SYSTEM_PROMPT
    assert out.record.kept == ids(chunks)
    assert out.record.dropped == ()
    assert out.record.history == "kept"
    assert out.chunks == tuple(chunks)
    assert QUESTION in out.user and "rate lock period" in out.user
    assert "[HL-101 2.1] Eligibility" in out.user
    assert out.record.prompt_tokens == tokens(out.system, out.user)


def test_order_is_history_then_clauses_by_rank_then_question() -> None:
    out = ContextAssembler().assemble(QUESTION, [make_chunk(1), make_chunk(2)], HISTORY)
    positions = [out.user.index(s) for s in ("rate lock", "clause1", "clause2", "Question:")]
    assert positions == sorted(positions)


def test_many_chunks_lowest_ranked_are_dropped() -> None:
    chunks = [make_chunk(i, size=2000) for i in range(1, 21)]
    out = ContextAssembler().assemble(QUESTION, chunks)
    n = len(out.record.kept)
    assert 1 < n < 20
    assert out.record.kept == ids(chunks[:n])  # a prefix: highest ranks survive
    assert out.record.dropped == ids(chunks[n:])
    for kept in chunks[:n]:
        assert kept.chunk.text in out.user  # whole clauses, never truncated
    for gone in chunks[n:]:
        assert f"clause{gone.clause_no.split('.')[1]} " not in out.user


def test_a_small_low_ranked_chunk_does_not_jump_the_queue() -> None:
    chunks = [make_chunk(1, 100), make_chunk(2, 5000), make_chunk(3, 10)]
    out = ContextAssembler(window=500, answer_reserve=100).assemble(QUESTION, chunks)
    assert out.record.kept == ids(chunks[:1])
    assert out.record.dropped == ids(chunks[1:])


@pytest.mark.parametrize("window", [400, 600, 900, 1500, 3000, 6000])
@pytest.mark.parametrize("reserve", [50, 200])
def test_answer_reserve_is_always_honoured(window: int, reserve: int) -> None:
    chunks = [make_chunk(i, size=150 * i) for i in range(1, 15)]
    history = [Turn(f"question number {i} " * 5, "a") for i in range(6)]
    out = ContextAssembler(window=window, answer_reserve=reserve).assemble(
        QUESTION, chunks, history
    )
    assert out.record.answer_reserve == reserve
    assert tokens(out.system, out.user) <= window - reserve


def test_exact_boundary_fits_and_one_less_does_not() -> None:
    chunk = [make_chunk(1)]
    need = ContextAssembler().assemble(QUESTION, chunk).record.prompt_tokens
    assert ContextAssembler(need + 800, 800).assemble(QUESTION, chunk).record.kept
    with pytest.raises(BudgetError):
        ContextAssembler(need + 799, 800).assemble(QUESTION, chunk)


def test_impossible_fit_raises_budget_error() -> None:
    with pytest.raises(BudgetError) as caught:
        ContextAssembler().assemble(QUESTION, [make_chunk(1, size=100_000)])
    assert caught.value.available == 5200
    assert caught.value.needed > 5200
    assert "Shorten the question" in str(caught.value)


def test_huge_question_raises_even_without_chunks() -> None:
    with pytest.raises(BudgetError):
        ContextAssembler().assemble("x" * 30_000, [])


def test_top_chunk_too_big_raises_even_if_a_later_one_would_fit() -> None:
    with pytest.raises(BudgetError):
        ContextAssembler(500, 100).assemble(QUESTION, [make_chunk(1, 5000), make_chunk(2, 10)])


def test_history_gives_way_to_the_top_chunk() -> None:
    chunk = [make_chunk(1)]
    need = ContextAssembler().assemble(QUESTION, chunk).record.prompt_tokens
    out = ContextAssembler(need + 100, 100).assemble(QUESTION, chunk, HISTORY)
    assert out.record.history == "dropped"
    assert out.record.kept == ids(chunk)
    assert "rate lock" not in out.user


def test_stub_summarizer_says_what_it_left_out() -> None:
    turns = [Turn(f"q{i}", "a") for i in range(5)]
    assert (
        StubSummarizer().summarize(turns) == "Earlier questions (2 earlier not shown): q2 | q3 | q4"
    )
    assert StubSummarizer().summarize([]) == ""


def test_settings_defaults_and_validation() -> None:
    assembler = ContextAssembler.from_settings(Settings())
    assert (assembler.window, assembler.answer_reserve) == (6000, 800)
    with pytest.raises(ValidationError):
        Settings(context_window_tokens=800, answer_reserve_tokens=800)
    with pytest.raises(ValueError):
        ContextAssembler(window=100, answer_reserve=100)


def test_char_tokenizer_rounds_up() -> None:
    assert [CharTokenizer().count("x" * n) for n in (0, 1, 4, 5)] == [0, 1, 1, 2]


def test_tiktoken_backend_is_optional_and_swappable(monkeypatch: pytest.MonkeyPatch) -> None:
    class Encoding:
        def encode(self, text: str, disallowed_special: tuple[str, ...]) -> list[str]:
            return text.split()

    fake = types.SimpleNamespace(get_encoding=lambda name: Encoding())
    monkeypatch.setitem(sys.modules, "tiktoken", fake)  # no download in tests
    assert make_tokenizer("tiktoken").count("one two three") == 3


def test_gateway_returns_a_clear_error() -> None:
    app = create_app(Settings())

    @app.get("/overflow")
    def overflow() -> None:
        raise BudgetError(9000, 5200)

    response = TestClient(app).get("/overflow")
    assert response.status_code == 413
    assert response.json()["error"] == "context_budget_exceeded"
    assert "9000" in response.json()["message"]
    assert response.json()["correlation_id"] == response.headers["X-Correlation-ID"]
