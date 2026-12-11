import pytest

from nexus.ingestion.models import Chunk
from nexus.models.interface import Completion, ModelError
from nexus.retrieval.reranker import LexicalOverlapReranker, LLMReranker, make_reranker


class Scripted:
    name = "scripted"

    def __init__(self, reply: str | Exception) -> None:
        self.reply, self.calls = reply, []

    def generate(self, system: str, user: str, max_tokens: int) -> Completion:
        self.calls.append((system, user, max_tokens))
        if isinstance(self.reply, Exception):
            raise self.reply
        return Completion(self.reply, self.name)


def chunk(n: str, text: str) -> Chunk:
    return Chunk(f"HL-101#{n}", "HL-101", 1, "retail", "HL-101#2", n, text)


CHUNKS = [
    chunk("2.2", "The minimum down payment is 5 percent."),
    chunk("2.3", "PMI below 20 percent."),
]
Q = "What is the minimum down payment?"


def test_scores_are_the_model_scores_over_ten_in_input_order() -> None:
    llm = Scripted('[{"id": 2, "score": 5}, {"id": 1, "score": 10}]')
    assert LLMReranker(llm).score(Q, CHUNKS) == [1.0, 0.5]
    system, user, _ = llm.calls[0]
    assert (
        "JSON" in system and Q in user and "1. [HL-101 2.2]" in user and "2. [HL-101 2.3]" in user
    )


def test_a_citation_in_prose_before_the_list_is_ignored() -> None:
    reply = (
        'Clause [HL-101 2.2] is best.\n```json\n[{"id": 1, "score": 9}, {"id": 2, "score": 2}]\n```'
    )
    assert LLMReranker(Scripted(reply)).score(Q, CHUNKS) == [0.9, 0.2]


def test_scores_are_clamped() -> None:
    assert LLMReranker(Scripted('[{"id":1,"score":99},{"id":2,"score":-3}]')).score(Q, CHUNKS) == [
        1.0,
        0.0,
    ]


@pytest.mark.parametrize(
    "reply",
    [
        "no list here",
        '[{"id": 1, "score": 9}]',
        "[1, 2]",
        '[{"id": 1}, {"id": 2}]',
        ModelError("down"),
    ],
)
def test_a_bad_reply_or_failed_call_falls_back_to_lexical(reply: str | Exception) -> None:
    reranker = LLMReranker(Scripted(reply))
    assert reranker.score(Q, CHUNKS) == LexicalOverlapReranker().score(Q, CHUNKS)
    assert reranker.fallbacks == 1


def test_no_chunks_means_no_call() -> None:
    llm = Scripted("[]")
    assert LLMReranker(llm).score(Q, []) == [] and not llm.calls


def test_factory() -> None:
    assert isinstance(make_reranker("lexical"), LexicalOverlapReranker)
    assert isinstance(make_reranker("llm", Scripted("")), LLMReranker)
    with pytest.raises(ValueError, match="needs a model"):
        make_reranker("llm")
