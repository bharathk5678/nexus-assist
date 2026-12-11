"""Judge models score relevancy and correctness of an answer.

CALIBRATION: a judge's scores mean nothing until they have been compared with human labels.
Before any judge score is used to gate a release (the gate does not use them today), label a
sample of answers by hand, measure how well the judge agrees (correlation or accuracy at the
pass threshold) per category, and re-check whenever the judge model or the prompts change.
`FakeJudge` is a deterministic word-overlap stand-in so the harness runs offline; it is not a
quality signal. Plug a real judge in by implementing `JudgeModel`.
"""

from dataclasses import dataclass
from typing import Protocol

from nexus.ingestion.text import tokenize
from nexus.quality.gate import numbers_in

_FILLER = frozenset(
    {"a", "an", "the", "is", "are", "of", "to", "for", "and", "or", "in", "on", "what", "how"}
    | {"does", "do", "can", "be", "it", "when", "at", "by", "with", "that", "this"}
)


@dataclass(frozen=True)
class JudgeScores:
    relevancy: float  # 0..1: does the answer address the question?
    correctness: float  # 0..1: does the answer agree with the reference answer?


class JudgeModel(Protocol):
    def score(self, question: str, answer: str, reference: str) -> JudgeScores: ...


def _words(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _FILLER and not t.isdigit()}


def _overlap(needle: set[str], haystack: set[str]) -> float:
    return len(needle & haystack) / len(needle) if needle else 0.0


class FakeJudge:
    """Relevancy: share of the question's content words found in the answer. Correctness: half
    the share of reference numbers present, half the share of reference words present."""

    def score(self, question: str, answer: str, reference: str) -> JudgeScores:
        answer_words = _words(answer)
        relevancy = _overlap(_words(question), answer_words)
        ref_numbers = numbers_in(reference)
        number_share = (
            len(ref_numbers & numbers_in(answer)) / len(ref_numbers) if ref_numbers else 1.0
        )
        correctness = 0.5 * number_share + 0.5 * _overlap(_words(reference), answer_words)
        return JudgeScores(round(relevancy, 4), round(correctness, 4))
