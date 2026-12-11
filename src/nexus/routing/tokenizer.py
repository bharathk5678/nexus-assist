"""Token counting. The default is an estimate; tiktoken is opt-in."""

from typing import Literal, Protocol


class Tokenizer(Protocol):
    def count(self, text: str) -> int: ...


class CharTokenizer:
    """About four characters per token, rounded up so short text never counts as zero."""

    def count(self, text: str) -> int:
        return (len(text) + 3) // 4


class TiktokenTokenizer:
    """Real BPE counts. Needs `pip install -e ".[tiktoken]"`; downloads the encoding once."""

    def __init__(self, encoding: str = "cl100k_base") -> None:
        import tiktoken

        self._encoding = tiktoken.get_encoding(encoding)

    def count(self, text: str) -> int:
        # disallowed_special=() so text containing "<|endoftext|>" is counted, not rejected.
        return len(self._encoding.encode(text, disallowed_special=()))


def make_tokenizer(backend: Literal["chars", "tiktoken"]) -> Tokenizer:
    return TiktokenTokenizer() if backend == "tiktoken" else CharTokenizer()
