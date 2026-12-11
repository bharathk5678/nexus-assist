import math
from types import SimpleNamespace
from typing import Any

import pytest

from nexus.ingestion.embedders import EmbeddingError, OpenAIEmbedder, make_embedder
from nexus.settings import Settings


class StubClient:
    def __init__(self, dim: int = 1536, fail: Exception | None = None) -> None:
        self.dim, self.fail, self.calls = dim, fail, []
        self.embeddings = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.fail:
            raise self.fail
        n = len(kwargs["input"])
        rows = [SimpleNamespace(index=i, embedding=[float(i + 1)] * self.dim) for i in range(n)]
        return SimpleNamespace(data=list(reversed(rows)))  # out of order on purpose


def test_vectors_are_returned_in_input_order_and_normalised() -> None:
    client = StubClient()
    vectors = OpenAIEmbedder(client=client).embed(["a", "b", "c"])
    assert len(vectors) == 3 and len(vectors[0]) == 1536
    assert all(math.isclose(math.sqrt(sum(x * x for x in v)), 1.0) for v in vectors)
    assert (
        client.calls[0]["model"] == "text-embedding-3-small" and "dimensions" not in client.calls[0]
    )


def test_large_inputs_are_batched() -> None:
    client = StubClient()
    OpenAIEmbedder(client=client).embed([str(i) for i in range(150)])
    assert [len(c["input"]) for c in client.calls] == [64, 64, 22]


def test_shortened_dimensions_are_requested_and_reported() -> None:
    client = StubClient(dim=256)
    embedder = OpenAIEmbedder(dimensions=256, client=client)
    assert embedder.dim == 256 and len(embedder.embed(["x"])[0]) == 256
    assert client.calls[0]["dimensions"] == 256


def test_failures_become_embedding_error_without_the_text_or_secrets() -> None:
    boom = StubClient(fail=RuntimeError("sk-secret rejected for text: SSN 123-45-6789"))
    with pytest.raises(EmbeddingError) as caught:
        OpenAIEmbedder(client=boom).embed(["SSN 123-45-6789"])
    assert "sk-secret" not in str(caught.value) and "123-45-6789" not in str(caught.value)


def test_a_wrong_sized_response_is_rejected() -> None:
    with pytest.raises(EmbeddingError, match="shape"):
        OpenAIEmbedder(client=StubClient(dim=10)).embed(["x"])


def test_backend_needs_a_key_and_is_chosen_by_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        make_embedder("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    assert make_embedder("openai").dim == 1536
    assert Settings(embedder_backend="openai").embedder_backend == "openai"
