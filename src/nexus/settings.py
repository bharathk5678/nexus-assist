"""Application settings, read from NEXUS_* environment variables (or .env)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from nexus.gateway.principal import Principal

# Evidence floor by reranker: the middle of the gap between the lowest answerable score and the
# highest out-of-reach score on the golden set (a thin gap: retune if the reranker changes).
EVIDENCE_FLOOR = {"lexical": 0.33, "llm": 0.60, "cross_encoder": 0.40}


class Settings(BaseSettings):
    """All values have safe defaults: fake models, in-memory backends, no secrets."""

    model_config = SettingsConfigDict(
        env_prefix="NEXUS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "dev"
    log_level: str = "INFO"

    # Backends: in-memory and fake by default; real ones are opt-in later.
    use_fake_models: bool = True
    vector_store_backend: str = "memory"
    cache_backend: Literal["memory", "redis"] = "memory"  # redis needs: pip install -e ".[redis]"
    queue_backend: str = "memory"

    # Ingestion
    embedder_backend: Literal["hashing", "openai"] = (
        "hashing"  # openai needs: pip install -e ".[openai]"
    )
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dimensions: int | None = Field(default=None, ge=64)  # None: model default
    ingest_max_attempts: int = Field(default=3, ge=1)
    ingest_retry_base_delay_s: float = Field(default=0.5, ge=0)

    # Semantic cache
    cache_similarity_threshold: float = Field(default=0.92, ge=0, le=1)
    cache_ttl_s: float = Field(default=3600.0, gt=0)
    redis_url: str = "redis://localhost:6379"

    # Retrieval
    # Extra folders of policy files (markdown or PDF) to ingest besides data/policies, comma
    # separated, relative to data_dir or absolute. Off by default: the main corpus is unchanged.
    extra_policy_dirs: str = ""
    as_of_date: str = ""  # ISO date; blank means today. Documents not yet effective are hidden
    reranker_backend: Literal["lexical", "llm", "cross_encoder"] = "lexical"
    # llm: the small model scores clauses; cross_encoder: a local encoder model scores them
    cross_encoder_model: str = ""  # blank: the MiniLM default in retrieval/reranker.py
    retrieval_candidates: int = Field(default=20, ge=1)
    retrieval_top_k: int = Field(default=5, ge=1)

    # Context assembly
    context_window_tokens: int = Field(default=6000, gt=0)
    answer_reserve_tokens: int = Field(default=800, gt=0)
    tokenizer_backend: Literal["chars", "tiktoken"] = "chars"

    # Models and routing
    llm_backend: str = "fake"  # anything else needs an adapter registered in nexus.models
    llm_timeout_s: float = Field(default=30.0, gt=0)  # per model call
    small_model_name: str = ""  # blank: the adapter default (anthropic: claude-haiku-5-5)
    strong_model_name: str = ""  # blank: anthropic claude-sonnet-5-5
    # Questions matching these regexes make the fake small model state a number that is not in
    # its context, so the quality gate and cascade can be exercised.
    fake_small_wrong_patterns: list[str] = [
        r"\b(?:and|also)\s+(?:what|how|does|do|can|is|are|when|why)\b"
    ]
    sensitive_topics: list[str] = ["adverse action", "hardship", "fair lending"]
    route_min_chunks: int = Field(default=2, ge=0)
    route_weak_score: float = Field(default=0.30, ge=0)
    route_strong_score: float = Field(default=0.45, ge=0)
    route_default: Literal["small", "strong"] = "small"
    # Below this top rerank score nothing retrieved is relevant enough to answer from, so the
    # question is refused ("not found") before any model runs. 0 disables the check. Unset, it
    # follows the reranker (EVIDENCE_FLOOR above). Measured on the golden set with the lexical
    # reranker: answers >= 0.35 and out-of-reach asks <= 0.31.
    # Retune it if you change the reranker.
    evidence_min_score: float | None = Field(default=None, ge=0, le=1)  # None: per-reranker default

    # Golden set file inside data_dir. v1 matches data/policies; golden_set.jsonl is a newer set
    # written for a different corpus (HL-230, AU-101, CM-300 ... are not in data/policies).
    golden_file: str = "golden_set_v1.jsonl"

    # Gateway
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    rate_limit_per_minute: int = Field(default=30, ge=1)
    # Invented demo keys. Override with NEXUS_API_KEYS='{"<key>": {"user_id": "...",
    # "access_group": "retail"}}'. Never commit real keys.
    api_keys: dict[str, Principal] = {
        "demo-key-retail": Principal(user_id="officer-retail", access_group="retail"),
        "demo-key-underwriting": Principal(
            user_id="officer-underwriting", access_group="underwriting"
        ),
        "demo-key-compliance": Principal(user_id="officer-compliance", access_group="compliance"),
    }

    # Customer-data path (invented data). Only these access groups may ask about one customer's
    # own data; the others are refused with `customer_data_not_permitted`.
    customer_data_groups: list[str] = ["retail", "underwriting"]
    # Groups that see the real customer id in answers; everyone else sees a placeholder.
    customer_id_visible_groups: list[str] = ["underwriting"]
    credit_score_backend: Literal["mcp", "fake"] = "mcp"  # fake: in-process, for evals and tests
    credit_score_mcp_url: str = "http://127.0.0.1:8765/mcp"  # `make credit-mcp`
    credit_mcp_timeout_s: float = Field(default=5.0, gt=0)
    credit_mcp_max_retries: int = Field(default=2, ge=0)  # retries after the first attempt
    credit_mcp_backoff_base_s: float = Field(default=0.2, ge=0)
    credit_mcp_breaker_failures: int = Field(default=5, ge=1)  # failed lookups in a row to open
    credit_mcp_breaker_reset_s: float = Field(default=30.0, gt=0)  # open this long, then probe

    # Input guardrails: what to do with nine-digit numbers and account numbers
    pii_action: Literal["redact", "block"] = "redact"

    # Resilience
    request_timeout_s: float = Field(default=10.0, gt=0)
    max_retries: int = Field(default=3, ge=0)

    # Observability
    otel_enabled: bool = False
    otel_service_name: str = "nexus-assist"
    otel_endpoint: str = "http://localhost:6006/v1/traces"  # Phoenix: `make phoenix`
    # Datadog, in addition to Phoenix (see docker-compose.datadog.yml). One flag turns on both
    # trace export to the Agent's OTLP port and custom metrics over DogStatsD. The API key is
    # read by the Agent container from DD_API_KEY; this app never sees it.
    datadog_enabled: bool = False
    datadog_otlp_endpoint: str = "http://localhost:4318/v1/traces"
    dogstatsd_host: str = "localhost"
    dogstatsd_port: int = Field(default=8125, ge=1, le=65535)
    # Invented prices (USD per 1k tokens) for cost estimates; not any vendor's real rates.
    price_per_1k_tokens: dict[str, dict[str, float]] = {
        "small": {"in": 0.0005, "out": 0.0015},
        "strong": {"in": 0.005, "out": 0.015},
    }

    # Paths
    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")

    @model_validator(mode="after")
    def _reserve_fits_in_window(self) -> "Settings":
        if self.answer_reserve_tokens >= self.context_window_tokens:
            raise ValueError("answer_reserve_tokens must be smaller than context_window_tokens")
        if self.route_weak_score > self.route_strong_score:
            raise ValueError("route_weak_score must not exceed route_strong_score")
        if self.evidence_min_score is None:
            self.evidence_min_score = EVIDENCE_FLOOR[self.reranker_backend]
        return self


def policy_folders(settings: Settings) -> list[Path]:
    """data/policies plus any NEXUS_EXTRA_POLICY_DIRS, in that order."""
    extra = [p.strip() for p in settings.extra_policy_dirs.split(",") if p.strip()]
    return [settings.data_dir / "policies", *(settings.data_dir / p for p in extra)]


@lru_cache
def get_settings() -> Settings:
    return Settings()
