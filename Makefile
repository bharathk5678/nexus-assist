# Load .env (gitignored) so `make` targets see ANTHROPIC_API_KEY, DD_API_KEY etc. Plain KEY=value lines.
-include .env
export

# Picks the first Python >= 3.11 found on PATH. Override: make install PYTHON=python3.12
PYTHON ?= $(shell for p in python3.11 python3.12 python3.13 python3; do \
	if command -v $$p >/dev/null 2>&1 && $$p -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then echo $$p; break; fi; done)
VENV := .venv
BIN := $(VENV)/bin

PHOENIX_VENV := .venv-phoenix

.PHONY: install test lint run ingest eval eval-customer credit-mcp add-golden retrieval-check cache-check phoenix datadog datadog-down

install:
	@test -n "$(PYTHON)" || { echo "Python >= 3.11 not found. Install it and retry."; exit 1; }
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/python -m pip install -e ".[dev]"

test:
	$(BIN)/python -m pytest

lint:
	$(BIN)/python -m ruff check src tests
	$(BIN)/python -m ruff format --check src tests

run:
	$(BIN)/python -m nexus

ingest:
	$(BIN)/python -m nexus.ingestion

eval:
	$(BIN)/python -m nexus.evals

# The customer-path golden questions, with the in-process fake credit-score source (no server).
eval-customer:
	NEXUS_GOLDEN_FILE=golden_set_customer.jsonl NEXUS_CREDIT_SCORE_BACKEND=fake \
		$(BIN)/python -m nexus.evals --report-dir reports/customer --require-safety refuse_customer

# Fake credit-score MCP server on http://127.0.0.1:8765/mcp. Then: make run
credit-mcp:
	$(BIN)/python scripts/credit_score_mcp.py

# Append a failed production question to the golden set. Example:
#   make add-golden ARGS='--question "..." --asker-group retail --category fees \
#     --source-doc HL-118 --source-clause 3.1 --expected-answer "..."'
add-golden:
	$(BIN)/python -m nexus.evals.add_golden $(ARGS)

retrieval-check:
	$(BIN)/python -m nexus.retrieval

cache-check:
	$(BIN)/python -m nexus.cache

# Phoenix runs from its own virtualenv: it pins many packages that should not constrain the app.
# UI and OTLP/HTTP endpoint: http://localhost:6006 (traces go to /v1/traces).
# Point the app at it with: NEXUS_OTEL_ENABLED=true make run
phoenix:
	@test -n "$(PYTHON)" || { echo "Python >= 3.11 not found."; exit 1; }
	@test -x $(PHOENIX_VENV)/bin/phoenix || { \
		$(PYTHON) -m venv $(PHOENIX_VENV) && $(PHOENIX_VENV)/bin/python -m pip install arize-phoenix; }
	$(PHOENIX_VENV)/bin/phoenix serve

# Datadog Agent (OTLP ingest + DogStatsD). Needs DD_API_KEY (and optionally DD_SITE) in your shell.
# Then: NEXUS_DATADOG_ENABLED=true make run
datadog:
	docker compose -f docker-compose.datadog.yml up -d

datadog-down:
	docker compose -f docker-compose.datadog.yml down
