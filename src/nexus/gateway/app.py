"""FastAPI app: /health and /ask, with API-key auth, rate limiting and correlation IDs."""

import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException as StarletteHTTPException

from nexus.gateway.auth import ApiKeyAuthenticator
from nexus.gateway.models import (
    AskRequest,
    AskResponse,
    CitationOut,
    OutcomeOut,
    RouteOut,
)
from nexus.gateway.principal import Principal
from nexus.gateway.rate_limit import RateLimiter, TokenBucketLimiter
from nexus.observability.logging import correlation_id_var, install_correlation_logging
from nexus.observability.tracing import step
from nexus.orchestrator import Orchestrator, build_orchestrator
from nexus.routing.budget import BudgetError
from nexus.settings import Settings, get_settings

log = logging.getLogger("nexus.gateway")
_UNTRACED_PATHS = frozenset({"/health", "/metrics"})
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def create_app(
    settings: Settings | None = None,
    *,
    limiter: RateLimiter | None = None,
    orchestrator: Orchestrator | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    install_correlation_logging()
    # FastAPI's built-in telemetry would add its own root span plus dependency/endpoint spans, and
    # log exception details. Our own "request" span (below) is the one parent per request.
    app = FastAPI(
        title="Nexus Assist",
        version="0.1.0",
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
    authenticator = ApiKeyAuthenticator(settings.api_keys)
    pipeline = orchestrator or build_orchestrator(settings)
    metrics = pipeline.metrics
    rate_limiter = limiter or TokenBucketLimiter(settings.rate_limit_per_minute, period_s=60.0)

    @app.middleware("http")
    async def correlation_and_access_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Always generated here, never taken from the client, so it can't be forged or injected.
        cid = uuid.uuid4().hex
        token = correlation_id_var.set(cid)
        started = time.perf_counter()
        # One parent span per request; every pipeline span nests under it. Probes are not traced.
        traced = request.url.path not in _UNTRACED_PATHS
        root = step(
            "request",
            **{
                "http.method": request.method,
                "http.route": request.url.path,
                "openinference.span.kind": "CHAIN",
            },
        )
        try:
            with root if traced else nullcontext() as span:
                request.state.root_span = span
                try:
                    response = await call_next(request)
                except Exception:
                    log.exception("unhandled error")
                    metrics.record_error("internal_error")
                    if traced:
                        metrics.record_request("internal_error")
                    response = JSONResponse(
                        {"error": "internal_error", "correlation_id": cid}, status_code=500
                    )
                response.headers["X-Correlation-ID"] = cid
                user: Principal | None = getattr(request.state, "user", None)
                outcomes = getattr(request.state, "guardrails", ())
                if span is not None:
                    span.set_attribute("http.status_code", response.status_code)
                    if user is not None:
                        span.set_attribute("user.group", user.access_group)
            if traced and user is not None:  # unauthenticated rejections would skew the p95
                metrics.record_request_latency(time.perf_counter() - started)
            if traced:
                metrics.report_circuit_states()
            log.info(
                "request method=%s path=%s status=%d ms=%.1f group=%s guardrails=%s",
                request.method,
                request.url.path,
                response.status_code,
                (time.perf_counter() - started) * 1000,
                user.access_group if user else "-",
                ",".join(f"{o.check}:{o.action}" for o in outcomes) or "-",
            )
            return response
        finally:
            correlation_id_var.reset(token)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        counted = {401: "auth_failed", 429: "rate_limited"}.get(exc.status_code)
        if counted:
            metrics.record_error(counted)
        return JSONResponse(
            {"error": exc.detail, "correlation_id": correlation_id_var.get()},
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(BudgetError)
    async def budget_error(request: Request, exc: BudgetError) -> JSONResponse:
        metrics.record_error("budget_exceeded")
        log.warning("context budget exceeded needed=%d available=%d", exc.needed, exc.available)
        return JSONResponse(
            {
                "error": "context_budget_exceeded",
                "message": str(exc),
                "correlation_id": correlation_id_var.get(),
            },
            status_code=413,
        )

    def authenticate(
        request: Request, api_key: Annotated[str | None, Depends(_api_key_header)]
    ) -> Principal:
        with step("gateway.auth") as span:
            principal = authenticator.authenticate(api_key)
            span.set_attribute("auth.ok", principal is not None)
            if principal is None:
                raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "ApiKey"})
            span.set_attribute("access_group", principal.access_group)
        request.state.user = principal
        return principal

    def enforce_rate_limit(principal: Annotated[Principal, Depends(authenticate)]) -> None:
        with step("gateway.rate_limit", access_group=principal.access_group) as span:
            decision = rate_limiter.acquire(principal.user_id)
            span.set_attribute("rate_limit.allowed", decision.allowed)
            if not decision.allowed:
                raise HTTPException(
                    429, "rate_limited", headers={"Retry-After": str(decision.retry_after_s)}
                )

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        # Unauthenticated, like /health: keep it on the internal network. Labels hold no user data.
        return Response(metrics.render(), media_type=metrics.content_type)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse, dependencies=[Depends(enforce_rate_limit)])
    def ask(
        body: AskRequest,
        request: Request,
        response: Response,
        principal: Annotated[Principal, Depends(authenticate)],
    ) -> AskResponse:
        request.state.session_id = body.session_id
        result = pipeline.ask(
            body.question,
            session_id=body.session_id,
            user_id=principal.user_id,
            access_group=principal.access_group,
            correlation_id=correlation_id_var.get(),
            state=body.state,
            customer_id=body.customer_id,
        )
        request.state.guardrails = result.guardrails
        root = request.state.root_span
        if root is not None:
            root.set_attributes(result.trace_attributes)
        if result.kind == "error":
            response.status_code = 503
        return AskResponse(
            correlation_id=result.correlation_id,
            kind=result.kind,
            answer=result.answer,
            citations=[CitationOut(**vars(c)) for c in result.citations],
            route=RouteOut(tier=result.route.tier, reason=result.route.reason)
            if result.route
            else None,
            model=result.model,
            cache_hit=result.cache_hit,
            steps=list(result.steps),
            reason=result.reason,
            guardrails=[
                OutcomeOut(check=o.check, action=o.action, detail=o.detail)
                for o in result.guardrails
            ],
        )

    return app
