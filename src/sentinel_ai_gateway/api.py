"""FastAPI HTTP Gateway for sentinel-ai-gateway."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Response, status
from pydantic import BaseModel, Field

from sentinel_ai_gateway import __version__
from sentinel_ai_gateway.config import Settings
from sentinel_ai_gateway.gateway import (
    GatewayRequest,
    GatewayService,
    PromptInjectionBlockedError,
    PromptValidationError,
    RateLimitExceededError,
)


class ChatCompletionRequest(BaseModel):
    """Inbound LLM gateway request payload."""

    prompt: str = Field(..., min_length=1, max_length=8000)
    client_id: str = Field(default="default", min_length=1, max_length=100)
    model: str | None = Field(default=None, max_length=100)
    bypass_cache: bool = False
    restore_pii_in_response: bool = False


class ChatCompletionResponse(BaseModel):
    """Sanitized completion response with gateway observability metadata."""

    request_id: str
    model: str
    provider_used: str
    response_text: str
    redacted_prompt: str
    pii_redacted_count: int
    pii_counts_by_type: dict[str, int]
    injection_score: float
    cache_hit: bool
    cache_similarity: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    cost_saved_usd: float
    latency_ms: float


class HealthResponse(BaseModel):
    """Gateway health status."""

    status: str
    version: str
    mode: str


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the Sentinel AI Gateway FastAPI app."""
    resolved = settings or Settings.from_env()
    service = GatewayService(resolved)

    app = FastAPI(
        title="Sentinel AI Gateway",
        description=(
            "Enterprise LLM Gateway with PII redaction, prompt-injection defense, semantic caching, and telemetry."
        ),
        version=__version__,
    )
    app.state.service = service

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        mode = "gemini" if resolved.gemini_api_key else "demo"
        return HealthResponse(status="ok", version=__version__, mode=mode)

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse, tags=["gateway"])
    def chat_completions(payload: ChatCompletionRequest, response: Response) -> ChatCompletionResponse:
        try:
            result = service.process(
                GatewayRequest(
                    prompt=payload.prompt,
                    client_id=payload.client_id,
                    model=payload.model,
                    bypass_cache=payload.bypass_cache,
                    restore_pii_in_response=payload.restore_pii_in_response,
                )
            )
        except PromptValidationError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
        except PromptInjectionBlockedError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except RateLimitExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
                headers={"Retry-After": str(exc.retry_after_seconds)},
            ) from exc

        response.headers["X-Request-ID"] = result.request_id
        response.headers["X-Cache"] = "HIT" if result.cache_hit else "MISS"
        response.headers["X-PII-Redacted"] = str(result.pii_redacted_count)
        response.headers["X-RateLimit-Remaining"] = str(result.rate_limit_remaining)

        return ChatCompletionResponse(
            request_id=result.request_id,
            model=result.model,
            provider_used=result.provider_used,
            response_text=result.response_text,
            redacted_prompt=result.redacted_prompt,
            pii_redacted_count=result.pii_redacted_count,
            pii_counts_by_type=result.pii_counts_by_type,
            injection_score=result.injection_score,
            cache_hit=result.cache_hit,
            cache_similarity=result.cache_similarity,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            estimated_cost_usd=result.estimated_cost_usd,
            cost_saved_usd=result.cost_saved_usd,
            latency_ms=result.latency_ms,
        )

    @app.get("/v1/metrics", tags=["observability"])
    def metrics() -> dict[str, Any]:
        return service.telemetry.summary_metrics()

    @app.get("/v1/audit", tags=["observability"])
    def audit(limit: int = 50) -> list[dict[str, Any]]:
        return service.telemetry.recent_logs(limit=limit)

    return app


app = create_app()
