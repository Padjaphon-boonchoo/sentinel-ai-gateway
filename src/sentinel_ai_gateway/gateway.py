"""Core gateway orchestration: rate limit -> PII redaction -> security -> cache -> LLM -> telemetry."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from sentinel_ai_gateway.cache import SemanticCache
from sentinel_ai_gateway.config import Settings
from sentinel_ai_gateway.pii import redact_pii, restore_pii
from sentinel_ai_gateway.providers import (
    DeterministicDemoProvider,
    GeminiProvider,
    LLMProvider,
    estimate_cost_usd,
)
from sentinel_ai_gateway.security import assess_prompt_security
from sentinel_ai_gateway.telemetry import AuditRecord, SlidingWindowRateLimiter, TelemetryStore


class PromptValidationError(ValueError):
    """Raised when the prompt is empty or malformed."""


class PromptInjectionBlockedError(PermissionError):
    """Raised when prompt-injection risk exceeds configured threshold."""

    def __init__(self, message: str, *, score: float, triggered_rules: tuple[str, ...]) -> None:
        super().__init__(message)
        self.score = score
        self.triggered_rules = triggered_rules


class RateLimitExceededError(RuntimeError):
    """Raised when a client exceeds the sliding-window rate limit."""

    def __init__(self, message: str, *, retry_after_seconds: int) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True)
class GatewayRequest:
    """Inbound completion request."""

    prompt: str
    client_id: str = "default"
    model: str | None = None
    bypass_cache: bool = False
    restore_pii_in_response: bool = False


@dataclass(frozen=True)
class GatewayResponse:
    """Sanitized gateway completion and observability metadata."""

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
    rate_limit_remaining: int


class GatewayService:
    """Enterprise AI Gateway combining security, semantic caching, and telemetry."""

    def __init__(
        self,
        settings: Settings,
        *,
        primary_provider: LLMProvider | None = None,
        fallback_provider: LLMProvider | None = None,
    ) -> None:
        self._settings = settings
        self._cache = SemanticCache(
            settings.state_db_path,
            similarity_threshold=settings.cache_similarity_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self._telemetry = TelemetryStore(settings.state_db_path)
        self._rate_limiter = SlidingWindowRateLimiter(
            max_requests=settings.rate_limit_requests,
            window_seconds=settings.rate_limit_window_seconds,
        )
        self._fallback = fallback_provider or DeterministicDemoProvider()
        if primary_provider is not None:
            self._primary: LLMProvider = primary_provider
        elif settings.gemini_api_key:
            self._primary = GeminiProvider(settings.gemini_api_key)
        else:
            self._primary = self._fallback

    @property
    def telemetry(self) -> TelemetryStore:
        """Expose telemetry store for metrics and audit endpoints."""
        return self._telemetry

    def process(self, request: GatewayRequest) -> GatewayResponse:
        """Execute full gateway pipeline for a single prompt."""
        start = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        raw_prompt = request.prompt.strip()
        if not raw_prompt:
            raise PromptValidationError("Prompt must not be empty.")

        model = (request.model or self._settings.default_model).strip() or self._settings.default_model
        client_id = request.client_id.strip() or "default"

        # 1. Rate limiting
        rl = self._rate_limiter.check(client_id)
        if not rl.allowed:
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            self._telemetry.record(
                AuditRecord(
                    request_id=request_id,
                    client_id=client_id,
                    model=model,
                    status="rate_limited",
                    cache_hit=False,
                    cache_similarity=0.0,
                    pii_redacted_count=0,
                    injection_score=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    cost_saved_usd=0.0,
                    latency_ms=elapsed,
                    created_at=time.time(),
                )
            )
            raise RateLimitExceededError(
                f"Rate limit exceeded for client '{client_id}'.",
                retry_after_seconds=rl.retry_after_seconds,
            )

        # 2. PII Redaction before security/cache/upstream/logs
        redaction = redact_pii(raw_prompt)
        safe_prompt = redaction.redacted_text

        # 3. Prompt-Injection Defense
        security = assess_prompt_security(
            safe_prompt,
            block_threshold=self._settings.injection_block_threshold,
        )
        if security.blocked:
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            self._telemetry.record(
                AuditRecord(
                    request_id=request_id,
                    client_id=client_id,
                    model=model,
                    status="blocked_injection",
                    cache_hit=False,
                    cache_similarity=0.0,
                    pii_redacted_count=redaction.total_redacted,
                    injection_score=security.score,
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    cost_saved_usd=0.0,
                    latency_ms=elapsed,
                    created_at=time.time(),
                )
            )
            raise PromptInjectionBlockedError(
                f"Prompt blocked by injection guard (rules: {', '.join(security.triggered_rules)}).",
                score=security.score,
                triggered_rules=security.triggered_rules,
            )

        # 4. Semantic Cache lookup
        if not request.bypass_cache:
            hit = self._cache.lookup(safe_prompt, model)
            if hit is not None:
                elapsed = round((time.perf_counter() - start) * 1000, 2)
                saved = estimate_cost_usd(model, hit.prompt_tokens, hit.completion_tokens)
                self._telemetry.record(
                    AuditRecord(
                        request_id=request_id,
                        client_id=client_id,
                        model=model,
                        status="ok",
                        cache_hit=True,
                        cache_similarity=hit.similarity,
                        pii_redacted_count=redaction.total_redacted,
                        injection_score=security.score,
                        prompt_tokens=0,
                        completion_tokens=0,
                        estimated_cost_usd=0.0,
                        cost_saved_usd=saved,
                        latency_ms=elapsed,
                        created_at=time.time(),
                    )
                )
                out_text = (
                    restore_pii(hit.response_text, redaction.mappings)
                    if request.restore_pii_in_response
                    else hit.response_text
                )
                return GatewayResponse(
                    request_id=request_id,
                    model=model,
                    provider_used="semantic-cache",
                    response_text=out_text,
                    redacted_prompt=safe_prompt,
                    pii_redacted_count=redaction.total_redacted,
                    pii_counts_by_type=redaction.counts_by_type,
                    injection_score=security.score,
                    cache_hit=True,
                    cache_similarity=hit.similarity,
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    cost_saved_usd=saved,
                    latency_ms=elapsed,
                    rate_limit_remaining=rl.remaining,
                )

        # 5. Upstream call with fallback routing
        try:
            upstream = self._primary.complete(safe_prompt, model)
        except Exception:
            upstream = self._fallback.complete(safe_prompt, model)

        self._cache.store(
            safe_prompt,
            model,
            upstream.text,
            prompt_tokens=upstream.prompt_tokens,
            completion_tokens=upstream.completion_tokens,
        )

        elapsed = round((time.perf_counter() - start) * 1000, 2)
        cost = estimate_cost_usd(model, upstream.prompt_tokens, upstream.completion_tokens)
        self._telemetry.record(
            AuditRecord(
                request_id=request_id,
                client_id=client_id,
                model=model,
                status="ok",
                cache_hit=False,
                cache_similarity=0.0,
                pii_redacted_count=redaction.total_redacted,
                injection_score=security.score,
                prompt_tokens=upstream.prompt_tokens,
                completion_tokens=upstream.completion_tokens,
                estimated_cost_usd=cost,
                cost_saved_usd=0.0,
                latency_ms=elapsed,
                created_at=time.time(),
            )
        )

        out_text = restore_pii(upstream.text, redaction.mappings) if request.restore_pii_in_response else upstream.text
        return GatewayResponse(
            request_id=request_id,
            model=model,
            provider_used=upstream.provider_name,
            response_text=out_text,
            redacted_prompt=safe_prompt,
            pii_redacted_count=redaction.total_redacted,
            pii_counts_by_type=redaction.counts_by_type,
            injection_score=security.score,
            cache_hit=False,
            cache_similarity=0.0,
            prompt_tokens=upstream.prompt_tokens,
            completion_tokens=upstream.completion_tokens,
            estimated_cost_usd=cost,
            cost_saved_usd=0.0,
            latency_ms=elapsed,
            rate_limit_remaining=rl.remaining,
        )
