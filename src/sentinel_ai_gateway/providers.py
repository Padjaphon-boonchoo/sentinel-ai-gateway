"""Upstream LLM provider abstractions, Gemini adapter, and token/cost estimator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from google import genai
from google.genai import types

# Reference pricing (USD per 1M tokens)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "demo-echo": (0.15, 0.60),
}


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized completion payload returned by an upstream provider."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    provider_name: str


class LLMProvider(Protocol):
    """Protocol implemented by all upstream LLM backends."""

    def complete(self, prompt: str, model: str) -> ProviderResponse:
        """Generate a completion for an already-sanitized prompt."""
        ...


def estimate_tokens(text: str) -> int:
    """Approximate token count for Thai/English mixed text."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.5))


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Calculate estimated API cost in USD from token counts."""
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000
    return round(cost, 8)


class DeterministicDemoProvider:
    """Zero-key upstream simulator for offline demos, integration tests, and fallback."""

    def complete(self, prompt: str, model: str) -> ProviderResponse:
        prompt_tokens = estimate_tokens(prompt)
        summary = (
            f"[Sentinel Demo Model: {model}] Processed sanitized prompt safely ({len(prompt)} chars): {prompt[:180]}"
        )
        completion_tokens = estimate_tokens(summary)
        return ProviderResponse(
            text=summary,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider_name="demo",
        )


class GeminiProvider:
    """Google Gemini API provider using google-genai SDK."""

    def __init__(self, api_key: str) -> None:
        self._client = genai.Client(api_key=api_key)

    def complete(self, prompt: str, model: str) -> ProviderResponse:
        response = self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        text = (response.text or "").strip()
        usage = getattr(response, "usage_metadata", None)
        p_tokens = int(getattr(usage, "prompt_token_count", 0) or estimate_tokens(prompt))
        c_tokens = int(getattr(usage, "candidates_token_count", 0) or estimate_tokens(text))
        return ProviderResponse(
            text=text,
            model=model,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            provider_name="gemini",
        )
