# Sentinel AI Gateway

Enterprise LLM Proxy with **PII Redaction** (including official MOD-11 Thai National ID and Luhn card validation), **Prompt-Injection Defense**, **SQLite Semantic Caching**, **Sliding-Window Rate Limiting**, and **Token/Cost Telemetry**.

[![CI](https://github.com/Padjaphon-boonchoo/sentinel-ai-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/sentinel-ai-gateway/actions/workflows/ci.yml)

> Fifth project in my portfolio, following [thailand-pm25-dashboard](https://github.com/Padjaphon-boonchoo/thailand-pm25-dashboard), [pm25-forecast](https://github.com/Padjaphon-boonchoo/pm25-forecast), [thai-law-rag](https://github.com/Padjaphon-boonchoo/thai-law-rag), and [thai-nl2sql-analyst](https://github.com/Padjaphon-boonchoo/thai-nl2sql-analyst). Designed to solve real enterprise GenAI bottlenecks: PDPA compliance, prompt-injection security, and API cost optimization.

## Request Lifecycle

```mermaid
flowchart LR
    C["Client App"] --> RL["Sliding-Window Rate Limiter"]
    RL -- "Quota Exceeded (429)" --> R429["HTTP 429 + Retry-After"]
    RL --> PII["PII Redaction (Thai ID MOD-11, Luhn, Email, Phone, Secrets)"]
    PII --> SEC["Prompt-Injection Scorer"]
    SEC -- "Score >= 0.70 (403)" --> R403["Blocked + Audit Log"]
    SEC --> CACHE["SQLite Semantic Cache (384-dim Cosine)"]
    CACHE -- "Cache Hit" --> TEL["Telemetry & Audit Store"]
    CACHE -- "Cache Miss" --> LLM["Primary LLM (Gemini) / Fallback Router"]
    LLM --> TEL
    TEL --> OUT["Sanitized Response + X-Cache / X-PII-Redacted Headers"]
```

## Security & Cost Optimization Design

- **Zero-False-Positive Thai National ID Validation**: Combines pattern matching with the official 13-digit MOD-11 checksum so order IDs or timestamps are not masked unnecessarily.
- **Pre-Boundary Sanitization**: PII redaction runs *before* prompt-injection scoring, semantic cache storage, upstream LLM calls, and SQLite audit logging—ensuring raw PII never persists in logs or cache.
- **Self-Contained Semantic Cache**: Uses hashed 384-dim character 3-gram and word TF vectors in SQLite with TTL expiration, requiring zero external vector database or embedding API calls.
- **Provider Failover & Telemetry**: Automatically routes to a fallback provider on upstream failure while tracking cache hit rate, cost saved (USD), and p95 latency.

## Benchmark Results (`uv run sentinel-eval`)

Measured offline with deterministic demo mode:

| Metric | Result |
|---|---|
| PII Detection & Checksum Precision | **3 / 3 (100%)** |
| Prompt-Injection Red-Team Block Rate | **4 / 4 (100%)** |
| Benign Prompt Pass Rate | **2 / 2 (100%)** |
| Semantic Cache Hit on Paraphrase | **Verified (True)** |
| Automated Test Suite (`pytest`) | **18 / 18 passed** |

## Quickstart

```zsh
# 1. Install dependencies
uv sync

# 2. Run PII, red-team, and semantic cache benchmark
uv run sentinel-eval

# 3. Start FastAPI Gateway
uv run uvicorn sentinel_ai_gateway.api:app --reload

# 4. Or launch Streamlit Operations Console
uv run streamlit run app.py
```

Optional Gemini upstream mode:

```zsh
export GEMINI_API_KEY="your-api-key"
uv run uvicorn sentinel_ai_gateway.api:app --reload
```

Docker:

```zsh
docker build -t sentinel-ai-gateway .
docker run -p 8000:8000 sentinel-ai-gateway
```

## Quality Checks

```zsh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```
