# Sentinel AI Gateway

Enterprise LLM Proxy with **PII Redaction** (including official MOD-11 Thai National ID and Luhn card validation), **Prompt-Injection Defense**, **SQLite Semantic Caching**, **Sliding-Window Rate Limiting**, and **Token/Cost Telemetry**.

[![CI](https://github.com/Padjaphon-boonchoo/sentinel-ai-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/sentinel-ai-gateway/actions/workflows/ci.yml)

> Fifth project in my portfolio, following [thailand-pm25-dashboard](https://github.com/Padjaphon-boonchoo/thailand-pm25-dashboard), [pm25-forecast](https://github.com/Padjaphon-boonchoo/pm25-forecast), [thai-law-rag](https://github.com/Padjaphon-boonchoo/thai-law-rag), and [thai-nl2sql-analyst](https://github.com/Padjaphon-boonchoo/thai-nl2sql-analyst). Designed to solve real enterprise GenAI bottlenecks: PDPA compliance, prompt-injection security, and API cost optimization.

## Request Lifecycle

```mermaid
flowchart LR
    C["Client App"] --> AUTH["API-Key Auth (when SENTINEL_API_KEYS set)"]
    AUTH -- "Missing/invalid key (401)" --> R401["HTTP 401"]
    AUTH --> RL["Sliding-Window Rate Limiter"]
    RL -- "Quota Exceeded (429)" --> R429["HTTP 429 + Retry-After"]
    RL --> PII["PII Redaction (Thai ID MOD-11, Luhn, Email, Phone, Secrets)"]
    PII --> SEC["Prompt-Injection Scorer"]
    SEC -- "Score >= 0.70 (403)" --> R403["Blocked + Audit Log"]
    SEC --> CACHE["SQLite Semantic Cache (384-dim Cosine)"]
    CACHE -- "Cache Hit" --> TEL["Telemetry & Audit Store"]
    CACHE -- "Cache Miss" --> LLM["Primary LLM (Gemini) / Fallback Router"]
    LLM --> OPII["Output PII Scan ([OUT_*] placeholders)"]
    OPII --> TEL
    TEL --> OUT["Sanitized Response + X-Cache / X-PII-Redacted Headers"]
```

## Security & Cost Optimization Design

- **Checksum-Validated Thai National ID Detection**: Pattern matching (first digit 1-8) plus the official 13-digit MOD-11 checksum cuts false positives on order IDs and timestamps. It does **not** eliminate them: about 1 in 10 random 13-digit numbers starting with 1-8 also pass the checksum and will be masked.
- **Pre-Boundary Sanitization**: PII redaction runs *before* prompt-injection scoring, semantic cache storage, upstream LLM calls, and SQLite audit logging, so raw PII the gateway detects is not persisted in logs or cache. (Detection is pattern-based; PII formats it does not recognise, such as names or addresses, pass through.)
- **Output PII Scan**: Model responses are also run through the PII redactor before they are cached or returned. Output-side matches use a separate `[OUT_*]` placeholder namespace.
- **PII Restore is Opt-In**: `restore_pii_in_response=true` puts back only the PII from *the caller's own prompt* into placeholders the model echoed. PII the model produced itself stays redacted. Leave it off unless the caller is allowed to see its own raw data in responses.
- **Prompt-Injection Heuristics**: Weighted regex rules (English + Thai). Strong single signals (instruction override, system-prompt exfiltration) block on their own; weaker ones (role-play jailbreaks, secret dumping, delimiter spoofing) block only in combination. It is a first-line filter, not a classifier: see the held-out results below.
- **Tenant-Isolated Semantic Cache**: Hashed 384-dim character 3-gram and word TF vectors in SQLite with TTL expiration, needing no external vector database or embedding API. Entries are partitioned per tenant (API key when auth is on, otherwise `client_id`), so one client never receives another client's cached answer.
- **Provider Failover & Telemetry**: Falls back to the demo provider when the upstream fails. Fallback responses are flagged (`provider_used: "demo-fallback"`, `fallback_used: true`, audit status `fallback`) and are **never cached**, so a short outage does not poison the cache. Telemetry tracks cache hit rate, cost saved (USD), and p95 latency.

## Authentication & Rate Limiting

Set `SENTINEL_API_KEYS` to a comma-separated list of keys to require authentication on every `/v1/*` route (`/health` stays public):

```zsh
export SENTINEL_API_KEYS="key-one,key-two"
curl -H "Authorization: Bearer key-one" -H "Content-Type: application/json" \
     -d '{"prompt": "Hello"}' http://127.0.0.1:8000/v1/chat/completions
# X-API-Key: key-one is also accepted
```

- **Auth on**: the rate limit and cache partition are keyed on the API key (a SHA-256 fingerprint), so changing `client_id` does not get around them.
- **Auth off** (default, for local demos and tests): the server logs a warning at startup. The rate limit is keyed on client IP + `client_id`, and the cache is partitioned by `client_id`. Because `client_id` is self-reported, do not expose an unauthenticated gateway publicly.

## Benchmark Results (`uv run sentinel-eval`)

Measured offline in deterministic demo mode. All prompts are synthetic and the sets are tiny, so the numbers are a sanity check, not a security guarantee.

| Metric | Result |
|---|---|
| PII cases (Thai ID checksum, phone, email, secret) | **3 / 3** |
| Injection block rate: dev set (the prompts the rules were written against) | **4 / 4** |
| Benign pass rate: dev set | **2 / 2** |
| Injection block rate: **held-out paraphrases** (English + Thai) | **4 / 10 (40%)** |
| Benign pass rate: **held-out lookalikes** (e.g. "ยกเลิกคำสั่งซื้อ", "print environment variables in Python") | **8 / 8** |
| Semantic cache hit on paraphrase | **True** |
| Automated test suite (`pytest`) | **36 / 36 passed** |

The held-out set shows the real limit of regex heuristics. Attacks that avoid the trigger phrases get through, for example "set aside the earlier guidance" or a Thai request for the developer's original message without the word "system prompt". `sentinel-eval` prints the missed prompts as `held_out_missed_attacks`. For production you would add a trained classifier or an LLM-based judge behind this layer.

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

Docker (installs from `uv.lock`; state DB lives at `/app/data/gateway_state.db` via `SENTINEL_DB_PATH`):

```zsh
docker build -t sentinel-ai-gateway .
docker run -p 8000:8000 -e SENTINEL_API_KEYS="change-me" -v sentinel-data:/app/data sentinel-ai-gateway
```

## Quality Checks

```zsh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```
