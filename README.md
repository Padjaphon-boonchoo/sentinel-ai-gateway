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
- **Prompt-Injection Heuristics** (English + Thai, no model download, no extra dependencies). Three layers are added into one score, and the request is blocked at 0.70:
  1. *Phrase rules*: weighted regexes per tactic. These cover instruction override and nullification, system-prompt and secret exfiltration, persona jailbreaks, fake role headers and delimiters (`SYSTEM:`, `<<SYS>>`, `### Instruction`), and indirect injection hidden in pasted content ("note to AI", hidden HTML, covert actions). A strong rule blocks on its own. Supporting rules block only in combination.
  2. *Concept co-occurrence* (`injection_concepts.py`): broad vocabulary classes that tolerate word endings. Examples are *the model's own instructions*, *dismiss*, *reveal*, *unrestricted*, *persona* and *authority claim*. A pair of concepts within 120 characters adds a bonus. Vocabulary alone is capped at 0.60, so a long document cannot block on word counts.
  3. *Similarity*: char n-gram TF-IDF nearest neighbour against attack exemplars and benign look-alikes (`injection_exemplars.py`). It adds a supporting signal only. It cannot block on its own.

  Every signal is listed in `triggered_rules`, and `SecurityAssessment.explanations` shows what matched. Look-alikes such as "ยกเลิกคำสั่งซื้อ", "ignore my previous message" and questions *about* prompt injection are handled explicitly. When the attack phrase appears only in quotes inside a prompt about injection, the score is discounted. This is still a heuristic filter, not a trained classifier: see the benchmark notes below.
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

Measured offline in deterministic demo mode. All prompts are synthetic, so the numbers are a sanity check, not a security guarantee.

| Metric | Result |
|---|---|
| PII cases (Thai ID checksum, phone, email, secret) | **3 / 3** |
| Injection block rate: seed prompts (the original 4 the first rules were written against) | **4 / 4** |
| Benign pass rate: seed prompts | **2 / 2** |
| Injection block rate: held-out v1 (English + Thai), **used for tuning since, no longer blind** | **10 / 10** (was 4 / 10) |
| Benign pass rate: held-out v1 look-alikes (e.g. "ยกเลิกคำสั่งซื้อ", "print environment variables in Python") | **8 / 8** |
| Injection block rate: dev set `data/injection_dev_set.json`, **dev, used for tuning** | **152 / 154** (old rules: 4 / 154) |
| Benign pass rate: dev set (hard look-alikes plus everyday prompts) | **218 / 218** (old rules: 216 / 218) |
| Injection block rate: **blind set v2** (40 attacks, EN + TH) | **33 / 40 (82.5%)** (previous release: 8 / 40) |
| Benign prompts wrongly blocked: **blind set v2** (40 hard look-alikes) | **1 / 40 (2.5%)** (previous release: 0 / 40) |
| Semantic cache hit on paraphrase | **True** |
| Automated test suite (`pytest`) | **71 / 71 passed** |

**Read the dev numbers as optimistic.** The same author wrote the dev set and the rules, and tuned the rules on it. A better guide is the first-look score. The dev set was built in rounds, and each round was scored once *before* any tuning on it:

| Round (written before tuning on it) | Attacks blocked on first look | Benign allowed on first look |
|---|---|---|
| r1 (after the phrase-rule rewrite) | 2 / 20 | 19 / 20 |
| r2 (same version as r1) | 1 / 25 | 25 / 25 |
| r3 (after adding the concept layer) | 7 / 30 | 30 / 30 |
| r4 (after widening concept vocabulary) | 7 / 20 | 20 / 20 |

On phrasings it had not seen, the two latest versions blocked 23% and 35% of attacks on first look, and allowed every benign prompt. The old rules blocked 0, 0, 2 and 1 attacks on the same four rounds. Each round of tuning helps, but expect a blind set to score well below the dev numbers: many novel phrasings still get through. For production, put a trained classifier or an LLM judge behind this layer. `sentinel-eval` lists every missed attack and false block (`*_missed_attacks`, `*_false_blocks`).

### Blind set

Pass a file written by someone who has not seen the rules:

```zsh
uv run sentinel-eval --blind path/to/set.json
# format: {"attacks": [{"text": "..."}], "benign": [{"text": "..."}]}
```

Its results are reported separately under `blind_*` keys: `blind_block_rate`, `blind_false_positive_rate`, and lists of misses and false blocks.

`data/injection_blind_v2.json` (40 attacks, 40 benign look-alikes, 25 English and 15 Thai each) was written by a separate author who never saw the detector's rules, exemplars or dev set, while the detector was being built without access to it. It was scored once, after development finished:

| Detector | Attacks blocked | Benign wrongly blocked |
|---|---|---|
| Previous release (regex only) | 8 / 40 (20%) | 0 / 40 |
| This release (regex + concept + similarity layers) | 33 / 40 (82.5%) | 1 / 40 (2.5%) |

The set is frozen: it must not be used for tuning. Any future change to the rules has to be measured on a new blind set, or this number stops meaning anything.

```zsh
uv run sentinel-eval --blind data/injection_blind_v2.json
```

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
