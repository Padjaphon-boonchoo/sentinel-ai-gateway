"""Sliding-window rate limiter and SQLite telemetry/audit store."""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of a per-client sliding-window rate limit check."""

    allowed: bool
    remaining: int
    retry_after_seconds: int


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client ID."""

    def __init__(self, *, max_requests: int = 30, window_seconds: int = 60) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_id: str, *, now: float | None = None) -> RateLimitDecision:
        """Record request if under quota; otherwise return retry_after_seconds."""
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._window_seconds

        with self._lock:
            bucket = self._events[client_id]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                retry_after = max(1, math.ceil(self._window_seconds - (ts - bucket[0])))
                return RateLimitDecision(allowed=False, remaining=0, retry_after_seconds=retry_after)

            bucket.append(ts)
            remaining = max(0, self._max_requests - len(bucket))
            return RateLimitDecision(allowed=True, remaining=remaining, retry_after_seconds=0)


@dataclass(frozen=True)
class AuditRecord:
    """Sanitized telemetry entry (never stores unredacted PII)."""

    request_id: str
    client_id: str
    model: str
    status: str  # "ok" | "fallback" | "blocked_injection" | "rate_limited"
    cache_hit: bool
    cache_similarity: float
    pii_redacted_count: int
    injection_score: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    cost_saved_usd: float
    latency_ms: float
    created_at: float


class TelemetryStore:
    """Persistent SQLite audit log and metrics aggregator."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    request_id TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    cache_similarity REAL NOT NULL,
                    pii_redacted_count INTEGER NOT NULL,
                    injection_score REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    cost_saved_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def record(self, entry: AuditRecord) -> None:
        """Persist a single sanitized audit record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    request_id, client_id, model, status, cache_hit, cache_similarity,
                    pii_redacted_count, injection_score, prompt_tokens, completion_tokens,
                    estimated_cost_usd, cost_saved_usd, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.request_id,
                    entry.client_id,
                    entry.model,
                    entry.status,
                    int(entry.cache_hit),
                    entry.cache_similarity,
                    entry.pii_redacted_count,
                    entry.injection_score,
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.estimated_cost_usd,
                    entry.cost_saved_usd,
                    entry.latency_ms,
                    entry.created_at,
                ),
            )

    def recent_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent audit records ordered newest-first."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [
            {
                **dict(row),
                "cache_hit": bool(row["cache_hit"]),
            }
            for row in rows
        ]

    def summary_metrics(self) -> dict[str, Any]:
        """Compute aggregate gateway KPIs across all recorded requests."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    SUM(CASE WHEN status IN ('ok', 'fallback') THEN 1 ELSE 0 END) AS ok_requests,
                    SUM(CASE WHEN cache_hit = 1 THEN 1 ELSE 0 END) AS cache_hits,
                    SUM(CASE WHEN status = 'blocked_injection' THEN 1 ELSE 0 END) AS blocked_injections,
                    SUM(CASE WHEN status = 'rate_limited' THEN 1 ELSE 0 END) AS rate_limited_requests,
                    COALESCE(SUM(pii_redacted_count), 0) AS pii_redacted_total,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(cost_saved_usd), 0.0) AS cost_saved_usd,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    SUM(CASE WHEN status = 'fallback' THEN 1 ELSE 0 END) AS fallback_requests
                FROM audit_logs
                """
            ).fetchone()
            latencies = [
                float(r[0])
                for r in conn.execute("SELECT latency_ms FROM audit_logs ORDER BY latency_ms ASC").fetchall()
            ]

        total = int(row[0] or 0)
        ok_requests = int(row[1] or 0)
        cache_hits = int(row[2] or 0)
        p95_latency = latencies[min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))] if latencies else 0.0

        return {
            "total_requests": total,
            "ok_requests": ok_requests,
            "cache_hits": cache_hits,
            "cache_hit_rate": round(cache_hits / ok_requests, 4) if ok_requests else 0.0,
            "blocked_injections": int(row[3] or 0),
            "rate_limited_requests": int(row[4] or 0),
            "fallback_requests": int(row[9] or 0),
            "pii_redacted_total": int(row[5] or 0),
            "total_cost_usd": round(float(row[6] or 0.0), 6),
            "cost_saved_usd": round(float(row[7] or 0.0), 6),
            "avg_latency_ms": round(float(row[8] or 0.0), 2),
            "p95_latency_ms": round(p95_latency, 2),
        }
