"""SQLite-backed semantic cache using hashed character n-gram & word TF vectors."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VECTOR_DIM = 384
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class CacheHit:
    """Cached completion returned on exact or high-similarity prompt match."""

    response_text: str
    similarity: float
    exact: bool
    prompt_tokens: int
    completion_tokens: int


def normalize_prompt(text: str) -> str:
    """Normalize whitespace and casing for stable hashing and similarity."""
    return _SPACE_RE.sub(" ", text.strip().lower())


def embed_text(text: str) -> np.ndarray:
    """Project normalized text into a unit-norm 384-dim feature-hashed vector."""
    normed = normalize_prompt(text)
    vec = np.zeros(VECTOR_DIM, dtype=np.float32)
    if not normed:
        return vec

    features: list[str] = []
    words = normed.split(" ")
    features.extend(f"w:{w}" for w in words if w)

    padded = f"^{normed}$"
    for i in range(max(0, len(padded) - 2)):
        features.append(f"c3:{padded[i : i + 3]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h_int = int.from_bytes(digest, "little")
        idx = h_int % VECTOR_DIM
        sign = 1.0 if ((h_int >> 16) & 1) == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class SemanticCache:
    """Persistent exact + semantic similarity cache stored in SQLite."""

    def __init__(
        self,
        db_path: Path,
        *,
        similarity_threshold: float = 0.86,
        ttl_seconds: int = 3600,
    ) -> None:
        self._db_path = db_path
        self._threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(semantic_cache)").fetchall()}
            if columns and "tenant" not in columns:
                # Pre-tenant schema: entries were shared across clients. Drop them (it is only a cache).
                conn.execute("DROP TABLE semantic_cache")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    tenant TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    normalized_prompt TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (tenant, prompt_hash, model)
                )
                """
            )

    def lookup(self, prompt: str, model: str, *, tenant: str = "default") -> CacheHit | None:
        """Find an unexpired exact or semantically similar cached response for ``tenant`` only."""
        normed = normalize_prompt(prompt)
        if not normed:
            return None

        prompt_hash = hashlib.sha256(normed.encode("utf-8")).hexdigest()
        cutoff = time.time() - self._ttl_seconds

        with self._connect() as conn:
            exact_row = conn.execute(
                """
                SELECT response_text, prompt_tokens, completion_tokens
                FROM semantic_cache
                WHERE tenant = ? AND prompt_hash = ? AND model = ? AND created_at >= ?
                """,
                (tenant, prompt_hash, model, cutoff),
            ).fetchone()
            if exact_row is not None:
                return CacheHit(
                    response_text=str(exact_row[0]),
                    similarity=1.0,
                    exact=True,
                    prompt_tokens=int(exact_row[1]),
                    completion_tokens=int(exact_row[2]),
                )

            query_vec = embed_text(normed)
            rows = conn.execute(
                """
                SELECT embedding_json, response_text, prompt_tokens, completion_tokens
                FROM semantic_cache
                WHERE tenant = ? AND model = ? AND created_at >= ?
                ORDER BY created_at DESC
                LIMIT 250
                """,
                (tenant, model, cutoff),
            ).fetchall()

        best_sim = -1.0
        best_row: tuple[str, int, int] | None = None
        for emb_json, resp_text, p_tok, c_tok in rows:
            candidate_vec = np.asarray(json.loads(emb_json), dtype=np.float32)
            sim = float(np.dot(query_vec, candidate_vec))
            if sim > best_sim:
                best_sim = sim
                best_row = (str(resp_text), int(p_tok), int(c_tok))

        if best_row is not None and best_sim >= self._threshold:
            return CacheHit(
                response_text=best_row[0],
                similarity=round(best_sim, 4),
                exact=False,
                prompt_tokens=best_row[1],
                completion_tokens=best_row[2],
            )
        return None

    def store(
        self,
        prompt: str,
        model: str,
        response_text: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        tenant: str = "default",
    ) -> None:
        """Persist sanitized prompt embedding and response into the ``tenant``'s cache partition."""
        normed = normalize_prompt(prompt)
        if not normed:
            return

        prompt_hash = hashlib.sha256(normed.encode("utf-8")).hexdigest()
        emb_json = json.dumps(embed_text(normed).tolist())
        now = time.time()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO semantic_cache (
                    tenant, prompt_hash, model, normalized_prompt, embedding_json,
                    response_text, prompt_tokens, completion_tokens, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tenant, prompt_hash, model, normed, emb_json, response_text, prompt_tokens, completion_tokens, now),
            )
