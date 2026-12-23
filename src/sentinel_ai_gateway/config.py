"""Runtime configuration for sentinel-ai-gateway."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Repo root when running from a source checkout. In a non-editable install (e.g. Docker) this
# resolves inside site-packages, so deployments should set SENTINEL_DB_PATH explicitly.
PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STATE_DB = PACKAGE_ROOT / "data" / "gateway_state.db"


@dataclass(frozen=True)
class Settings:
    """Gateway settings loaded from environment variables with optional overrides."""

    state_db_path: Path = DEFAULT_STATE_DB
    gemini_api_key: str | None = None
    default_model: str = "gemini-2.5-flash"
    cache_similarity_threshold: float = 0.86
    cache_ttl_seconds: int = 3600
    rate_limit_requests: int = 30
    rate_limit_window_seconds: int = 60
    injection_block_threshold: float = 0.70
    # Accepted API keys for /v1 routes. Empty tuple = auth disabled (local demo only).
    api_keys: tuple[str, ...] = ()

    @property
    def auth_enabled(self) -> bool:
        """True when at least one API key is configured."""
        return bool(self.api_keys)

    @classmethod
    def from_env(
        cls,
        *,
        api_key_override: str | None = None,
        db_path_override: Path | None = None,
    ) -> Settings:
        """Build Settings from environment variables."""
        raw_db = os.getenv("SENTINEL_DB_PATH")
        db_path = db_path_override or (Path(raw_db) if raw_db else DEFAULT_STATE_DB)
        api_key = (api_key_override or os.getenv("GEMINI_API_KEY") or "").strip() or None
        model = os.getenv("SENTINEL_DEFAULT_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        raw_keys = os.getenv("SENTINEL_API_KEYS", "")
        api_keys = tuple(k.strip() for k in raw_keys.split(",") if k.strip())
        return cls(
            state_db_path=db_path,
            gemini_api_key=api_key,
            default_model=model,
            api_keys=api_keys,
        )
