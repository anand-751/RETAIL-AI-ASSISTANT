from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from config import get_settings

logger = logging.getLogger(__name__)


class CacheClient:
    """Thin Redis JSON cache wrapper that degrades gracefully if Redis is unavailable."""

    def __init__(self, redis_url: str | None = None, default_ttl: int | None = None) -> None:
        settings = get_settings()
        self.redis_url = redis_url or settings.redis_url
        self.default_ttl = default_ttl if default_ttl is not None else settings.cache_ttl_seconds
        self._client: Any = None
        self._disabled = False

    def _get_client(self) -> Any:
        if self._disabled:
            return None
        if self._client is not None:
            return self._client
        try:
            import redis

            client = redis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=0.5)
            client.ping()
            self._client = client
            return self._client
        except Exception as exc:
            logger.debug("Redis unavailable, running without cache: %s", exc)
            self._disabled = True
            return None

    @staticmethod
    def make_key(prefix: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"retail_ai:{prefix}:{digest}"

    def get_json(self, key: str) -> dict[str, Any] | None:
        client = self._get_client()
        if client is None:
            return None
        try:
            data = client.get(key)
            return json.loads(data) if data else None
        except Exception:
            return None

    def set_json(self, key: str, value: dict[str, Any], ttl: int | None = None) -> None:
        client = self._get_client()
        if client is None:
            return
        try:
            client.setex(key, ttl or self.default_ttl, json.dumps(value, default=str))
        except Exception:
            pass
