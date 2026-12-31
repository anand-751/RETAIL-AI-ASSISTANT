from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    google_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Database (PostgreSQL + pgvector recommended for production scale)
    database_url: str = "postgresql+psycopg://retail:retail@localhost:5432/retail_ai"

    # Redis cache (optional; gracefully degrades to no-op if unreachable)
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 300

    # Embeddings
    embedding_provider: Literal["gemini", "local", "none"] = "gemini"
    embedding_model: str = "models/text-embedding-004"
    embedding_dim: int = 768

    # Search defaults
    default_search_limit: int = 5
    max_search_limit: int = 25

    # API
    app_env: str = "development"
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
