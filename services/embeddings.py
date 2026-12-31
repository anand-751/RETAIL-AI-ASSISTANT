from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed_query(self, text: str) -> list[float] | None: ...

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]] | None: ...


class NoOpEmbeddingProvider(EmbeddingProvider):
    def embed_query(self, text: str) -> list[float] | None:
        return None

    def embed_documents(self, texts: list[str]) -> list[list[float]] | None:
        return None


class GeminiEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str, api_key: str) -> None:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self._client = GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)

    def embed_query(self, text: str) -> list[float] | None:
        try:
            return self._client.embed_query(text)
        except Exception as exc:
            logger.warning("Gemini query embedding failed: %s", exc)
            return None

    def embed_documents(self, texts: list[str]) -> list[list[float]] | None:
        try:
            return self._client.embed_documents(texts)
        except Exception as exc:
            logger.warning("Gemini document embedding failed: %s", exc)
            return None


class LocalEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model, device="cpu")

    def embed_query(self, text: str) -> list[float] | None:
        try:
            return self._model.encode([text])[0].tolist()
        except Exception as exc:
            logger.warning("Local query embedding failed: %s", exc)
            return None

    def embed_documents(self, texts: list[str]) -> list[list[float]] | None:
        try:
            return [vec.tolist() for vec in self._model.encode(texts)]
        except Exception as exc:
            logger.warning("Local document embedding failed: %s", exc)
            return None


def get_embedding_provider() -> EmbeddingProvider:
    settings = get_settings()
    provider = settings.embedding_provider

    if provider == "none":
        return NoOpEmbeddingProvider()
    if provider == "local":
        try:
            return LocalEmbeddingProvider(settings.embedding_model)
        except Exception as exc:
            logger.warning("Local embeddings unavailable, falling back to NoOp: %s", exc)
            return NoOpEmbeddingProvider()
    if provider == "gemini":
        if not settings.google_api_key:
            return NoOpEmbeddingProvider()
        try:
            return GeminiEmbeddingProvider(settings.embedding_model, settings.google_api_key)
        except Exception as exc:
            logger.warning("Gemini embeddings unavailable, falling back to NoOp: %s", exc)
            return NoOpEmbeddingProvider()

    return NoOpEmbeddingProvider()
