"""Central configuration and configurable LLM provider factory for ClaimGuard."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


class Settings(BaseModel):
    """Runtime settings loaded from environment variables and .env."""

    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower())
    llm_fallback_order: list[str] = Field(
        default_factory=lambda: [
            item.strip().lower()
            for item in os.getenv("LLM_FALLBACK_ORDER", "gemini,openai,ollama,mock").split(",")
            if item.strip()
        ]
    )
    google_api_key: str = Field(
        default_factory=lambda: (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    )
    gemini_model: str = Field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip())

    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip())

    ollama_base_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip())
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1:8b").strip())

    llm_temperature: float = Field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.0")))
    llm_timeout_seconds: int = Field(default_factory=lambda: int(os.getenv("LLM_TIMEOUT_SECONDS", "45")))
    llm_max_retries: int = Field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "2")))

    sqlite_db_path: Path = Field(
        default_factory=lambda: _resolve_path(os.getenv("SQLITE_DB_PATH", "data/claimguard.db"))
    )
    chroma_persist_dir: Path = Field(
        default_factory=lambda: _resolve_path(os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db"))
    )
    chroma_collection_name: str = Field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION_NAME", "claimguard_policies").strip()
    )
    policies_dir: Path = Field(
        default_factory=lambda: _resolve_path(os.getenv("POLICIES_DIR", "data/policies"))
    )

    embedding_provider: str = Field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "local").strip().lower())
    gemini_embedding_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004").strip()
    )
    openai_embedding_model: str = Field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
    )
    rag_top_k: int = Field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "4")))
    rag_min_relevance_score: float = Field(
        default_factory=lambda: float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.22"))
    )
    rag_chunk_size: int = Field(default_factory=lambda: int(os.getenv("RAG_CHUNK_SIZE", "900")))
    rag_chunk_overlap: int = Field(default_factory=lambda: int(os.getenv("RAG_CHUNK_OVERLAP", "120")))

    stp_payable_limit_inr: float = Field(
        default_factory=lambda: float(os.getenv("STP_PAYABLE_LIMIT_INR", "50000.0"))
    )
    high_frequency_claim_threshold: int = Field(
        default_factory=lambda: int(os.getenv("HIGH_FREQUENCY_CLAIM_THRESHOLD", "3"))
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()


def reset_settings_cache() -> Settings:
    """Clear cached settings (useful in tests or after dynamic env updates)."""
    get_settings.cache_clear()
    return get_settings()


_OLLAMA_PROBE_CACHE: dict[str, tuple[bool, float]] = {}


def _is_ollama_reachable(base_url: str, timeout: float = 0.2) -> bool:
    """Quickly probe whether a local Ollama server is listening (cached 10s)."""
    import socket
    import time
    from urllib.parse import urlparse
    import urllib.request

    now = time.monotonic()
    cached = _OLLAMA_PROBE_CACHE.get(base_url)
    if cached and (now - cached[1]) < 10.0:
        return cached[0]

    parsed = urlparse(base_url)
    host = "127.0.0.1" if parsed.hostname in ("localhost", None) else parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    reachable = False
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=0.5) as resp:
            reachable = resp.status == 200
    except Exception:
        reachable = False

    _OLLAMA_PROBE_CACHE[base_url] = (reachable, now)
    return reachable


def get_llm_candidates(
    preferred_provider: str | None = None,
    settings: Settings | None = None,
) -> list[str]:
    """Return ordered LLM provider chain honoring preference and fallback order."""
    cfg = settings or get_settings()
    primary = (preferred_provider or cfg.llm_provider or "gemini").strip().lower()
    if primary in ("mock", "deterministic", "offline"):
        return ["mock"]

    chain: list[str] = []
    if primary != "auto":
        chain.append(primary)
    for item in cfg.llm_fallback_order:
        norm = "mock" if item in ("mock", "deterministic", "offline") else item
        if norm not in chain:
            chain.append(norm)
    if "mock" not in chain:
        chain.append("mock")
    return chain


def build_chat_model(
    provider: str,
    settings: Settings | None = None,
) -> tuple[Any | None, str]:
    """Instantiate a LangChain chat model, or return (None, 'mock:offline-engine') for offline mode."""
    cfg = settings or get_settings()
    provider_norm = provider.strip().lower()

    if provider_norm in ("mock", "deterministic", "offline"):
        return None, "mock:offline-engine"

    if provider_norm == "gemini":
        if not cfg.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY / GEMINI_API_KEY is not configured.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=cfg.gemini_model,
            google_api_key=cfg.google_api_key,
            temperature=cfg.llm_temperature,
            timeout=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
        return llm, f"gemini:{cfg.gemini_model}"

    if provider_norm == "openai":
        if not cfg.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=cfg.openai_model,
            api_key=cfg.openai_api_key,
            temperature=cfg.llm_temperature,
            timeout=cfg.llm_timeout_seconds,
            max_retries=cfg.llm_max_retries,
        )
        return llm, f"openai:{cfg.openai_model}"

    if provider_norm == "ollama":
        if not _is_ollama_reachable(cfg.ollama_base_url):
            raise RuntimeError(f"Ollama server not reachable at {cfg.ollama_base_url}.")
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=cfg.ollama_model,
            base_url=cfg.ollama_base_url,
            temperature=cfg.llm_temperature,
        )
        return llm, f"ollama:{cfg.ollama_model}"

    raise ValueError(f"Unsupported LLM provider: {provider}")


def resolve_chat_model(
    preferred_provider: str | None = None,
    settings: Settings | None = None,
) -> tuple[Any | None, str, list[str]]:
    """Resolve the first available chat model across the fallback chain."""
    cfg = settings or get_settings()
    skipped: list[str] = []
    for candidate in get_llm_candidates(preferred_provider=preferred_provider, settings=cfg):
        try:
            model, label = build_chat_model(candidate, settings=cfg)
            return model, label, skipped
        except Exception as exc:
            skipped.append(f"{candidate}: {exc}")
    return None, "mock:offline-engine", skipped
