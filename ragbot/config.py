"""
Central configuration — reads .env and exposes typed settings.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Package lives in ragbot
_PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _PACKAGE_DIR.parent

# loads .env from the project root it works regardless of CWD
load_dotenv(PROJECT_ROOT / ".env")


def _require(key: str) -> str:
    """Return the value of *key*, raising clearly if it is missing."""
    val = os.getenv(key)
    if not val:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            "Copy .env.example → .env and fill in your credentials."
        )
    return val


def _resolve_path(raw: str, default: Path) -> str:
    """Resolve absolute or project-relative paths."""
    value = raw or str(default)
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path)


# ── API keys (read lazily — no exception at import time) ──────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY") or os.getenv("groq_llm_api_key", "")
PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")

# ── Pinecone ─────────────────────────────────────────────────────────────────
PINECONE_ENVIRONMENT: str = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "university-rag")

# ── Vector database ──────────────────────────────────────────────────────────
VECTOR_DB: str = os.getenv("VECTOR_DB", "chroma").strip().lower()
VALID_VECTOR_DBS: set[str] = {"pinecone", "chroma", "faiss"}
if VECTOR_DB not in VALID_VECTOR_DBS:
    raise ValueError(
        f"Unsupported VECTOR_DB '{VECTOR_DB}'. "
        f"Choose one of: {', '.join(sorted(VALID_VECTOR_DBS))}."
    )

CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "university-rag")
CHROMA_DIR: str = _resolve_path(
    os.getenv("CHROMA_DIR", ""),
    PROJECT_ROOT / ".chroma",
)
FAISS_DIR: str = _resolve_path(
    os.getenv("FAISS_DIR", ""),
    PROJECT_ROOT / ".faiss",
)

# ── Embedding ────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "384"))
EMBEDDING_MODEL_DIR: str = _resolve_path(
    os.getenv("EMBEDDING_MODEL_DIR", ""),
    PROJECT_ROOT / "models" / EMBEDDING_MODEL.replace("/", "_"),
)

# ── LLM ──────────────────────────────────────────────────────────────────────
# Chat/completion models available on this Groq account
# Excludes Whisper (speech), Orpheus (TTS), and Prompt Guard (classifier) models.
SUPPORTED_GROQ_MODELS: set[str] = {
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-safeguard-20b",
    "qwen/qwen3.8-27b",
}
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
if GROQ_MODEL not in SUPPORTED_GROQ_MODELS:
    raise ValueError(
        f"Unsupported GROQ_MODEL '{GROQ_MODEL}'. "
        f"Choose one of: {', '.join(sorted(SUPPORTED_GROQ_MODELS))}."
    )

# ── RAG ──────────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K: int = int(os.getenv("TOP_K", "5"))

# ── Docs folder ──────────────────────────────────────────────────────────────
DOCS_DIR: str = _resolve_path(os.getenv("DOCS_DIR", ""), PROJECT_ROOT / "Docs")
