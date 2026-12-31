"""
Local embedding-model cache.

Downloads sentence-transformers weights once into models/, then always loads
from that folder so HuggingFace Hub is not contacted again.
"""
from __future__ import annotations

import os
from pathlib import Path

from ragbot import config

# Avoid noisy Hub progress output when loading from the local cache.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

# Files that prove a saved SentenceTransformer model is present locally with following names
_LOCAL_MARKERS = ("modules.json", "config.json", "sentence_bert_config.json")


def embedding_model_dir() -> Path:
    """Absolute path where the embedding model is stored on disk."""
    return Path(config.EMBEDDING_MODEL_DIR)


def is_embedding_model_cached() -> bool:
    """Return True when a local copy of the embedding model already exists."""
    model_dir = embedding_model_dir()
    return model_dir.is_dir() and any((model_dir / name).exists() for name in _LOCAL_MARKERS)


def ensure_embedding_model(status_callback=None) -> str:
    """
    Ensure the embedding model exists under models/.

    Downloads from HuggingFace only on the first run, then returns the local
    directory path for subsequent offline loads.
    """
    def _cb(msg: str) -> None:
        if status_callback:
            status_callback(msg)

    model_dir = embedding_model_dir()
    if is_embedding_model_cached():
        _cb(f"Using cached embedding model at {model_dir}")
        return str(model_dir)

    _cb(
        f"Downloading embedding model '{config.EMBEDDING_MODEL}' once "
        f"into {model_dir}..."
    )
    model_dir.mkdir(parents=True, exist_ok=True)

    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    # Prefer the official hub id when the short alias is used.
    hub_name = config.EMBEDDING_MODEL
    if "/" not in hub_name:
        hub_name = f"sentence-transformers/{hub_name}"

    model = SentenceTransformer(hub_name)
    model.save(str(model_dir))
    _cb(f"Embedding model saved to {model_dir}")
    return str(model_dir)
