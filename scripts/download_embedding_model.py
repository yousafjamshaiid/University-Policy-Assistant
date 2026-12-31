"""
Download the embedding model once into models/.

After this succeeds, the RAG bot loads weights offline from disk and will not
hit HuggingFace Hub again.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragbot.embeddings_store import ensure_embedding_model, is_embedding_model_cached


def main() -> int:
    if is_embedding_model_cached():
        print("Embedding model already cached. Nothing to download.")
        path = ensure_embedding_model(status_callback=print)
        print(f"Path: {path}")
        return 0

    path = ensure_embedding_model(status_callback=print)
    print(f"Done. Future runs will load from: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
