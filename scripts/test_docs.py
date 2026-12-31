"""Testing document loading, splitting, and optional vector indexing."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragbot import config
from ragbot.document_processor import list_source_files, load_documents, split_documents


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index",
        action="store_true",
        help="Also index chunks into the configured VECTOR_DB.",
    )
    parser.add_argument(
        "--query",
        default="",
        help="Optional test question to run after indexing/loading the vector store.",
    )
    args = parser.parse_args()

    files = list_source_files()
    print("Vector DB:", config.VECTOR_DB)
    print("Files found:", files)

    docs = load_documents()
    print("Raw docs:", len(docs))

    chunks = split_documents(docs)
    print("Chunks  :", len(chunks))
    if not chunks:
        print("No chunks were generated.")
        return 1

    print("Source  :", chunks[0].metadata.get("source"))
    print("Page    :", chunks[0].metadata.get("page", "n/a"))
    print("Content :", chunks[0].page_content[:80])
    print("\nAll chunks:")
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", "n/a")
        preview = chunk.page_content[:60]
        print(f"  [{i}] {source} p.{page} | {preview!r}")

    if args.index or args.query:
        from ragbot.rag_pipeline import RAGBot  # noqa: PLC0415

        bot = RAGBot()
        if args.index:
            indexed = bot.index_documents(status_callback=print)
            print("Indexed :", indexed)
        print("Stats   :", bot.index_stats())

        if args.query:
            answer, sources = bot.query(args.query)
            print("\nAnswer:")
            print(answer)
            print("\nSources:")
            for doc in sources:
                print(
                    "-",
                    doc.metadata.get("source", "unknown"),
                    "p.",
                    doc.metadata.get("page", "n/a"),
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
