"""
Document ingestion utilities.
Supports PDF, plain-text (.txt), and Markdown (.md) files from the Docs folder.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document

from ragbot import config


# ── helpers ───

def _doc_id(filepath: str, chunk_index: int) -> str:
    """Deterministic chunk ID so re-ingestion is idempotent."""
    h = hashlib.md5(filepath.encode()).hexdigest()[:8]
    return f"{h}-{chunk_index}"


def _load_file(filepath: str) -> List[Document]:
    """Load a single file, returning a list of LangChain Documents."""
    ext = Path(filepath).suffix.lower()
    try:
        if ext == ".pdf":
            loader = PyPDFLoader(filepath)
        elif ext in {".md", ".markdown"}:
            loader = UnstructuredMarkdownLoader(filepath)
        else:  # .txt and anything else treated as plain text
            loader = TextLoader(filepath, encoding="utf-8")
        return loader.load()
    except Exception as exc:  # noqa: BLE001
        print(f"[DocumentProcessor] WARNING: could not load '{filepath}': {exc}")
        return []


def _enrich_metadata(docs: List[Document], filepath: str) -> List[Document]:
    """Normalise source metadata to just the filename (loaders set the full path)."""
    fname = os.path.basename(filepath)
    for doc in docs:
        page = doc.metadata.get("page")
        doc.metadata["source"] = fname
        doc.metadata["filepath"] = filepath
        doc.metadata["filetype"] = Path(filepath).suffix.lower().lstrip(".")
        if isinstance(page, int):
            # PyPDFLoader uses zero-based pages; show human-friendly page numbers.
            doc.metadata["page"] = page + 1
    return docs


# ── public API ────

def load_documents(docs_dir: str | None = None) -> List[Document]:
    """
    Recursively load all supported files from *docs_dir*.
    Returns raw (un-chunked) Document objects.
    """
    folder = docs_dir or config.DOCS_DIR
    supported = {".pdf", ".txt", ".md", ".markdown"}
    all_docs: List[Document] = []

    for root, _dirs, files in os.walk(folder):
        for fname in files:
            if Path(fname).suffix.lower() in supported:
                fpath = os.path.join(root, fname)
                raw = _load_file(fpath)
                enriched = _enrich_metadata(raw, fpath)
                all_docs.extend(enriched)

    return all_docs


def split_documents(
    docs: List[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """
    Split documents into chunks and assign stable IDs.
    Returns a list of chunk Documents with metadata['chunk_id'].
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or config.CHUNK_SIZE,
        chunk_overlap=chunk_overlap or config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Assign stable IDs (used as Pinecone vector IDs)
    for i, chunk in enumerate(chunks):
        src = chunk.metadata.get("filepath", f"doc-{i}")
        page = chunk.metadata.get("page", "na")
        chunk.metadata["chunk_id"] = _doc_id(f"{src}:{page}", i)
        chunk.metadata["chunk_index"] = i

    return chunks


def ingest_docs(docs_dir: str | None = None) -> List[Document]:
    """
    Full pipeline: load → split → return chunks.
    Call this once to prepare data for embedding.
    """
    raw = load_documents(docs_dir)
    if not raw:
        return []
    return split_documents(raw)


def list_source_files(docs_dir: str | None = None) -> List[str]:
    """Return names of all supported files in the Docs folder."""
    folder = docs_dir or config.DOCS_DIR
    supported = {".pdf", ".txt", ".md", ".markdown"}
    result = []
    for root, _dirs, files in os.walk(folder):
        for fname in files:
            if Path(fname).suffix.lower() in supported:
                result.append(os.path.relpath(os.path.join(root, fname), folder))
    return sorted(result)
