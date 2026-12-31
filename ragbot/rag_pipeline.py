"""
Core RAG pipeline.
  - Embedding  : HuggingFace sentence-transformers
  - Vector DB  : Pinecone (prod), Chroma / FAISS (local)
  - LLM        : Groq Cloud (free tier)
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, List, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from ragbot import config
from ragbot.document_processor import ingest_docs, list_source_files
from ragbot.embeddings_store import ensure_embedding_model


# ── System prompt ──────# 

SYSTEM_PROMPT = """You are a helpful university assistant that answers student questions
based strictly on the official university policy and manual documents provided below.

Guidelines:
- Answer only from the retrieved context. If the answer is not found, say so clearly.
- Be concise, polite, and student-friendly.
- Always cite the source document name when possible.
- Use prior chat turns only to resolve follow-up references (for example "that",
  "it", or "the previous step"). Do not invent facts from chat history alone.
- If a question is out of scope (not in any policy document), suggest the student
  visit the relevant administrative office.

Retrieved context:
{context}"""


# ── RAGBot class ────# 
class RAGBot:
    """
    Wraps embedding, Pinecone index, and Groq LLM into a single RAG interface.
    """

    def __init__(self) -> None:
        self._embeddings: HuggingFaceEmbeddings | None = None
        self._vectorstore: Any | None = None
        self._llm: ChatGroq | None = None
        self._pc: Pinecone | None = None

    # ── initialisation ────#

    def _get_embeddings(self) -> HuggingFaceEmbeddings:
        if self._embeddings is None:
            # Load from local models/ folder; download only if missing.
            local_model = ensure_embedding_model()
            self._embeddings = HuggingFaceEmbeddings(
                model_name=local_model,
                model_kwargs={
                    "device": "cpu",
                    "local_files_only": True,
                },
                encode_kwargs={"normalize_embeddings": True},
                show_progress=False,
            )
        return self._embeddings

    def _get_pinecone(self) -> Pinecone:
        if self._pc is None:
            if not config.PINECONE_API_KEY:
                raise EnvironmentError("PINECONE_API_KEY is not set. See .env.example.")
            self._pc = Pinecone(api_key=config.PINECONE_API_KEY)
        return self._pc

    def _ensure_index(self) -> None:
        """Create Pinecone index if it does not exist yet."""
        pc = self._get_pinecone()
        existing = [idx.name for idx in pc.list_indexes()]
        if config.PINECONE_INDEX_NAME not in existing:
            pc.create_index(
                name=config.PINECONE_INDEX_NAME,
                dimension=config.EMBEDDING_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=config.PINECONE_ENVIRONMENT),
            )
            # Wait until the index is ready
            while not pc.describe_index(config.PINECONE_INDEX_NAME).status["ready"]:
                time.sleep(1)

    def _get_vectorstore(self) -> Any:
        if self._vectorstore is None:
            if config.VECTOR_DB == "pinecone":
                self._ensure_index()
                self._vectorstore = PineconeVectorStore(
                    index_name=config.PINECONE_INDEX_NAME,
                    embedding=self._get_embeddings(),
                    pinecone_api_key=config.PINECONE_API_KEY,
                )
            elif config.VECTOR_DB == "chroma":
                from langchain_chroma import Chroma  # noqa: PLC0415

                self._vectorstore = Chroma(
                    collection_name=config.CHROMA_COLLECTION_NAME,
                    embedding_function=self._get_embeddings(),
                    persist_directory=config.CHROMA_DIR,
                )
            elif config.VECTOR_DB == "faiss":
                self._vectorstore = self._load_faiss_vectorstore()
            else:
                raise ValueError(f"Unsupported VECTOR_DB: {config.VECTOR_DB}")
        return self._vectorstore

    def _load_faiss_vectorstore(self) -> Any:
        """Load a persisted FAISS index for querying."""
        index_path = Path(config.FAISS_DIR) / "index.faiss"
        if not index_path.exists():
            raise EnvironmentError(
                "FAISS index is not created yet. Index documents before querying."
            )

        from langchain_community.vectorstores import FAISS  # noqa: PLC0415

        return FAISS.load_local(
            config.FAISS_DIR,
            self._get_embeddings(),
            allow_dangerous_deserialization=True,
        )

    def _get_llm(self) -> ChatGroq:
        if self._llm is None:
            if not config.GROQ_API_KEY:
                raise EnvironmentError("GROQ_API_KEY is not set. See .env.example.")
            llm_kwargs: dict[str, Any] = {
                "api_key": config.GROQ_API_KEY,
                "model": config.GROQ_MODEL,
                "temperature": 0.1,
                "max_tokens": 1024,
            }
            # GPT-OSS models support reasoning_effort on GroqCloud.
            if config.GROQ_MODEL.startswith("openai/gpt-oss"):
                llm_kwargs["reasoning_effort"] = "medium"
            self._llm = ChatGroq(**llm_kwargs)
        return self._llm

    # ── public API ─── #

    def index_documents(self, status_callback=None) -> int:
        """
        Load documents from Docs/, split, embed, and upsert into Pinecone.
        Returns the number of chunks indexed.
        *status_callback(msg: str)* is called with progress messages if provided.
        """
        def _cb(msg: str) -> None:
            if status_callback:
                status_callback(msg)

        _cb("Loading documents from Docs/ folder...")
        chunks = ingest_docs()
        if not chunks:
            _cb("No documents found in Docs/ folder.")
            return 0

        _cb(
            f"Split into {len(chunks)} chunks. "
            f"Embedding and indexing with {config.VECTOR_DB}..."
        )

        texts = [c.page_content for c in chunks]
        metadatas = [c.metadata for c in chunks]
        ids = [c.metadata["chunk_id"] for c in chunks]

        if config.VECTOR_DB == "faiss":
            from langchain_community.vectorstores import FAISS  # noqa: PLC0415

            self._vectorstore = FAISS.from_texts(
                texts=texts,
                embedding=self._get_embeddings(),
                metadatas=metadatas,
                ids=ids,
            )
            Path(config.FAISS_DIR).mkdir(parents=True, exist_ok=True)
            self._vectorstore.save_local(config.FAISS_DIR)
            _cb(f"Saved {len(chunks)} chunks to FAISS at {config.FAISS_DIR}.")
        else:
            if config.VECTOR_DB == "pinecone":
                self._ensure_index()

            vs = self._get_vectorstore()
            # Upsert in batches of 100 to stay within hosted vector DB limits.
            batch = 100
            for start in range(0, len(texts), batch):
                vs.add_texts(
                    texts=texts[start : start + batch],
                    metadatas=metadatas[start : start + batch],
                    ids=ids[start : start + batch],
                )
                _cb(f"  Uploaded {min(start + batch, len(texts))}/{len(texts)} chunks.")

        _cb(f"Indexed {len(chunks)} chunks successfully.")
        return len(chunks)

    def query(
        self,
        question: str,
        chat_history: List[dict] | None = None,
    ) -> Tuple[str, List[Document]]:
        """
        Answer *question* using RAG, optionally conditioned on prior chat turns.
        Returns (answer_text, source_documents).
        """
        # Prefer retrieval for the current question; if it's a short follow-up,
        # include the previous user question to improve recall.
        search_query = question
        if chat_history:
            prior_user = next(
                (
                    m["content"]
                    for m in reversed(chat_history)
                    if m.get("role") == "user" and m.get("content")
                ),
                None,
            )
            if prior_user and len(question.split()) <= 12:
                search_query = f"{prior_user}\n{question}"

        retriever = self._get_vectorstore().as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.TOP_K},
        )
        sources = retriever.invoke(search_query)
        context = self._format_context(sources)

        prompt_messages: list[tuple[str, str]] = [("system", SYSTEM_PROMPT)]
        for turn in self._recent_history(chat_history or []):
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                prompt_messages.append(("human", content))
            elif role == "assistant":
                prompt_messages.append(("ai", content))
        prompt_messages.append(("human", "{input}"))

        prompt = ChatPromptTemplate.from_messages(prompt_messages)
        messages = prompt.invoke({"context": context, "input": question})
        response = self._get_llm().invoke(messages)
        answer = getattr(response, "content", str(response))
        return answer, sources

    @staticmethod
    def _recent_history(chat_history: List[dict], max_messages: int = 8) -> List[dict]:
        """Keep only the most recent chat turns for the prompt window."""
        cleaned = [
            {"role": m.get("role"), "content": m.get("content", "")}
            for m in chat_history
            if m.get("role") in {"user", "assistant"} and m.get("content")
        ]
        return cleaned[-max_messages:]

    @staticmethod
    def _format_context(docs: List[Document]) -> str:
        """Format retrieved chunks with source metadata for the LLM prompt."""
        formatted = []
        for doc in docs:
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            location = f"{source}, page {page}" if page else source
            formatted.append(f"Source: {location}\n{doc.page_content}")
        return "\n\n".join(formatted)

    def index_stats(self) -> dict:
        """Return basic vector index stats."""
        try:
            if config.VECTOR_DB == "pinecone":
                pc = self._get_pinecone()
                existing = [idx.name for idx in pc.list_indexes()]
                if config.PINECONE_INDEX_NAME not in existing:
                    return {"status": "Index not created yet"}
                stats = pc.Index(config.PINECONE_INDEX_NAME).describe_index_stats()
                return {
                    "vector_db": "pinecone",
                    "total_vectors": stats.get("total_vector_count", 0),
                    "index_name": config.PINECONE_INDEX_NAME,
                    "dimension": config.EMBEDDING_DIM,
                }
            if config.VECTOR_DB == "chroma":
                vs = self._get_vectorstore()
                return {
                    "vector_db": "chroma",
                    "total_vectors": vs._collection.count(),  # noqa: SLF001
                    "collection": config.CHROMA_COLLECTION_NAME,
                    "persist_directory": config.CHROMA_DIR,
                    "dimension": config.EMBEDDING_DIM,
                }
            if config.VECTOR_DB == "faiss":
                vs = self._get_vectorstore()
                return {
                    "vector_db": "faiss",
                    "total_vectors": vs.index.ntotal,
                    "persist_directory": config.FAISS_DIR,
                    "dimension": config.EMBEDDING_DIM,
                }
            return {"error": f"Unsupported VECTOR_DB: {config.VECTOR_DB}"}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def list_docs(self) -> List[str]:
        """Return names of source files in the Docs folder."""
        return list_source_files()
