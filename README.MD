# University Policy Assistant Q&A ChatBot

A Streamlit Q&A assistant that answers questions from  PAF-IAST university policy and procedure manuals using retrieval-augmented generation (RAG).

- **Embeddings:** local HuggingFace `all-MiniLM-L6-v2` (cached under `models/`)
- **Vector DB:** Pinecone (production) · Chroma / FAISS (local testing)
- **LLM:** Groq Cloud (`openai/gpt-oss-120b` by default)

## Repository layout

```text
RAG-Bot/
├── app.py # Streamlit entry point
├── ragbot/ # Core Python package
│ ├── config.py
│ ├── document_processor.py
│ ├── embeddings_store.py
│ └── rag_pipeline.py
├── Docs/ # Source manuals (PDF / TXT only — 5 PDFs + 1 TXT)
├── models/ # Local embedding model cache
├── scripts/ # scripts
├── validation/ # Grounded Q&A validation set
├── requirements.txt
└── .env
```

## Setup

```powershell
# 1. Create / activate virtualenv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
.env
# seting GROQ_API_KEY and PINECONE_API_KEY, VECTOR_DB=pinecone or faiss or chorma and other embedding model

# 4. Download embedding model once (offline reuse afterwards)
python scripts\download_embedding_model.py
```

## Run the app

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the URL shown in the terminal (default port is set in `.streamlit/config.toml`).

In the sidebar, click **Index / Re-index Documents** once before chatting.

## Switch vector databases

In `.env`:

| Value | Use case |
|---|---|
| `VECTOR_DB=pinecone` | Production / shared index |
| `VECTOR_DB=chroma` | Local testing |
| `VECTOR_DB=faiss` | Local benchmark |

After switching to Chroma or FAISS for the first time:

```powershell
python scripts\test_docs.py --index
```

## Main scripts for Project

```powershell
# Load / split smoke test
python scripts\test_docs.py

# Index into the configured vector DB
python scripts\test_docs.py --index

# Validate Q&A set integrity
python validation\check_validation.py

# Regenerate workflow diagrams
python scripts\create_workflow_diagram.py
python scripts\create_ingestion_workflow_diagram.py
```

## Validation

Grounded test cases live in:

- `validation/validation_set.json`
- `validation/validation_set.csv`

To verify answers and expected source documents.

## Diagrams

- `assets/diagrams/RAG_Bot_Workflow.png` — end-to-end architecture
- `assets/diagrams/RAG_Bot_Ingestion_Chunking_Workflow.png` — ingestion & chunking detail
