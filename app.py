"""
University RAG Bot — Streamlit UI
==================================
A student-facing Q&A interface powered by:
  • HuggingFace sentence-transformers (free local embeddings)
  • Pinecone           (vector database)
  • Groq Cloud         (free LLM inference)
"""
from __future__ import annotations

import uuid

import streamlit as st

from ragbot import config

VECTOR_DB_LABELS = {
    "pinecone": "Pinecone",
    "chroma": "Chroma",
    "faiss": "FAISS",
}
vector_db_label = VECTOR_DB_LABELS.get(config.VECTOR_DB, config.VECTOR_DB)

# ── Page config is first Streamlit call) ─────────
st.set_page_config(
    page_title="University Policy Bot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state bootstrap ─────────────
st.session_state.setdefault("messages", [])
st.session_state.setdefault("indexed", False)


# ── Load RAGBot (cached for the whole session) ───────────────────────────
@st.cache_resource(show_spinner=False)
def get_bot():
    from ragbot.rag_pipeline import RAGBot  # noqa: PLC0415
    return RAGBot()


# ── Credentials check ──────
groq_key = config.GROQ_API_KEY
pine_key = config.PINECONE_API_KEY
pinecone_required = config.VECTOR_DB == "pinecone"
creds_ok = bool(groq_key and (pine_key or not pinecone_required))


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🎓 University Policy Bot")
    st.caption(f"Powered by Groq Cloud + {vector_db_label}")
    st.divider()

    # ── Credential status ─────────────────────────────────────────────────────
    if creds_ok:
        st.success("Required configuration loaded", icon=":material/key:")
    else:
        missing = ["GROQ_API_KEY"] if not groq_key else []
        if pinecone_required and not pine_key:
            missing.append("PINECONE_API_KEY")
        st.error(
            f"Missing required setting(s): {', '.join(missing)}.",
            icon=":material/error:",
        )
        with st.expander("Setup instructions"):
            pinecone_step = (
                "3. Add your **Pinecone** key -> [app.pinecone.io](https://app.pinecone.io)"
                if pinecone_required
                else f"3. Local vector DB is set to `{config.VECTOR_DB}`; Pinecone is not required"
            )
            st.markdown(
                f"""
1. Copy `.env.example` → `.env`
2. Add your **Groq** key -> [console.groq.com](https://console.groq.com)
{pinecone_step}
4. Restart this app
                """
            )

    st.divider()

    # ── Document index controls ───────────────────────────────────────────────
    st.subheader(":material/folder_open: Document Index")

    if creds_ok:
        bot = get_bot()
        docs = bot.list_docs()

        if docs:
            with st.expander(f"{len(docs)} file(s) in Docs/", expanded=False):
                for d in docs:
                    st.markdown(f"- `{d}`")
        else:
            st.info(
                "Drop PDF / TXT / MD files into the **Docs/** folder, then index them.",
                icon=":material/info:",
            )

        if st.button(
            ":material/refresh: Index / Re-index Documents",
            width="stretch",
        ):
            if not docs:
                st.warning("No documents found in Docs/ folder.")
            else:
                log_box = st.empty()
                log_lines: list[str] = []

                def on_status(msg: str) -> None:
                    log_lines.append(msg)
                    log_box.markdown("\n\n".join(log_lines))

                with st.spinner("Indexing…"):
                    n = bot.index_documents(status_callback=on_status)
                if n:
                    st.session_state.indexed = True
                    st.success(f"Indexed **{n}** chunks!", icon=":material/check_circle:")
                else:
                    st.warning("Indexing returned 0 chunks.")

        with st.expander(":material/bar_chart: Index stats", expanded=False):
            stats = bot.index_stats()
            for k, v in stats.items():
                st.markdown(f"**{k}**: `{v}`")

    st.divider()

    # ── Settings display ──────────────────────────────────────────────────────
    st.subheader(":material/settings: Settings")
    st.markdown(f"**LLM:** `{config.GROQ_MODEL}`")
    st.markdown(f"**Vector DB:** `{config.VECTOR_DB}`")
    st.markdown(f"**Embeddings:** `{config.EMBEDDING_MODEL}` (local cache)")
    st.markdown(f"**Top-K chunks:** `{config.TOP_K}`")
    if config.VECTOR_DB == "pinecone":
        st.markdown(f"**Index:** `{config.PINECONE_INDEX_NAME}`")
    elif config.VECTOR_DB == "chroma":
        st.markdown(f"**Collection:** `{config.CHROMA_COLLECTION_NAME}`")
        st.markdown(f"**Local path:** `{config.CHROMA_DIR}`")
    else:
        st.markdown(f"**Local path:** `{config.FAISS_DIR}`")

    st.divider()

    if st.button(":material/delete: Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()


# ── Page header ────────────────────────────────────────────────────────────────
st.title("🎓 University Policy Assistant")
st.caption(
    "Ask anything about university policies, regulations, and procedures. "
    "Answers are grounded in official manual documents."
)

if not creds_ok:
    st.warning(
        "Configure your API keys in `.env` before chatting.",
        icon=":material/warning:",
    )
    st.stop()

bot = get_bot()
history = st.session_state.messages

# ── Suggestion chips (shown only on empty chat) ───────────────────────────────
SUGGESTIONS = {
    ":blue[:material/help:] Late submission policy": "What is the late submission policy?",
    ":green[:material/school:] Grading system": "How does the grading system work?",
    ":orange[:material/event:] Exam regulations": "What are the exam rules and regulations?",
    ":red[:material/assignment:] Plagiarism policy": "What is the plagiarism and academic integrity policy?",
    ":violet[:material/apartment:] Hostel rules": "What are the hostel accommodation rules?",
}

# ── Draw persisted chat history (single source of truth) ───────────────────────
for msg in history:
    avatar = ":material/school:" if msg["role"] == "assistant" else None
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            unique_sources = list(dict.fromkeys(msg["sources"]))
            source_text = " · ".join(f"`{s}`" for s in unique_sources)
            st.caption(f":material/description: Sources: {source_text}")

# ── Collect new prompt (typed or suggestion) ───────────────────────────────────
prompt: str | None = None

if not history:
    suggestions_slot = st.empty()
    selected = suggestions_slot.pills(
        "Try asking:",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="starter_suggestions",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
        suggestions_slot.empty()

typed = st.chat_input(
    "Ask a question about university policies…",
    submit_mode="disable",
)
if typed:
    prompt = typed

# ── Handle submitted question ─────────────────────────────────────────────────
if prompt:
    # Keep prior turns for the LLM before appending the new user message.
    prior_turns = list(history)

    history.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    answer = ""
    sources: list[str] = []

    with st.chat_message("assistant", avatar=":material/school:"):
        with st.status(":shimmer[Searching policy documents…]", type="compact") as status:
            with st.status("Retrieving relevant chunks", type="step"):
                source_docs = []
                try:
                    answer, source_docs = bot.query(
                        prompt,
                        chat_history=prior_turns,
                    )
                    sources = [
                        d.metadata.get("source", "unknown") for d in source_docs
                    ]
                    for s in dict.fromkeys(sources):
                        st.markdown(f"- `{s}`")
                except Exception as exc:  # noqa: BLE001
                    answer = f"An error occurred: {exc}"
                    st.error(answer)
            status.update(
                label=f"Found {len(source_docs)} relevant passages",
                state="complete",
            )

        if not answer.startswith("An error occurred:"):
            st.markdown(answer)

        if sources:
            unique_sources = list(dict.fromkeys(sources))
            source_text = " · ".join(f"`{s}`" for s in unique_sources)
            st.caption(f":material/description: Sources: {source_text}")

    # Persist assistant turn so the last message survives the next rerun.
    history.append(
        {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )
    st.session_state.messages = history
    # Redraw from session history so sidebar clicks cannot drop the last turn.
    st.rerun()
