"""
Streamlit Chat UI for RAG From Scratch with Company Docs
--------------------------------------------------------
Provides document ingestion (PDF/TXT/MD + out-of-the-box sample HR policy),
interactive chunking & retrieval controls, FAISS index telemetry, and a chat
interface with expandable "View Retrieved Sources" citations and similarity scores.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    NOT_FOUND_RESPONSE,
    RetrievedChunk,
    TextChunk,
    build_faiss_index,
    chunk_text,
    create_embeddings,
    extract_text,
    generate_grounded_answer,
    resolve_embedding_backend,
    resolve_llm_backend,
    search_faiss,
)

load_dotenv()

SAMPLE_DOC_PATH = Path(__file__).parent / "sample_docs" / "company_hr_policy.txt"

st.set_page_config(
    page_title="DocuMind RAG | Private Company Docs Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .source-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
        background-color: rgba(128, 128, 128, 0.05);
    }
    .source-meta {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
    }
    .score-badge {
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.78rem;
        background-color: rgba(16, 185, 129, 0.16);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .score-badge-low {
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.78rem;
        background-color: rgba(245, 158, 11, 0.16);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: rgba(59, 130, 246, 0.14);
        color: #3b82f6;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    defaults = {
        "messages": [],
        "chunks": [],
        "faiss_index": None,
        "index_stats": None,
        "index_signature": None,
        "pending_prompt": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _build_index(
    uploaded_files,
    use_sample_doc: bool,
    chunk_size: int,
    chunk_overlap: int,
    emb_backend: str,
    api_key_override: str | None,
) -> None:
    all_pages = []
    doc_names: list[str] = []

    if use_sample_doc and SAMPLE_DOC_PATH.exists():
        sample_pages = extract_text(SAMPLE_DOC_PATH)
        all_pages.extend(sample_pages)
        doc_names.append(SAMPLE_DOC_PATH.name)

    for uploaded in uploaded_files or []:
        pages = extract_text(uploaded, filename=uploaded.name)
        all_pages.extend(pages)
        doc_names.append(uploaded.name)

    if not all_pages:
        st.session_state.chunks = []
        st.session_state.faiss_index = None
        st.session_state.index_stats = None
        return

    chunks: list[TextChunk] = chunk_text(
        all_pages,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
    )

    if not chunks:
        st.session_state.chunks = []
        st.session_state.faiss_index = None
        st.session_state.index_stats = None
        return

    resolved_emb = resolve_embedding_backend(emb_backend)
    texts = [c.text for c in chunks]
    fallback_note = None
    try:
        embeddings = create_embeddings(
            texts,
            backend=resolved_emb,
            api_key=api_key_override or None,
        )
    except Exception as exc:
        if emb_backend == "auto" and resolved_emb == "local":
            resolved_emb = "offline-hash"
            fallback_note = f"Local HF model unavailable ({type(exc).__name__}); using offline-hash embedder."
            embeddings = create_embeddings(texts, backend="offline-hash")
        else:
            raise
    index = build_faiss_index(embeddings)

    st.session_state.chunks = chunks
    st.session_state.faiss_index = index
    st.session_state.index_stats = {
        "documents": doc_names,
        "num_docs": len(doc_names),
        "num_pages": len(all_pages),
        "num_chunks": len(chunks),
        "embedding_dim": int(embeddings.shape[1]),
        "embedding_backend": resolved_emb,
        "fallback_note": fallback_note,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }


def _render_sources(sources: list[RetrievedChunk]) -> None:
    label = f"View Retrieved Sources ({len(sources)} chunks)"
    with st.expander(label, expanded=False):
        if not sources:
            st.info("No chunks met the similarity threshold.")
            return
        for rank, item in enumerate(sources, start=1):
            c = item.chunk
            badge_cls = "score-badge" if item.score >= 0.35 else "score-badge-low"
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">
                        <span><strong>#{rank}</strong> &bull; <code>{c.source}</code> &bull; Page <strong>{c.page}</strong> &bull; Chunk <strong>{c.chunk_index}</strong> (chars {c.start_char}–{c.end_char})</span>
                        <span class="{badge_cls}">Cosine Similarity: {item.score:.4f}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.text(c.text)


def main() -> None:
    _init_session_state()

    with st.sidebar:
        st.header("Knowledge Base & Controls")

        uploaded_files = st.file_uploader(
            "Upload Company Docs (PDF / TXT / MD)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            help="Documents stay in local memory for this session.",
        )

        use_sample_doc = st.checkbox(
            "Include sample HR & IT policy",
            value=True,
            help="Loads sample_docs/company_hr_policy.txt so you can test immediately.",
        )

        st.divider()
        st.subheader("Chunking Parameters")
        chunk_size = st.slider(
            "Chunk Size (characters)",
            min_value=200,
            max_value=1500,
            value=500,
            step=50,
            help="Smaller chunks improve precision; larger chunks preserve broader context.",
        )
        max_overlap = max(0, chunk_size - 50)
        default_overlap = min(100, max_overlap)
        chunk_overlap = st.slider(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=max_overlap,
            value=default_overlap,
            step=25,
            help="Shared characters between consecutive chunks to prevent boundary loss.",
        )

        st.subheader("Retrieval & Grounding")
        top_k = st.slider(
            "Top-K Retrieved Chunks",
            min_value=1,
            max_value=10,
            value=4,
            step=1,
        )
        min_relevance = st.slider(
            "Min Similarity Guard",
            min_value=0.0,
            max_value=0.60,
            value=0.15,
            step=0.05,
            help="Queries whose best chunk falls below this cosine similarity trigger immediate refusal.",
        )

        st.subheader("Model Backends")
        emb_backend = st.selectbox(
            "Embedding Backend",
            options=["auto", "local", "openai", "gemini", "offline-hash"],
            index=0,
            help="'auto' picks OpenAI/Gemini if keyed, else local sentence-transformers, else offline hash.",
        )
        llm_backend = st.selectbox(
            "LLM Answer Backend",
            options=["auto", "openai", "gemini", "extractive-demo"],
            index=0,
            help="'extractive-demo' works with zero API keys by citing top matching policy sentences.",
        )

        api_key_input = st.text_input(
            "Optional API Key (OpenAI or Gemini)",
            type="password",
            help="Overrides .env for this session only (never saved to disk).",
        )

        rebuild_clicked = st.button("Rebuild FAISS Index", use_container_width=True, type="primary")
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        # Compute signature to auto-index on first launch or config change
        file_sig = tuple((f.name, f.size) for f in (uploaded_files or []))
        current_sig = (
            file_sig,
            use_sample_doc,
            chunk_size,
            chunk_overlap,
            emb_backend,
            bool(api_key_input),
        )

        if rebuild_clicked or st.session_state.index_signature != current_sig:
            with st.spinner("Extracting, chunking, embedding, and indexing..."):
                try:
                    _build_index(
                        uploaded_files=uploaded_files,
                        use_sample_doc=use_sample_doc,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        emb_backend=emb_backend,
                        api_key_override=api_key_input,
                    )
                    st.session_state.index_signature = current_sig
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")

        st.divider()
        st.subheader("Index Status")
        stats = st.session_state.index_stats
        if stats:
            st.markdown(
                f'<span class="status-pill">FAISS Ready &bull; {stats["num_chunks"]} vectors ({stats["embedding_dim"]}d)</span>',
                unsafe_allow_html=True,
            )
            col1, col2 = st.columns(2)
            col1.metric("Documents", stats["num_docs"])
            col2.metric("Pages", stats["num_pages"])
            col1.metric("Chunks", stats["num_chunks"])
            col2.metric("Dimension", stats["embedding_dim"])
            st.caption(
                f"**Embedder:** `{stats['embedding_backend']}` | "
                f"**LLM:** `{resolve_llm_backend(llm_backend)}`"
            )
            if stats.get("fallback_note"):
                st.caption(f"ℹ️ {stats['fallback_note']}")
            with st.expander("Indexed Documents", expanded=False):
                for doc in stats["documents"]:
                    st.write(f"- `{doc}`")
        else:
            st.warning("No documents indexed. Upload a PDF/TXT or enable the sample policy.")

    # Main Chat Area
    st.title("Company Docs RAG Assistant")
    st.caption(
        "Pure-Python RAG from scratch (`pypdf` + custom overlapping chunker + `faiss-cpu` cosine similarity) "
        "with strict anti-hallucination prompting and exact citations."
    )

    if not st.session_state.messages:
        st.markdown("**Try an example query:**")
        q_cols = st.columns(3)
        samples = [
            "How many PTO days do employees get and what is the carryover limit?",
            "What is the international workation policy and advance notice?",
            "What is the company's pet insurance reimbursement policy?",
        ]
        for col, sample_q in zip(q_cols, samples):
            if col.button(sample_q, use_container_width=True):
                st.session_state.pending_prompt = sample_q

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("model_used"):
                    st.caption(f"Engine: `{msg['model_used']}`")
                if "sources" in msg:
                    _render_sources(msg["sources"])

    user_query = st.chat_input("Ask a question about your uploaded company policies...")
    if not user_query and st.session_state.pending_prompt:
        user_query = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if st.session_state.faiss_index is None or not st.session_state.chunks:
                reply = NOT_FOUND_RESPONSE
                st.warning("Knowledge base is empty. Please upload a document or enable the sample policy.")
                st.markdown(reply)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "sources": [], "model_used": "none"}
                )
            else:
                with st.spinner("Searching FAISS index and generating grounded response..."):
                    try:
                        active_emb = st.session_state.index_stats["embedding_backend"]
                        q_vec = create_embeddings(
                            [user_query],
                            backend=active_emb,
                            api_key=api_key_input or None,
                        )
                        retrieved = search_faiss(
                            index=st.session_state.faiss_index,
                            query_embedding=q_vec,
                            chunks=st.session_state.chunks,
                            top_k=top_k,
                            min_score=0.0,
                        )
                        response = generate_grounded_answer(
                            query=user_query,
                            retrieved_chunks=retrieved,
                            backend=llm_backend,
                            api_key=api_key_input or None,
                            min_relevance_threshold=min_relevance,
                        )
                    except Exception as exc:
                        st.error(f"Query failed: {exc}")
                        response = None

                if response is not None:
                    st.markdown(response.answer)
                    st.caption(f"Engine: `{response.model_used}`")
                    _render_sources(response.sources)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response.answer,
                            "sources": response.sources,
                            "model_used": response.model_used,
                        }
                    )


if __name__ == "__main__":
    main()
