"""
RAG From Scratch Engine
-----------------------
Pure Python implementation of Retrieval-Augmented Generation without heavy
framework abstractions (no LangChain/LlamaIndex).

Core pipeline stages:
1. extract_text()             -> Parse PDF (pypdf) and TXT/MD documents page by page.
2. chunk_text()               -> Explicit overlapping sliding-window text chunker.
3. create_embeddings()        -> Dense L2-normalized vectors (local sentence-transformers,
                                 OpenAI, Gemini, or deterministic offline fallback).
4. build_faiss_index() /
   search_faiss()             -> Cosine similarity search via FAISS IndexFlatIP.
5. generate_grounded_answer() -> Strict context-only generation with page/chunk citations
                                 and anti-hallucination refusal guard.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Sequence

import faiss
import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

NOT_FOUND_RESPONSE = "I cannot find this information in the provided documents"

STRICT_SYSTEM_PROMPT = f"""You are a precise, trustworthy enterprise policy assistant.
Your ONLY knowledge source is the set of retrieved document excerpts provided in the user message.

STRICT GROUNDING RULES:
1. Answer the user's question using ONLY facts explicitly stated in the provided retrieved chunks.
2. Do NOT use outside knowledge, assumptions, or extrapolations.
3. Every factual claim must include an inline citation in the exact format:
   [Source: <filename>, Page <page>, Chunk <chunk_index>]
4. If the retrieved chunks do not contain enough information to answer the question, or if the question asks about something not covered in the chunks, you MUST reply with this exact sentence and nothing else:
{NOT_FOUND_RESPONSE}
5. Keep answers concise, structured, and accurate."""


@dataclass(frozen=True)
class PageContent:
    """Represents extracted text for a single page (or file for plain text)."""

    source: str
    page: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    """Represents a single overlapping text chunk with provenance metadata."""

    chunk_id: str
    source: str
    page: int
    chunk_index: int
    start_char: int
    end_char: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its cosine similarity score."""

    chunk: TextChunk
    score: float


@dataclass(frozen=True)
class RAGResponse:
    """Structured response returned by generate_grounded_answer()."""

    answer: str
    sources: list[RetrievedChunk]
    model_used: str
    grounded: bool
    fallback_reason: str | None = None


def _normalize_whitespace(text: str) -> str:
    """Collapse noisy spaces/tabs while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(
    file_input: str | Path | bytes | BinaryIO,
    filename: str | None = None,
) -> list[PageContent]:
    """
    Extract text page-by-page from a PDF or plain-text (.txt / .md) document.

    Args:
        file_input: File path, raw bytes, or binary file-like object (e.g. Streamlit UploadedFile).
        filename: Explicit filename (required when passing raw bytes; inferred otherwise).

    Returns:
        A list of PageContent records preserving document name and 1-based page numbers.
    """
    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        resolved_name = filename or path.name
        raw_bytes = path.read_bytes()
    elif isinstance(file_input, (bytes, bytearray)):
        resolved_name = filename or "uploaded_document"
        raw_bytes = bytes(file_input)
    else:
        resolved_name = filename or getattr(file_input, "name", "uploaded_document")
        if hasattr(file_input, "seek"):
            file_input.seek(0)
        raw_bytes = file_input.read()

    ext = Path(resolved_name).suffix.lower()

    if ext == ".pdf":
        reader = PdfReader(BytesIO(raw_bytes))
        pages: list[PageContent] = []
        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = _normalize_whitespace(raw_text)
            if cleaned:
                pages.append(PageContent(source=resolved_name, page=page_idx, text=cleaned))
        return pages

    if ext in {".txt", ".md", ""}:
        try:
            decoded = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            decoded = raw_bytes.decode("latin-1", errors="replace")
        cleaned = _normalize_whitespace(decoded)
        if not cleaned:
            return []
        return [PageContent(source=resolved_name, page=1, text=cleaned)]

    raise ValueError(f"Unsupported file format '{ext}'. Supported formats: .pdf, .txt, .md")


def _find_clean_split(text: str, start: int, target_end: int, min_end: int) -> int:
    """
    Look backward from target_end down to min_end for a natural text boundary
    (paragraph break -> newline -> sentence end -> whitespace) so chunks avoid
    cutting words in half whenever possible.
    """
    window = text[min_end:target_end]
    for separator in ("\n\n", "\n", ". ", "? ", "! ", " "):
        rel_idx = window.rfind(separator)
        if rel_idx != -1:
            split_pos = min_end + rel_idx + len(separator)
            if split_pos > start:
                return split_pos
    return target_end


def chunk_text(
    pages_or_text: Sequence[PageContent] | str,
    chunk_size: int = 500,
    overlap: int = 100,
    source: str = "document",
) -> list[TextChunk]:
    """
    Split extracted pages (or raw text) into overlapping fixed-window chunks.

    Explicitly implements sliding-window character chunking with boundary snapping:
    - Each chunk has at most `chunk_size` characters.
    - Consecutive chunks share roughly `overlap` characters of trailing/leading context
      to prevent answers split across boundaries from losing retrieval recall.

    Args:
        pages_or_text: Sequence of PageContent objects or a raw string.
        chunk_size: Maximum characters per chunk (must be > 0).
        overlap: Character overlap between adjacent chunks (0 <= overlap < chunk_size).
        source: Fallback source name if a raw string is passed.

    Returns:
        Ordered list of TextChunk instances with page and character offsets.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size.")

    if isinstance(pages_or_text, str):
        cleaned = _normalize_whitespace(pages_or_text)
        pages: Sequence[PageContent] = (
            [PageContent(source=source, page=1, text=cleaned)] if cleaned else []
        )
    else:
        pages = pages_or_text

    chunks: list[TextChunk] = []
    global_chunk_idx = 0

    for page_item in pages:
        text = page_item.text
        text_len = len(text)
        if text_len == 0:
            continue

        start = 0
        while start < text_len:
            raw_end = min(start + chunk_size, text_len)
            if raw_end < text_len:
                min_search = start + max(1, int(chunk_size * 0.6))
                end = _find_clean_split(text, start, raw_end, min_search)
            else:
                end = raw_end

            slice_text = text[start:end].strip()
            if slice_text:
                leading_trim = len(text[start:end]) - len(text[start:end].lstrip())
                actual_start = start + leading_trim
                actual_end = actual_start + len(slice_text)
                global_chunk_idx += 1
                chunks.append(
                    TextChunk(
                        chunk_id=f"{page_item.source}::p{page_item.page}::c{global_chunk_idx}",
                        source=page_item.source,
                        page=page_item.page,
                        chunk_index=global_chunk_idx,
                        start_char=actual_start,
                        end_char=actual_end,
                        text=slice_text,
                    )
                )

            if end >= text_len:
                break

            # Advance window by (end - overlap), ensuring strict forward progress.
            next_start = max(start + 1, end - overlap)
            # Snap next_start forward past a partial word if we landed mid-token.
            if next_start > 0 and next_start < end and not text[next_start - 1].isspace():
                space_pos = text.find(" ", next_start, end)
                if space_pos != -1 and space_pos + 1 < end:
                    next_start = space_pos + 1

            start = next_start

    return chunks


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array row-wise so dot product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    """Cache the local SentenceTransformer model across queries/re-indexes."""
    import socket
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    repo_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    try:
        snapshot_download(repo_id=repo_id, local_files_only=True)
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        # Fast connectivity check so airgapped/offline runs do not block on HF retries
        try:
            with socket.create_connection(("huggingface.co", 443), timeout=2.0):
                pass
        except OSError as net_exc:
            raise RuntimeError(
                f"Model '{repo_id}' is not cached locally and huggingface.co is unreachable."
            ) from net_exc
        return SentenceTransformer(model_name)


_HASH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "many", "my", "of", "on",
    "or", "our", "the", "this", "to", "what", "when", "where", "which",
    "who", "will", "with", "you", "your",
}


def _hash_ngram_embeddings(texts: list[str], dim: int = 1024) -> np.ndarray:
    """
    Stateless deterministic feature-hashed word + character n-gram embeddings.
    Provides a zero-network, zero-API-key fallback for offline testing/demo mode.
    """
    matrix = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        normalized = text.lower()
        all_words = re.findall(r"[a-z0-9]+", normalized)
        content_words = [w for w in all_words if w not in _HASH_STOPWORDS and len(w) > 1]
        if not content_words:
            content_words = all_words

        term_weights: dict[str, float] = {}
        for w in content_words:
            term_weights[f"w:{w}"] = term_weights.get(f"w:{w}", 0.0) + 1.0
            # Light stemming prefix for singular/plural matching
            if len(w) > 4:
                term_weights[f"p:{w[:5]}"] = term_weights.get(f"p:{w[:5]}", 0.0) + 0.5

        for i in range(len(content_words) - 1):
            bg = f"b:{content_words[i]}_{content_words[i + 1]}"
            term_weights[bg] = term_weights.get(bg, 0.0) + 1.4

        for feat, raw_tf in term_weights.items():
            weight = 1.0 + float(np.log1p(raw_tf))
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            matrix[row_idx, bucket] += sign * weight

    return _l2_normalize(matrix)


def resolve_embedding_backend(backend: str = "auto") -> str:
    """Resolve 'auto' to the best available embedding backend."""
    if backend != "auto":
        return backend
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    try:
        import sentence_transformers  # noqa: F401

        return "local"
    except ImportError:
        return "offline-hash"


def create_embeddings(
    texts: list[str],
    backend: str = "auto",
    model_name: str | None = None,
    api_key: str | None = None,
) -> np.ndarray:
    """
    Generate L2-normalized dense embeddings for a list of strings.

    Supports:
    - "local": `sentence-transformers` (`all-MiniLM-L6-v2` by default)
    - "openai": OpenAI Embeddings API (`text-embedding-3-small` by default)
    - "gemini": Google GenAI Embeddings API (`gemini-embedding-001` by default)
    - "offline-hash": Deterministic local n-gram hash vectors (zero external deps)
    - "auto": Picks OpenAI -> Gemini -> local sentence-transformers -> offline-hash

    Returns:
        Contiguous float32 numpy array of shape (len(texts), embedding_dim).
    """
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    chosen = resolve_embedding_backend(backend)

    if chosen == "local":
        resolved_model = model_name or "all-MiniLM-L6-v2"
        model = _load_sentence_transformer(resolved_model)
        vectors = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)

    if chosen == "openai":
        from openai import OpenAI

        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required for the 'openai' embedding backend.")
        resolved_model = model_name or os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        client = OpenAI(api_key=key)

        all_vectors: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.embeddings.create(model=resolved_model, input=batch)
            all_vectors.extend(item.embedding for item in resp.data)
        return _l2_normalize(np.array(all_vectors, dtype=np.float32))

    if chosen == "gemini":
        from google import genai

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is required for the 'gemini' embedding backend.")
        resolved_model = model_name or os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        client = genai.Client(api_key=key)

        all_vectors_g: list[list[float]] = []
        batch_size = 64
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.models.embed_content(model=resolved_model, contents=batch)
            all_vectors_g.extend(emb.values for emb in resp.embeddings)
        return _l2_normalize(np.array(all_vectors_g, dtype=np.float32))

    if chosen == "offline-hash":
        return _hash_ngram_embeddings(texts)

    raise ValueError(
        f"Unknown embedding backend '{chosen}'. "
        "Choose from 'auto', 'local', 'openai', 'gemini', or 'offline-hash'."
    )


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build an exact cosine-similarity FAISS index from L2-normalized embeddings.
    IndexFlatIP computes inner product; on unit vectors, IP == Cosine Similarity.
    """
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("embeddings must be a non-empty 2D numpy array.")
    normalized = _l2_normalize(embeddings)
    dim = normalized.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(normalized)
    return index


def search_faiss(
    index: faiss.IndexFlatIP,
    query_embedding: np.ndarray,
    chunks: Sequence[TextChunk],
    top_k: int = 4,
    min_score: float = 0.0,
) -> list[RetrievedChunk]:
    """
    Search the FAISS index for the top-k most similar chunks using cosine similarity.

    Args:
        index: Built FAISS IndexFlatIP instance.
        query_embedding: Query vector of shape (dim,) or (1, dim).
        chunks: Original ordered list of TextChunk objects matching index rows.
        top_k: Number of top chunks to return.
        min_score: Minimum cosine similarity threshold to include a result.

    Returns:
        List of RetrievedChunk objects ordered from highest to lowest similarity score.
    """
    if index.ntotal == 0 or not chunks or top_k <= 0:
        return []

    q_vec = _l2_normalize(query_embedding)
    k = min(top_k, index.ntotal, len(chunks))
    scores, indices = index.search(q_vec, k)

    results: list[RetrievedChunk] = []
    for raw_score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        score = float(np.clip(raw_score, -1.0, 1.0))
        if score < min_score:
            continue
        results.append(RetrievedChunk(chunk=chunks[int(idx)], score=score))

    results.sort(key=lambda item: item.score, reverse=True)
    return results


def _format_context_block(retrieved_chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit provenance tags for LLM grounding."""
    blocks: list[str] = []
    for rank, item in enumerate(retrieved_chunks, start=1):
        c = item.chunk
        blocks.append(
            f"[Chunk #{rank} | Source: {c.source} | Page: {c.page} | "
            f"Chunk: {c.chunk_index} | Cosine Similarity: {item.score:.4f}]\n{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _extractive_demo_answer(
    query: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> tuple[str, bool]:
    """
    Deterministic, zero-hallucination extractive fallback used when no LLM API key
    is configured. Checks lexical overlap on top of vector similarity before
    returning cited sentences directly from the retrieved chunks.
    """
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "many", "my", "of", "on",
        "or", "our", "policy", "say", "the", "this", "to", "what", "when",
        "where", "which", "who", "with", "company",
    }
    query_terms = {
        t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2 and t not in stop_words
    }

    scored_sentences: list[tuple[float, str, RetrievedChunk]] = []
    for item in retrieved_chunks:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", item.chunk.text)
        for sent in sentences:
            sent_clean = re.sub(r"^[\-\*\•]+\s*", "", sent.strip())
            if len(sent_clean) < 15:
                continue
            sent_terms = set(re.findall(r"[a-z0-9]+", sent_clean.lower()))
            overlap_count = len(query_terms & sent_terms) if query_terms else 0
            if overlap_count > 0:
                combined = item.score + (0.25 * overlap_count / max(1, len(query_terms)))
                scored_sentences.append((combined, sent_clean, item))

    if not scored_sentences:
        return NOT_FOUND_RESPONSE, False

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    top_items = scored_sentences[:3]
    bullets = [
        f"- {sent} [Source: {rc.chunk.source}, Page {rc.chunk.page}, Chunk {rc.chunk.chunk_index}]"
        for _, sent, rc in top_items
    ]
    answer = "Based on the retrieved policy excerpts:\n\n" + "\n".join(bullets)
    return answer, True


def resolve_llm_backend(backend: str = "auto") -> str:
    """Resolve 'auto' to an available LLM provider or 'extractive-demo'."""
    if backend != "auto":
        return backend
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return "extractive-demo"


def generate_grounded_answer(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    backend: str = "auto",
    model_name: str | None = None,
    api_key: str | None = None,
    min_relevance_threshold: float = 0.15,
) -> RAGResponse:
    """
    Generate a strictly grounded answer from retrieved chunks with exact citations.

    Anti-hallucination safeguards:
    1. Pre-LLM threshold check: If no chunks are retrieved or the top similarity score
       is below `min_relevance_threshold`, immediately return NOT_FOUND_RESPONSE.
    2. Strict system prompt: Instructs the LLM to reply verbatim with
       "I cannot find this information in the provided documents" if the answer is
       absent from the supplied context.
    """
    if not query.strip():
        return RAGResponse(
            answer=NOT_FOUND_RESPONSE,
            sources=[],
            model_used="none",
            grounded=False,
            fallback_reason="Empty query.",
        )

    if not retrieved_chunks or retrieved_chunks[0].score < min_relevance_threshold:
        return RAGResponse(
            answer=NOT_FOUND_RESPONSE,
            sources=retrieved_chunks,
            model_used="relevance-guard",
            grounded=False,
            fallback_reason=(
                f"Top similarity score below threshold ({min_relevance_threshold:.2f})."
            ),
        )

    context_block = _format_context_block(retrieved_chunks)
    user_prompt = (
        f"RETRIEVED DOCUMENT CHUNKS:\n{context_block}\n\n"
        f"USER QUESTION:\n{query}\n\n"
        "Answer strictly using ONLY the retrieved document chunks above and include "
        "[Source: <filename>, Page <page>, Chunk <chunk_index>] citations."
    )

    chosen = resolve_llm_backend(backend)

    if chosen == "openai":
        from openai import OpenAI

        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required for the 'openai' LLM backend.")
        resolved_model = model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        client = OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model=resolved_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer_text = (resp.choices[0].message.content or "").strip() or NOT_FOUND_RESPONSE
        is_grounded = NOT_FOUND_RESPONSE.lower() not in answer_text.lower()
        return RAGResponse(
            answer=answer_text,
            sources=retrieved_chunks,
            model_used=f"openai/{resolved_model}",
            grounded=is_grounded,
        )

    if chosen == "gemini":
        from google import genai
        from google.genai import types

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is required for the 'gemini' LLM backend.")
        resolved_model = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=resolved_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=STRICT_SYSTEM_PROMPT,
                temperature=0.0,
            ),
        )
        answer_text = (resp.text or "").strip() or NOT_FOUND_RESPONSE
        is_grounded = NOT_FOUND_RESPONSE.lower() not in answer_text.lower()
        return RAGResponse(
            answer=answer_text,
            sources=retrieved_chunks,
            model_used=f"gemini/{resolved_model}",
            grounded=is_grounded,
        )

    if chosen == "extractive-demo":
        answer_text, is_grounded = _extractive_demo_answer(query, retrieved_chunks)
        return RAGResponse(
            answer=answer_text,
            sources=retrieved_chunks,
            model_used="extractive-demo (no API key)",
            grounded=is_grounded,
            fallback_reason="No LLM API key configured; using strict extractive grounding.",
        )

    raise ValueError(
        f"Unknown LLM backend '{chosen}'. Choose from 'auto', 'openai', 'gemini', or 'extractive-demo'."
    )
