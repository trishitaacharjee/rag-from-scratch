"""Unit and integration tests for rag_engine.py."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from rag_engine import (
    NOT_FOUND_RESPONSE,
    PageContent,
    RetrievedChunk,
    TextChunk,
    build_faiss_index,
    chunk_text,
    create_embeddings,
    extract_text,
    generate_grounded_answer,
    search_faiss,
)

SAMPLE_POLICY = Path(__file__).resolve().parent.parent / "sample_docs" / "company_hr_policy.txt"


def test_extract_text_from_sample_txt():
    pages = extract_text(SAMPLE_POLICY)
    assert len(pages) == 1
    assert pages[0].source == "company_hr_policy.txt"
    assert pages[0].page == 1
    assert "Paid Time Off" in pages[0].text


def test_extract_text_from_bytes_and_unsupported():
    pages = extract_text(b"Line one.\n\nLine two.", filename="notes.txt")
    assert len(pages) == 1
    assert pages[0].text == "Line one.\n\nLine two."

    with pytest.raises(ValueError):
        extract_text(b"binary", filename="archive.zip")


def test_extract_text_from_pdf_stream():
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = BytesIO()
    writer.write(buf)
    buf.seek(0)

    # Blank PDF page yields empty list cleanly without crashing
    pages = extract_text(buf, filename="blank.pdf")
    assert pages == []


def test_chunk_text_overlap_and_validation():
    text = " ".join([f"sentence{i} has some words." for i in range(40)])
    chunks = chunk_text(text, chunk_size=180, overlap=40, source="handbook.txt")

    assert len(chunks) > 2
    assert all(len(c.text) <= 180 for c in chunks)
    assert all(c.source == "handbook.txt" and c.page == 1 for c in chunks)
    # Consecutive chunks should share overlapping characters
    assert any(word in chunks[1].text for word in chunks[0].text.split()[-5:])

    with pytest.raises(ValueError):
        chunk_text(text, chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text(text, chunk_size=100, overlap=100)


def test_chunk_text_preserves_page_numbers():
    pages = [
        PageContent(source="doc.pdf", page=1, text="First page policy content about vacation."),
        PageContent(source="doc.pdf", page=2, text="Second page policy content about VPN."),
    ]
    chunks = chunk_text(pages, chunk_size=100, overlap=20)
    assert [c.page for c in chunks] == [1, 2]
    assert [c.chunk_index for c in chunks] == [1, 2]


def test_faiss_retrieval_and_grounded_answer_offline_hash():
    pages = extract_text(SAMPLE_POLICY)
    chunks = chunk_text(pages, chunk_size=500, overlap=100)
    embeddings = create_embeddings([c.text for c in chunks], backend="offline-hash")

    assert embeddings.dtype == np.float32
    assert embeddings.shape[0] == len(chunks)

    index = build_faiss_index(embeddings)

    # Positive query: PTO carryover
    q_pos = create_embeddings(["What is the PTO carryover limit and annual vacation days?"], backend="offline-hash")
    retrieved = search_faiss(index, q_pos, chunks, top_k=4)
    assert len(retrieved) == 4
    assert retrieved[0].score >= retrieved[1].score

    resp_pos = generate_grounded_answer(
        "What is the PTO carryover limit and annual vacation days?",
        retrieved,
        backend="extractive-demo",
        min_relevance_threshold=0.05,
    )
    assert resp_pos.grounded is True
    assert "company_hr_policy.txt" in resp_pos.answer
    assert "5 unused PTO days" in resp_pos.answer or "20 business days" in resp_pos.answer

    # Negative query: out-of-scope topic
    q_neg = create_embeddings(["What is the company pet insurance coverage for dogs?"], backend="offline-hash")
    retrieved_neg = search_faiss(index, q_neg, chunks, top_k=4)
    resp_neg = generate_grounded_answer(
        "What is the company pet insurance coverage for dogs?",
        retrieved_neg,
        backend="extractive-demo",
        min_relevance_threshold=0.15,
    )
    assert resp_neg.grounded is False
    assert resp_neg.answer == NOT_FOUND_RESPONSE


def test_relevance_guard_refuses_low_similarity_chunks():
    dummy_chunk = TextChunk(
        chunk_id="doc::p1::c1",
        source="doc.txt",
        page=1,
        chunk_index=1,
        start_char=0,
        end_char=30,
        text="Office snacks are restocked on Monday.",
    )
    resp = generate_grounded_answer(
        "What is our submarine warranty?",
        [RetrievedChunk(chunk=dummy_chunk, score=0.04)],
        backend="extractive-demo",
        min_relevance_threshold=0.20,
    )
    assert resp.grounded is False
    assert resp.answer == NOT_FOUND_RESPONSE
