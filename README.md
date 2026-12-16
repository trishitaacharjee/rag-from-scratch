# DocuMind RAG — RAG From Scratch with Company Docs

A transparent, production-structured **Retrieval-Augmented Generation (RAG)** application built from scratch in Python without heavy black-box frameworks (no LangChain or LlamaIndex). Upload private company PDF or TXT policies, inspect how overlapping sliding-window chunking and FAISS cosine similarity retrieval work under the hood, and get strictly grounded answers with exact page/chunk citations.

---

## Architecture & Data-Flow Diagram

```mermaid
flowchart TD
    A["Company Docs (PDF / TXT / MD)"] --> B["extract_text() via pypdf"]
    B --> C["PageContent list (source, page, text)"]
    C --> D["chunk_text() Sliding Window (chunk_size, overlap)"]
    D --> E["TextChunk list (page, chunk_index, char offsets)"]
    E --> F["create_embeddings() L2-Normalized Dense Vectors"]
    F --> G["FAISS IndexFlatIP (Exact Cosine Similarity)"]

    Q["User Question"] --> QE["create_embeddings() Query Vector"]
    QE --> H["search_faiss(top_k) Cosine Retrieval"]
    G --> H
    H --> I["Top-K Retrieved Chunks + Similarity Scores"]
    I --> J{"Top Score >= Min Relevance Guard?"}
    J -- "No" --> K["Refuse: I cannot find this information in the provided documents"]
    J -- "Yes" --> L["generate_grounded_answer() Strict System Prompt"]
    L --> M["Cited Answer + Expandable 'View Retrieved Sources' UI"]
```

---

## Project Structure

```text
rag-from-scratch/
├── app.py                              # Streamlit chat UI, sidebar controls, source citation cards
├── rag_engine.py                       # Explicit RAG pipeline functions (no framework wrappers)
├── sample_docs/
│   └── company_hr_policy.txt           # Realistic HR, remote work, and IT security policy
├── tests/
│   └── test_rag_engine.py              # Pytest suite covering chunking, FAISS search & grounding
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Key Engineering Features

1. **Zero Black-Box Abstractions (`rag_engine.py`)**:
   - `extract_text()`: Page-by-page PDF parsing with `pypdf` and UTF-8/Latin-1 TXT decoding, preserving `source` and `page` metadata.
   - `chunk_text()`: Explicit Python sliding-window chunker with natural boundary snapping (`\n\n` -> `\n` -> sentence -> space) and exact character offset tracking.
   - `create_embeddings()`: Supports local `sentence-transformers` (`all-MiniLM-L6-v2`), OpenAI (`text-embedding-3-small`), Google Gemini (`gemini-embedding-001`), and a deterministic offline n-gram hash fallback. All vectors are L2-normalized.
   - `build_faiss_index()` & `search_faiss()`: Uses `faiss.IndexFlatIP` on L2-normalized unit vectors so inner product equals exact **Cosine Similarity**.
   - `generate_grounded_answer()`: Two-layer anti-hallucination protection:
     - **Pre-LLM Similarity Guard**: Immediately refuses if top similarity falls below the configurable threshold.
     - **Strict System Prompt**: Instructs the LLM to answer *only* from retrieved chunks with `[Source: <file>, Page <p>, Chunk <c>]` citations, or reply verbatim: `"I cannot find this information in the provided documents"`.
2. **Sleek Streamlit UI (`app.py`)**:
   - Out-of-the-box sample policy (`company_hr_policy.txt`) plus multi-file PDF/TXT upload.
   - Real-time sliders for `chunk_size`, `chunk_overlap`, `top_k`, and similarity threshold.
   - Expandable **"View Retrieved Sources"** panels under every assistant message displaying exact chunk text, page/chunk coordinates, and cosine similarity scores.

---

## Chunking Trade-Offs Explained

Choosing `chunk_size` and `overlap` directly controls the precision-recall balance of your RAG pipeline:

| Parameter | Too Small (e.g., 100–200 chars) | Balanced (e.g., 400–700 chars) | Too Large (e.g., 1500+ chars) |
| :--- | :--- | :--- | :--- |
| **Semantic Precision** | High for single facts, but loses surrounding qualifiers/exceptions | Strong single-topic focus with full policy conditions intact | Poor — unrelated paragraphs dilute the single embedding vector |
| **Context Completeness** | Frequently splits a rule from its eligibility criteria | Preserves complete clauses and multi-sentence rules | High completeness, but wastes prompt tokens on irrelevant text |
| **Overlap Impact** | High overlap % duplicates storage and inflates index size | 15–25% overlap (e.g., 100 chars on 500) bridges sentence boundaries safely | Overlap adds redundant tokens to the LLM context window |

**Why boundary snapping matters:** Naive fixed-character slicing cuts words and sentences mid-thought (`"require 15 busi" | "ness days"`), degrading embedding quality. Our `chunk_text()` looks backward inside the tail of each window for paragraph, sentence, or whitespace boundaries while maintaining strict forward step guarantees.

---

## Setup & Quick Start

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/trishitaacharjee/rag-from-scratch.git
cd rag-from-scratch
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables (Optional)
The app works out-of-the-box with local `sentence-transformers` and an extractive grounding mode. To use OpenAI or Gemini for embeddings and generative synthesis:
```bash
cp .env.example .env
# Edit .env and add OPENAI_API_KEY or GEMINI_API_KEY
```

### 4. Run the Streamlit App
```bash
streamlit run app.py
```

### 5. Run the Test Suite
```bash
pytest -v
```

---

## Interview Talking Points

- **Why `IndexFlatIP` with L2 normalization instead of `IndexFlatL2`?**
  For text embeddings, vector magnitude can reflect document length or frequency artifacts rather than semantic direction. Normalizing vectors to unit length (`||v|| = 1`) makes `IndexFlatIP` inner product mathematically identical to **cosine similarity** (`cos(θ) = (A · B) / (||A|| ||B||)`), keeping similarity scores bounded in `[-1, 1]` and directly comparable across chunks.
- **How do you prevent RAG hallucinations?**
  1. **Retrieval-time threshold gating** (`min_relevance_threshold`) blocks completely off-topic queries before the LLM is even called.
  2. **Temperature = 0.0** reduces stochastic sampling variance.
  3. **Strict negative-constraint system prompting** forces a deterministic refusal string (`"I cannot find this information in the provided documents"`) whenever evidence is missing.
  4. **Provenance UI**: Exposing raw chunk text, page numbers, and cosine scores lets users audit every claim in one click.
- **When would you upgrade from `IndexFlatIP`?**
  `IndexFlatIP` performs exact brute-force search (`O(N · d)`), which is sub-10ms up to ~100k chunks. Beyond hundreds of thousands of chunks, swap to `IndexIVFFlat` (inverted file clusters) or `IndexHNSWFlat` (hierarchical navigable small world graph) for sub-linear approximate nearest neighbor (ANN) search, and add a cross-encoder reranker (e.g., `ms-marco-MiniLM`) or hybrid BM25 + dense retrieval (`Reciprocal Rank Fusion`) for exact-keyword policy codes like `POL-HR-IT-2026-v3.2`.
