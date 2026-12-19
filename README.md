# Intelligent Document Retrieval & Semantic Q&A Engine

An end-to-end semantic document search and Retrieval-Augmented Generation (RAG) engine powered by **Sentence-Transformers (`all-MiniLM-L6-v2`)**, **FAISS (`IndexIDMap2`)**, **FastAPI**, and **Streamlit**.

Upload PDFs, TXT, or Markdown documents, index overlapping text chunks as normalized 384-dimensional dense vectors, retrieve the most relevant passages in milliseconds, and generate citation-grounded answers — either fully offline (extractive synthesis) or through any OpenAI-compatible LLM endpoint.

---

## Features

- **Dense Semantic Search with Fast Deletion:** Uses `all-MiniLM-L6-v2` embeddings inside **FAISS `IndexIDMap2(IndexFlatIP)`** on L2-normalized vectors for exact cosine similarity search and O(k) document deletion via `remove_ids()` — no full re-encoding needed.
- **SHA-256 Upload Deduplication & Replacement:** Automatically skips duplicate uploads with matching SHA-256 content hashes and replaces outdated chunks cleanly when modified content is re-uploaded under the same filename.
- **Persistent Vector Store:** Saves both `faiss_index.bin` and chunk metadata (`metadata.json`) atomically to disk, reloading automatically on startup.
- **Separated Latency Telemetry:** Every `/search` and `/ask` response breaks out `embed_ms` (CPU/GPU query encoding), `faiss_ms` (vector index lookup), and total `latency_ms`.
- **Overlapping Text Chunking:** Configurable word-window chunking with overlap across `.pdf`, `.txt`, and `.md` files to preserve cross-boundary context.
- **Grounded Q&A & Hallucination Control:** `/ask` builds a citation-enforced RAG prompt (`[S1]`, `[S2]`, ...), abstains below a configurable similarity threshold, and works offline via extractive sentence synthesis when `OPENAI_API_KEY` is unset.
- **Evaluation & Benchmarking:** Includes `eval.py` (`Recall@1`, `Recall@3`, `MRR`) and `benchmark.py` (`--with-model` separates embedding vs. FAISS latency).
- **Three Interfaces + Docker & CI:** FastAPI REST API, Streamlit web UI, CLI tool, `Dockerfile`, `docker-compose.yml`, pytest suite, and GitHub Actions CI.

---

## Architecture

```text
  PDF / TXT / MD / Raw Text
              │
              ▼
   ┌──────────────────────┐
   │  SHA-256 Hash Check  │  (skip exact duplicates / replace updated files)
   └──────────┬───────────┘
              ▼
   ┌──────────────────────┐
   │  Overlapping Chunker │  (chunk_size=180 words, overlap=40 words)
   └──────────┬───────────┘
              ▼
   ┌──────────────────────┐
   │  SentenceTransformer │  (all-MiniLM-L6-v2, L2-normalized 384-d)
   └──────────┬───────────┘
              ▼
   ┌──────────────────────┐       ┌──────────────────────────┐
   │ FAISS IndexIDMap2    │◄─────►│  Disk Persistence        │
   │ (IndexFlatIP + IDs)  │       │  faiss_index.bin + json  │
   └──────────┬───────────┘       └──────────────────────────┘
              │  Top-K passages + embed_ms / faiss_ms
              ▼
   ┌──────────────────────┐
   │  Grounded Q&A Layer  │  (OpenAI-compatible LLM or local extractive)
   └──────────┬───────────┘
              ▼
     FastAPI / Streamlit / CLI
```

---

## Project Structure

```text
semantic-doc-retrieval/
├── config.py                 # Environment-driven settings
├── chunker.py                # SHA-256 hashing, PDF/TXT/MD parsing & chunker
├── retriever.py              # Thread-safe FAISS IndexIDMap2 engine + persistence
├── qa.py                     # RAG prompt builder, LLM & extractive synthesis
├── main.py                   # FastAPI REST API server
├── app.py                    # Streamlit interactive web UI
├── cli.py                    # Command-line ingest/search/ask/stats tool
├── eval.py                   # Retrieval quality evaluator (Recall@1, @3, MRR)
├── benchmark.py              # Separated embed_ms vs faiss_ms latency benchmark
├── sample_docs/
│   └── attention_and_rag_overview.md
├── tests/
│   ├── test_chunker.py
│   ├── test_qa.py
│   └── test_api.py
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── .github/workflows/ci.yml
└── LICENSE
```

---

## Quick Start

### 1. Local Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### 2. Run the FastAPI Server

```bash
uvicorn main:app --reload --port 8000
```

Interactive Swagger docs: `http://localhost:8000/docs`

### 3. Run the Streamlit Web UI

```bash
streamlit run app.py
```

Open: `http://localhost:8501`

### 4. Run with Docker Compose (API + UI)

```bash
docker compose up --build
```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Service metadata, index type, and summary |
| `GET` | `/health` | Health check with vector count |
| `GET` | `/stats` | Embedding model, index type & vector stats |
| `GET` | `/documents` | List indexed files with chunk/page/word counts and SHA-256 hash |
| `POST` | `/upload` | Upload & index `.pdf`, `.txt`, or `.md` (deduplicates/replaces) |
| `POST` | `/upload-pdf` | Backwards-compatible PDF-only upload endpoint |
| `POST` | `/ingest-text` | Ingest raw JSON text directly (deduplicates/replaces) |
| `POST` | `/search` | Semantic vector search returning `embed_ms`, `faiss_ms`, `latency_ms` |
| `POST` | `/ask` | Retrieve context and synthesize a cited answer with latency breakdown |
| `DELETE` | `/documents/{filename}` | Remove chunks instantly via `IndexIDMap2.remove_ids()` |
| `DELETE` | `/documents` | Reset the entire vector index |

### Example Usage

```bash
# 1. Index the included sample document
curl -X POST "http://localhost:8000/upload" \
  -F "file=@sample_docs/attention_and_rag_overview.md"

# 2. Semantic search
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "How does FAISS compute cosine similarity?", "top_k": 3}'

# 3. Grounded Q&A
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"query": "Why use overlapping text chunks?", "top_k": 3, "include_prompt": true}'
```

### CLI Usage

```bash
python cli.py ingest sample_docs/attention_and_rag_overview.md
python cli.py search "cosine similarity with normalized vectors"
python cli.py ask "How does the pipeline reduce hallucinations?"
python cli.py stats
```

---

## Evaluation, Benchmarks & Testing

Measure retrieval quality (`Recall@1`, `Recall@3`, `MRR`) with either the zero-download TF-IDF baseline (runs in CI) or real dense embeddings:

```bash
python eval.py --mode tfidf
python eval.py --mode dense   # requires sentence-transformers + model download
```

Measure FAISS index search latency (and optionally real CPU query embedding time):

```bash
python benchmark.py --chunks 10000 --dim 384 --queries 100 --top-k 5
python benchmark.py --chunks 10000 --queries 50 --with-model
```

Run the test suite & linter:

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -v
```

---

## Author

**Aditya Raj** — B.Tech Electrical Engineering, National Institute of Technology, Patna  
GitHub: [@adityaraj-72](https://github.com/adityaraj-72) · LinkedIn: [aditya-raj-268302380](https://linkedin.com/in/aditya-raj-268302380)
