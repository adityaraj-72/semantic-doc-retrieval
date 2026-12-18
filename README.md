# Intelligent Document Retrieval & Semantic Q&A Engine

An end-to-end semantic document search and Retrieval-Augmented Generation (RAG) engine powered by **Sentence-Transformers (`all-MiniLM-L6-v2`)**, **FAISS**, **FastAPI**, and **Streamlit**.

Upload PDFs, TXT, or Markdown documents, index overlapping text chunks as normalized 384-dimensional dense vectors, retrieve the most relevant passages in milliseconds, and generate citation-grounded answers — either fully offline (extractive synthesis) or through any OpenAI-compatible LLM endpoint.

---

## Features

- **Dense Semantic Search:** Encodes passages and natural-language queries with `all-MiniLM-L6-v2` and runs exact cosine similarity search via FAISS `IndexFlatIP` on L2-normalized vectors.
- **Persistent Vector Store:** Saves both `faiss_index.bin` and chunk metadata (`metadata.json`) atomically to disk, reloading automatically on startup.
- **Overlapping Text Chunking:** Configurable word-window chunking with overlap across `.pdf`, `.txt`, and `.md` files to preserve cross-boundary context.
- **Grounded Q&A & Hallucination Control:** `/ask` builds a citation-enforced RAG prompt (`[S1]`, `[S2]`, ...), abstains below a configurable similarity threshold, and works offline via extractive sentence synthesis when `OPENAI_API_KEY` is unset.
- **Three Interfaces:** Production REST API (**FastAPI**), interactive web UI (**Streamlit**), and command-line tool (**CLI**).
- **Document Management & Metrics:** Per-query retrieval latency (`latency_ms`), index statistics (`/stats`), document listing (`/documents`), single-document deletion with index rebuild, and full index reset.
- **Ready to Run Anywhere:** Includes `Dockerfile`, `docker-compose.yml`, benchmark script, pytest suite, and GitHub Actions CI.

---

## Architecture

```text
  PDF / TXT / MD / Raw Text
              │
              ▼
   ┌─────────────────────┐
   │ Overlapping Chunker │  (chunk_size=180 words, overlap=40 words)
   └──────────┬──────────┘
              ▼
   ┌─────────────────────┐
   │ SentenceTransformer │  (all-MiniLM-L6-v2, L2-normalized 384-d)
   └──────────┬──────────┘
              ▼
   ┌─────────────────────┐       ┌──────────────────────────┐
   │  FAISS IndexFlatIP  │◄─────►│  Disk Persistence        │
   │  (exact cosine sim) │       │  faiss_index.bin + json  │
   └──────────┬──────────┘       └──────────────────────────┘
              │  Top-K passages + latency_ms
              ▼
   ┌─────────────────────┐
   │ Grounded Q&A Layer  │  (OpenAI-compatible LLM or local extractive)
   └──────────┬──────────┘
              ▼
     FastAPI / Streamlit / CLI
```

---

## Project Structure

```text
semantic-doc-retrieval/
├── config.py                 # Environment-driven settings
├── chunker.py                # PDF/TXT/MD parsing & overlapping chunker
├── retriever.py              # Thread-safe FAISS engine with persistence
├── qa.py                     # RAG prompt builder, LLM & extractive synthesis
├── main.py                   # FastAPI REST API server
├── app.py                    # Streamlit interactive web UI
├── cli.py                    # Command-line ingest/search/ask/stats tool
├── benchmark.py              # FAISS latency benchmark script
├── sample_docs/
│   └── attention_and_rag_overview.md
├── tests/
│   ├── test_chunker.py
│   ├── test_qa.py
│   └── test_api.py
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
| `GET` | `/` | Service metadata and index summary |
| `GET` | `/health` | Health check with vector count |
| `GET` | `/stats` | Detailed embedding model & FAISS index stats |
| `GET` | `/documents` | List indexed files with chunk/page/word counts |
| `POST` | `/upload` | Upload & index a `.pdf`, `.txt`, or `.md` file |
| `POST` | `/upload-pdf` | Backwards-compatible PDF-only upload endpoint |
| `POST` | `/ingest-text` | Ingest raw JSON text directly |
| `POST` | `/search` | Semantic vector similarity search with `latency_ms` |
| `POST` | `/ask` | Retrieve context and synthesize a cited answer |
| `DELETE` | `/documents/{filename}` | Remove a document and rebuild the FAISS index |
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

## Benchmark & Testing

Measure FAISS search latency over 10,000 synthetic 384-d vectors:

```bash
python benchmark.py --chunks 10000 --dim 384 --queries 100 --top-k 5
```

Run the test suite:

```bash
pip install -r requirements-dev.txt
pytest -v
```

---

## Author

**Aditya Raj** — B.Tech Electrical Engineering, National Institute of Technology, Patna  
GitHub: [@adityaraj-72](https://github.com/adityaraj-72) · LinkedIn: [aditya-raj-268302380](https://linkedin.com/in/aditya-raj-268302380)
