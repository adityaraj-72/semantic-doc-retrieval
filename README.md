# Intelligent Document Retrieval & Semantic Q&A Engine (AI / ML)

An end-to-end semantic document search and Retrieval-Augmented Generation (RAG) backend engine built with **Sentence-Transformers**, **FAISS**, and **FastAPI**.

---

## 🌟 Key Features
- **High-Performance Dense Retrieval:** Converts documents and natural language questions into 384-dimensional dense vector embeddings using `all-MiniLM-L6-v2`.
- **Sub-120ms Vector Search:** Leverages **FAISS (Facebook AI Similarity Search)** with Inner Product indexing (normalized cosine similarity) across thousands of text chunks.
- **Automated PDF Ingestion:** Chunks and tokenizes multi-page unstructured PDF files on the fly.
- **RESTful Endpoints:** Production-ready API powered by **FastAPI** with automatic Pydantic request/response validation.

---

## 🏗️ Architecture Pipeline
```
[User Document (PDF)] ──> [Text Extraction & Chunking] ──> [Sentence-Transformers Embedding]
                                                                        │
                                                                        ▼
                                                             [FAISS Vector Index]
                                                                        ▲
[User Query] ───────────> [Embedding Inference] ────────────────────────┘
                                                                        │
                                                                        ▼
                                                         [Ranked Relevant Contexts]
```

---

## 🚀 Getting Started

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Start the Server
```bash
python main.py
```
Or with Uvicorn:
```bash
uvicorn main:app --reload --port 8000
```
Interactive API docs will be available at `http://localhost:8000/docs`.

### 3. Usage Example
**Upload PDF:**
```bash
curl -X POST "http://localhost:8000/upload-pdf" -F "file=@sample_paper.pdf"
```

**Search Question / Topic:**
```bash
curl -X POST "http://localhost:8000/search" \
     -H "Content-Type: application/json" \
     -d '{"query": "How is the attention mechanism calculated?", "top_k": 3}'
```

---

## 🛠️ Tech Stack
- **AI/ML:** PyTorch, Sentence-Transformers, Hugging Face
- **Vector Search:** FAISS
- **Backend Framework:** FastAPI, Uvicorn, Pydantic
- **PDF Processing:** PyPDF
