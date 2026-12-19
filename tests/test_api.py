import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ["SKIP_MODEL_INIT"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app, set_engine  # noqa: E402
from retriever import VectorSearchEngine  # noqa: E402


class FakeEmbeddingModel:
    """Deterministic bag-of-words style embedding mock for fast unit tests."""

    VOCAB = ["faiss", "vector", "embedding", "chunk", "pdf", "redis", "postgres", "cosine"]

    def get_sentence_embedding_dimension(self) -> int:
        return len(self.VOCAB)

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False):
        mat = np.zeros((len(texts), len(self.VOCAB)), dtype="float32")
        for row_idx, text in enumerate(texts):
            lower = text.lower()
            for col_idx, token in enumerate(self.VOCAB):
                if token in lower:
                    mat[row_idx, col_idx] += 1.0
            if np.linalg.norm(mat[row_idx]) == 0:
                mat[row_idx, 0] = 0.01
            if normalize_embeddings:
                norm = np.linalg.norm(mat[row_idx])
                if norm > 0:
                    mat[row_idx] /= norm
        return mat


@pytest.fixture
def client(tmp_path):
    engine = VectorSearchEngine(
        model_name="fake-mini-model",
        index_dir=str(tmp_path / "index"),
        model=FakeEmbeddingModel(),
        auto_load=False,
    )
    set_engine(engine)
    with TestClient(app) as tc:
        yield tc
    set_engine(None)


def test_health_and_stats(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"
    assert r.json()["indexed_vectors"] == 0

    stats = client.get("/stats").json()
    assert stats["index_type"] == "IndexIDMap2(IndexFlatIP)"


def test_ingest_search_ask_and_delete_lifecycle(client):
    ingest_res = client.post(
        "/ingest-text",
        json={
            "title": "vector_guide.md",
            "content": (
                "FAISS performs fast cosine similarity search over normalized vector embeddings. "
                "Splitting a PDF into overlapping chunks preserves retrieval context."
            ),
        },
    )
    assert ingest_res.status_code == 201
    assert ingest_res.json()["status"] == "indexed"
    assert ingest_res.json()["extracted_chunks"] == 1

    # Upload a markdown document
    md_bytes = b"PostgreSQL handles ACID transactions and Redis caches frequently read records."
    up_res = client.post("/upload", files={"file": ("db.md", md_bytes, "text/markdown")})
    assert up_res.status_code == 201
    assert up_res.json()["total_index_size"] == 2

    # List documents
    docs_res = client.get("/documents")
    assert docs_res.status_code == 200
    assert docs_res.json()["total_documents"] == 2

    # Search includes embed_ms + faiss_ms + latency_ms timing breakdown
    search_res = client.post("/search", json={"query": "FAISS vector cosine", "top_k": 2})
    assert search_res.status_code == 200
    body = search_res.json()
    assert body["total_results"] == 2
    assert body["embed_ms"] >= 0.0
    assert body["faiss_ms"] >= 0.0
    assert body["results"][0]["filename"] == "vector_guide.md"

    # Ask
    ask_res = client.post(
        "/ask",
        json={"query": "How does FAISS search vector embeddings?", "top_k": 2, "include_prompt": True},
    )
    assert ask_res.status_code == 200
    ask_body = ask_res.json()
    assert ask_body["mode"] == "extractive"
    assert "FAISS" in ask_body["answer"]
    assert ask_body["embed_ms"] >= 0.0
    assert ask_body["faiss_ms"] >= 0.0
    assert ask_body["prompt"] is not None

    # Delete single doc using IndexIDMap2.remove_ids()
    del_res = client.delete("/documents/db.md")
    assert del_res.status_code == 200
    assert del_res.json()["remaining_chunks"] == 1

    # Confirm remaining doc still resolves accurately after ID removal
    post_del_search = client.post("/search", json={"query": "FAISS cosine", "top_k": 2}).json()
    assert post_del_search["total_results"] == 1
    assert post_del_search["results"][0]["filename"] == "vector_guide.md"

    # Delete nonexistent doc returns 404
    missing_res = client.delete("/documents/nope.md")
    assert missing_res.status_code == 404

    # Reset index
    reset_res = client.delete("/documents")
    assert reset_res.status_code == 200
    assert reset_res.json()["total_index_size"] == 0


def test_sha256_deduplication_and_replacement(client):
    payload = b"FAISS vector search handles dense embeddings efficiently."
    first = client.post("/upload", files={"file": ("notes.md", payload, "text/markdown")}).json()
    assert first["status"] == "indexed"
    assert first["total_index_size"] == 1

    # Re-uploading identical bytes skips duplicates
    dup = client.post("/upload", files={"file": ("notes.md", payload, "text/markdown")}).json()
    assert dup["status"] == "duplicate_skipped"
    assert dup["extracted_chunks"] == 0
    assert dup["total_index_size"] == 1

    # Uploading modified content under same filename replaces existing chunks
    updated = b"PostgreSQL transactions and Redis caching ensure consistent inventory stock."
    rep = client.post("/upload", files={"file": ("notes.md", updated, "text/markdown")}).json()
    assert rep["status"] == "replaced"
    assert rep["replaced_chunks"] == 1
    assert rep["total_index_size"] == 1

    # Confirm new content is what gets searched
    hits = client.post("/search", json={"query": "Redis PostgreSQL", "top_k": 1}).json()["results"]
    assert "Redis" in hits[0]["content"]


def test_upload_rejects_unsupported_extension(client):
    res = client.post("/upload", files={"file": ("malware.exe", b"abc", "application/octet-stream")})
    assert res.status_code == 400
