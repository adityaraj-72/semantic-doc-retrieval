import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from config import settings


class VectorSearchEngine:
    """
    Thread-safe semantic search engine powered by Sentence-Transformers and FAISS.

    Uses IndexFlatIP over L2-normalized embeddings so inner product equals
    exact cosine similarity in [-1.0, 1.0]. Persists both the FAISS binary
    index and chunk metadata sidecar to disk.
    """

    def __init__(
        self,
        model_name: str = settings.model_name,
        index_dir: str = settings.index_dir,
        model: Optional[Any] = None,
        auto_load: bool = True,
    ):
        self.model_name = model_name
        self.index_dir = index_dir
        self.index_path = os.path.join(index_dir, "faiss_index.bin")
        self.metadata_path = os.path.join(index_dir, "metadata.json")
        self._lock = threading.RLock()

        if model is not None:
            self.model = model
        else:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name)
        self.dimension = int(self.model.get_sentence_embedding_dimension())
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents: List[Dict[str, Any]] = []
        self._next_id = 0

        if auto_load:
            self.load_index()

    def _encode(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(embeddings, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def add_documents(self, docs: List[Dict[str, Any]], persist: bool = True) -> int:
        """Embed document chunks, append to FAISS index, and optionally persist."""
        if not docs:
            return 0

        with self._lock:
            normalized_docs: List[Dict[str, Any]] = []
            for doc in docs:
                content = (doc.get("content") or "").strip()
                if not content:
                    continue
                record = dict(doc)
                record["id"] = self._next_id
                record["content"] = content
                record.setdefault("word_count", len(content.split()))
                self._next_id += 1
                normalized_docs.append(record)

            if not normalized_docs:
                return 0

            texts = [d["content"] for d in normalized_docs]
            embeddings = self._encode(texts)
            self.index.add(embeddings)
            self.documents.extend(normalized_docs)

            if persist:
                self.save_index()

            return len(normalized_docs)

    def search_with_latency(
        self,
        query: str,
        top_k: int = settings.top_k_default,
        min_score: Optional[float] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Return (ranked_results, retrieval_latency_ms)."""
        if not query or not query.strip():
            return [], 0.0

        with self._lock:
            if self.index.ntotal == 0 or not self.documents:
                return [], 0.0

            k = max(1, min(int(top_k), self.index.ntotal))
            start = time.perf_counter()
            query_vec = self._encode([query.strip()])
            scores, indices = self.index.search(query_vec, k)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

            results: List[Dict[str, Any]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.documents):
                    continue
                score_val = float(score)
                if min_score is not None and score_val < min_score:
                    continue
                doc_info = self.documents[idx].copy()
                doc_info["relevance_score"] = round(score_val, 4)
                results.append(doc_info)

            return results, latency_ms

    def search(
        self,
        query: str,
        top_k: int = settings.top_k_default,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Search the nearest chunks in FAISS for the given query."""
        results, _ = self.search_with_latency(query=query, top_k=top_k, min_score=min_score)
        return results

    def list_documents(self) -> List[Dict[str, Any]]:
        """Aggregate indexed chunks grouped by source filename."""
        with self._lock:
            grouped: Dict[str, Dict[str, Any]] = {}
            for doc in self.documents:
                fname = doc.get("filename", doc.get("source", "unknown"))
                entry = grouped.setdefault(
                    fname,
                    {"filename": fname, "chunks": 0, "pages": set(), "words": 0},
                )
                entry["chunks"] += 1
                if "page" in doc:
                    entry["pages"].add(int(doc["page"]))
                entry["words"] += int(doc.get("word_count", len(doc.get("content", "").split())))

            return [
                {
                    "filename": v["filename"],
                    "chunks": v["chunks"],
                    "pages": len(v["pages"]) if v["pages"] else 1,
                    "words": v["words"],
                }
                for v in sorted(grouped.values(), key=lambda x: x["filename"].lower())
            ]

    def delete_document(self, filename: str, persist: bool = True) -> int:
        """Remove all chunks matching filename and rebuild the FAISS index."""
        with self._lock:
            kept = [d for d in self.documents if d.get("filename") != filename]
            removed = len(self.documents) - len(kept)
            if removed == 0:
                return 0

            self.index = faiss.IndexFlatIP(self.dimension)
            self.documents = []
            if kept:
                embeddings = self._encode([d["content"] for d in kept])
                self.index.add(embeddings)
                self.documents = kept

            if persist:
                self.save_index()

            return removed

    def reset(self, persist: bool = True) -> int:
        """Clear all indexed vectors and metadata."""
        with self._lock:
            removed = len(self.documents)
            self.index = faiss.IndexFlatIP(self.dimension)
            self.documents = []
            self._next_id = 0
            if persist:
                self.save_index()
            return removed

    def get_stats(self) -> Dict[str, Any]:
        """Return diagnostic stats for the active vector index."""
        with self._lock:
            unique_files = len({d.get("filename", d.get("source", "")) for d in self.documents})
            return {
                "embedding_model": self.model_name,
                "embedding_dimension": self.dimension,
                "indexed_vectors": int(self.index.ntotal),
                "indexed_chunks": len(self.documents),
                "unique_documents": unique_files,
                "index_dir": self.index_dir,
            }

    def save_index(self) -> None:
        """Persist FAISS binary index and metadata sidecar JSON atomically."""
        with self._lock:
            os.makedirs(self.index_dir, exist_ok=True)
            faiss.write_index(self.index, self.index_path)

            payload = {
                "model_name": self.model_name,
                "dimension": self.dimension,
                "next_id": self._next_id,
                "documents": self.documents,
            }
            tmp_path = f"{self.metadata_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.metadata_path)

    def load_index(self) -> bool:
        """Load persisted FAISS index and metadata if present and compatible."""
        with self._lock:
            if not (os.path.exists(self.index_path) and os.path.exists(self.metadata_path)):
                return False

            with open(self.metadata_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)

            saved_dim = int(payload.get("dimension", self.dimension))
            if saved_dim != self.dimension:
                return False

            loaded_index = faiss.read_index(self.index_path)
            loaded_docs = payload.get("documents", [])
            if loaded_index.ntotal != len(loaded_docs):
                return False

            self.index = loaded_index
            self.documents = loaded_docs
            self._next_id = int(
                payload.get(
                    "next_id",
                    max((d.get("id", -1) for d in loaded_docs), default=-1) + 1,
                )
            )
            return True
