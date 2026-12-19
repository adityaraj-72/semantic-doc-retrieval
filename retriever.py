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

    Uses IndexIDMap2(IndexFlatIP) over L2-normalized embeddings so inner product
    equals exact cosine similarity while supporting O(k) document deletion via
    remove_ids() without re-encoding remaining chunks.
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
        self.index = self._new_index()
        self.documents: List[Dict[str, Any]] = []
        self._docs_by_id: Dict[int, Dict[str, Any]] = {}
        self._next_id = 0

        if auto_load:
            self.load_index()

    def _new_index(self) -> faiss.IndexIDMap2:
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dimension))

    def _rebuild_id_lookup(self) -> None:
        self._docs_by_id = {int(doc["id"]): doc for doc in self.documents}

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

    def has_content_hash(self, content_hash: str) -> bool:
        """Check whether an identical document hash is already indexed."""
        if not content_hash:
            return False
        with self._lock:
            return any(doc.get("content_hash") == content_hash for doc in self.documents)

    def has_filename(self, filename: str) -> bool:
        """Check whether any chunks exist for the given filename."""
        with self._lock:
            return any(doc.get("filename") == filename for doc in self.documents)

    def add_documents(self, docs: List[Dict[str, Any]], persist: bool = True) -> int:
        """Embed document chunks, append with explicit int64 IDs, and optionally persist."""
        if not docs:
            return 0

        with self._lock:
            normalized_docs: List[Dict[str, Any]] = []
            ids: List[int] = []
            for doc in docs:
                content = (doc.get("content") or "").strip()
                if not content:
                    continue
                record = dict(doc)
                doc_id = self._next_id
                record["id"] = doc_id
                record["content"] = content
                record.setdefault("word_count", len(content.split()))
                self._next_id += 1
                normalized_docs.append(record)
                ids.append(doc_id)

            if not normalized_docs:
                return 0

            texts = [d["content"] for d in normalized_docs]
            embeddings = self._encode(texts)
            id_array = np.asarray(ids, dtype="int64")
            self.index.add_with_ids(embeddings, id_array)
            self.documents.extend(normalized_docs)
            for rec in normalized_docs:
                self._docs_by_id[int(rec["id"])] = rec

            if persist:
                self.save_index()

            return len(normalized_docs)

    def search_with_timing(
        self,
        query: str,
        top_k: int = settings.top_k_default,
        min_score: Optional[float] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """Return (ranked_results, {'embed_ms', 'faiss_ms', 'total_ms'})."""
        zero_timing = {"embed_ms": 0.0, "faiss_ms": 0.0, "total_ms": 0.0}
        if not query or not query.strip():
            return [], zero_timing

        with self._lock:
            if self.index.ntotal == 0 or not self.documents:
                return [], zero_timing

            k = max(1, min(int(top_k), self.index.ntotal))
            t0 = time.perf_counter()
            query_vec = self._encode([query.strip()])
            t1 = time.perf_counter()
            scores, indices = self.index.search(query_vec, k)
            t2 = time.perf_counter()

            embed_ms = round((t1 - t0) * 1000.0, 2)
            faiss_ms = round((t2 - t1) * 1000.0, 2)
            total_ms = round((t2 - t0) * 1000.0, 2)

            results: List[Dict[str, Any]] = []
            for score, doc_id in zip(scores[0], indices[0]):
                if doc_id < 0:
                    continue
                doc = self._docs_by_id.get(int(doc_id))
                if doc is None:
                    continue
                score_val = float(score)
                if min_score is not None and score_val < min_score:
                    continue
                doc_info = doc.copy()
                doc_info["relevance_score"] = round(score_val, 4)
                results.append(doc_info)

            return results, {
                "embed_ms": embed_ms,
                "faiss_ms": faiss_ms,
                "total_ms": total_ms,
            }

    def search_with_latency(
        self,
        query: str,
        top_k: int = settings.top_k_default,
        min_score: Optional[float] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Return (ranked_results, total_latency_ms)."""
        results, timing = self.search_with_timing(
            query=query,
            top_k=top_k,
            min_score=min_score,
        )
        return results, timing["total_ms"]

    def search(
        self,
        query: str,
        top_k: int = settings.top_k_default,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Search the nearest chunks in FAISS for the given query."""
        results, _ = self.search_with_timing(query=query, top_k=top_k, min_score=min_score)
        return results

    def list_documents(self) -> List[Dict[str, Any]]:
        """Aggregate indexed chunks grouped by source filename."""
        with self._lock:
            grouped: Dict[str, Dict[str, Any]] = {}
            for doc in self.documents:
                fname = doc.get("filename", doc.get("source", "unknown"))
                entry = grouped.setdefault(
                    fname,
                    {
                        "filename": fname,
                        "chunks": 0,
                        "pages": set(),
                        "words": 0,
                        "content_hash": doc.get("content_hash"),
                    },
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
                    "content_hash": v["content_hash"],
                }
                for v in sorted(grouped.values(), key=lambda x: x["filename"].lower())
            ]

    def delete_document(self, filename: str, persist: bool = True) -> int:
        """Remove all chunks matching filename directly from IndexIDMap2 (no re-encoding)."""
        with self._lock:
            to_remove = [int(d["id"]) for d in self.documents if d.get("filename") == filename]
            if not to_remove:
                return 0

            id_array = np.asarray(to_remove, dtype="int64")
            self.index.remove_ids(id_array)

            removed_set = set(to_remove)
            self.documents = [d for d in self.documents if int(d["id"]) not in removed_set]
            for doc_id in to_remove:
                self._docs_by_id.pop(doc_id, None)

            if persist:
                self.save_index()

            return len(to_remove)

    def reset(self, persist: bool = True) -> int:
        """Clear all indexed vectors and metadata."""
        with self._lock:
            removed = len(self.documents)
            self.index = self._new_index()
            self.documents = []
            self._docs_by_id = {}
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
                "index_type": "IndexIDMap2(IndexFlatIP)",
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
                "index_type": "IndexIDMap2(IndexFlatIP)",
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

            # Upgrade legacy flat index seamlessly if needed
            if not isinstance(loaded_index, faiss.IndexIDMap2):
                return False

            self.index = loaded_index
            self.documents = loaded_docs
            self._rebuild_id_lookup()
            self._next_id = int(
                payload.get(
                    "next_id",
                    max((int(d.get("id", -1)) for d in loaded_docs), default=-1) + 1,
                )
            )
            return True
