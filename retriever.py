import os
from typing import List, Dict, Any
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class VectorSearchEngine:
    """
    Semantic search engine using sentence-transformers and FAISS index.
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product for Cosine Sim (with normalized vectors)
        self.documents: List[Dict[str, Any]] = []

    def add_documents(self, docs: List[Dict[str, Any]]) -> int:
        """
        Takes list of dicts with 'content' and metadata, creates embeddings, and adds to FAISS.
        """
        if not docs:
            return 0
        
        texts = [d["content"] for d in docs]
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        
        self.index.add(embeddings.astype("float32"))
        self.documents.extend(docs)
        return len(docs)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Searches nearest chunks in FAISS index for the given query.
        """
        if self.index.ntotal == 0:
            return []

        query_vec = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores, indices = self.index.search(query_vec.astype("float32"), top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.documents):
                doc_info = self.documents[idx].copy()
                doc_info["relevance_score"] = float(score)
                results.append(doc_info)
        return results

    def save_index(self, index_path: str = "faiss_index.bin"):
        faiss.write_index(self.index, index_path)

    def load_index(self, index_path: str = "faiss_index.bin"):
        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
