"""
Retrieval latency benchmark separating query embedding time from FAISS search time.

Run:
    python benchmark.py --chunks 10000 --dim 384 --queries 100 --top-k 5
    python benchmark.py --chunks 10000 --queries 50 --with-model
"""

import argparse
import time

import faiss
import numpy as np


def run_benchmark(
    num_chunks: int,
    dim: int,
    num_queries: int,
    top_k: int,
    with_model: bool = False,
) -> None:
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((num_chunks, dim), dtype="float32")
    faiss.normalize_L2(vectors)
    ids = np.arange(num_chunks, dtype="int64")

    queries = rng.standard_normal((num_queries, dim), dtype="float32")
    faiss.normalize_L2(queries)

    index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    build_start = time.perf_counter()
    index.add_with_ids(vectors, ids)
    build_ms = (time.perf_counter() - build_start) * 1000.0

    # Warm-up query
    index.search(queries[:1], top_k)

    faiss_latencies = []
    for i in range(num_queries):
        q = queries[i : i + 1]
        t0 = time.perf_counter()
        index.search(q, top_k)
        faiss_latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(faiss_latencies)
    print(f"Index type       : IndexIDMap2(IndexFlatIP)")
    print(f"Chunks indexed   : {num_chunks:,} (dim={dim})")
    print(f"Index build time : {build_ms:.2f} ms")
    print(f"Queries tested   : {num_queries} (top_k={top_k})")
    print(f"FAISS mean       : {arr.mean():.3f} ms")
    print(f"FAISS p50        : {np.percentile(arr, 50):.3f} ms")
    print(f"FAISS p95        : {np.percentile(arr, 95):.3f} ms")
    print(f"FAISS p99        : {np.percentile(arr, 99):.3f} ms")

    if with_model:
        from sentence_transformers import SentenceTransformer

        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        model = SentenceTransformer(model_name)
        sample_queries = [
            "How does FAISS compute cosine similarity for normalized vectors?",
            "Why does overlapping chunking preserve context across pages?",
            "How does confidence thresholding reduce hallucinated answers?",
        ]
        # Warm-up inference
        model.encode(sample_queries[:1], convert_to_numpy=True, normalize_embeddings=True)

        embed_latencies = []
        for i in range(num_queries):
            q_text = sample_queries[i % len(sample_queries)]
            t0 = time.perf_counter()
            model.encode([q_text], convert_to_numpy=True, normalize_embeddings=True)
            embed_latencies.append((time.perf_counter() - t0) * 1000.0)

        emb_arr = np.asarray(embed_latencies)
        total_mean = emb_arr.mean() + arr.mean()
        total_p95 = np.percentile(emb_arr, 95) + np.percentile(arr, 95)
        print("-" * 52)
        print(f"Embedding model  : {model_name}")
        print(f"Embed mean       : {emb_arr.mean():.2f} ms")
        print(f"Embed p95        : {np.percentile(emb_arr, 95):.2f} ms")
        print(f"Est. total mean  : {total_mean:.2f} ms (embed + FAISS)")
        print(f"Est. total p95   : {total_p95:.2f} ms (embed + FAISS)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark embedding + FAISS latency")
    parser.add_argument("--chunks", type=int, default=10000)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--with-model", action="store_true", help="Also benchmark CPU query embedding")
    args = parser.parse_args()
    run_benchmark(args.chunks, args.dim, args.queries, args.top_k, args.with_model)


if __name__ == "__main__":
    main()
