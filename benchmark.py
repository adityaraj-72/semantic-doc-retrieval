"""
FAISS retrieval latency benchmark over synthetic normalized embeddings.

Run:
    python benchmark.py --chunks 10000 --dim 384 --queries 100 --top-k 5
"""

import argparse
import time

import faiss
import numpy as np


def run_benchmark(num_chunks: int, dim: int, num_queries: int, top_k: int) -> None:
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((num_chunks, dim), dtype="float32")
    faiss.normalize_L2(vectors)

    queries = rng.standard_normal((num_queries, dim), dtype="float32")
    faiss.normalize_L2(queries)

    index = faiss.IndexFlatIP(dim)
    build_start = time.perf_counter()
    index.add(vectors)
    build_ms = (time.perf_counter() - build_start) * 1000.0

    # Warm-up query
    index.search(queries[:1], top_k)

    latencies_ms = []
    for i in range(num_queries):
        q = queries[i : i + 1]
        t0 = time.perf_counter()
        index.search(q, top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms)
    print(f"Chunks indexed : {num_chunks:,} (dim={dim})")
    print(f"Index build    : {build_ms:.2f} ms")
    print(f"Queries tested : {num_queries} (top_k={top_k})")
    print(f"Mean latency   : {arr.mean():.3f} ms")
    print(f"Median (p50)   : {np.percentile(arr, 50):.3f} ms")
    print(f"p95 latency    : {np.percentile(arr, 95):.3f} ms")
    print(f"p99 latency    : {np.percentile(arr, 99):.3f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FAISS cosine similarity latency")
    parser.add_argument("--chunks", type=int, default=10000)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    run_benchmark(args.chunks, args.dim, args.queries, args.top_k)


if __name__ == "__main__":
    main()
