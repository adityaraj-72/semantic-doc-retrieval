"""
Retrieval quality evaluation harness reporting Recall@1, Recall@3, and MRR.

Modes:
    --mode tfidf   Fast zero-download lexical cosine baseline (runs in CI)
    --mode dense   Real Sentence-Transformers + FAISS semantic retrieval

Run:
    python eval.py --mode tfidf
    python eval.py --mode dense
"""

import argparse
import math
import os
import re
from collections import Counter
from typing import Dict, List, Tuple

from qa import STOP_WORDS

SAMPLE_DOC_PATH = os.path.join("sample_docs", "attention_and_rag_overview.md")

EVAL_QUERIES: List[Tuple[str, str]] = [
    ("How does RAG stay grounded in source documents?", "verifiable source documents"),
    ("What embedding model maps passages into 384-d vectors?", "all-MiniLM-L6-v2"),
    ("How are synonyms and paraphrasing captured?", "conceptual similarity"),
    ("When does inner product equal cosine similarity?", "L2-normalized"),
    ("Which FAISS index executes exact inner-product search?", "IndexFlatIP"),
    ("What chunk size and overlap preserve cross-boundary context?", "180 words per chunk"),
    ("What happens if chunks are too small or too large?", "dilute embedding precision"),
    ("How does the pipeline avoid answering out-of-domain questions?", "confidence threshold"),
    ("How can users trace generated claims back to documents?", "Inline source citations"),
    ("How fast is FAISS inner-product search over thousands of chunks?", "millisecond-level latency"),
]


def load_sections(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    blocks = [b.strip() for b in raw.split("\n## ") if b.strip()]
    sections: List[Dict[str, str]] = []
    for idx, block in enumerate(blocks):
        if idx == 0 and block.startswith("# "):
            # Skip bare document title header
            continue
        lines = block.splitlines()
        heading = lines[0].strip()
        body = " ".join(lines[1:]).strip()
        if body:
            sections.append({"source": heading, "content": body})
    return sections


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9-]+", text.lower()) if len(t) > 1 and t not in STOP_WORDS]


def rank_tfidf(query: str, sections: List[Dict[str, str]]) -> List[Dict[str, str]]:
    doc_tokens = [_tokenize(s["content"] + " " + s["source"]) for s in sections]
    n_docs = len(doc_tokens)
    df: Counter = Counter()
    for toks in doc_tokens:
        for tok in set(toks):
            df[tok] += 1

    def tfidf_vec(toks: List[str]) -> Dict[str, float]:
        tf = Counter(toks)
        vec = {t: (c / max(len(toks), 1)) * (math.log((n_docs + 1) / (df[t] + 1)) + 1.0)
               for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    q_vec = tfidf_vec(_tokenize(query))
    scored = []
    for sec, toks in zip(sections, doc_tokens):
        d_vec = tfidf_vec(toks)
        sim = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
        scored.append((sim, sec))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [sec for _, sec in scored]


def rank_dense_factory(sections: List[Dict[str, str]]):
    from retriever import VectorSearchEngine

    engine = VectorSearchEngine(auto_load=False)
    engine.add_documents(
        [{"filename": "eval.md", "source": s["source"], "content": s["content"]} for s in sections],
        persist=False,
    )

    def _rank(query: str) -> List[Dict[str, str]]:
        return engine.search(query=query, top_k=len(sections))

    return _rank


def evaluate(mode: str, doc_path: str) -> None:
    sections = load_sections(doc_path)
    if mode == "dense":
        rank_fn = rank_dense_factory(sections)
    else:
        def rank_fn(q: str) -> List[Dict[str, str]]:
            return rank_tfidf(q, sections)

    hit_at_1 = 0
    hit_at_3 = 0
    mrr_sum = 0.0

    for query, expected_phrase in EVAL_QUERIES:
        ranked = rank_fn(query)
        target_rank = None
        for rank_idx, item in enumerate(ranked, start=1):
            if expected_phrase.lower() in item["content"].lower():
                target_rank = rank_idx
                break

        if target_rank == 1:
            hit_at_1 += 1
        if target_rank is not None and target_rank <= 3:
            hit_at_3 += 1
        if target_rank is not None:
            mrr_sum += 1.0 / target_rank

    total = len(EVAL_QUERIES)
    print(f"Evaluation Mode : {mode.upper()}")
    print(f"Corpus Sections : {len(sections)} ({doc_path})")
    print(f"Queries Tested  : {total}")
    print(f"Recall@1        : {hit_at_1 / total:.2f} ({hit_at_1}/{total})")
    print(f"Recall@3        : {hit_at_3 / total:.2f} ({hit_at_3}/{total})")
    print(f"MRR             : {mrr_sum / total:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate document retrieval Recall@K and MRR")
    parser.add_argument("--mode", choices=["tfidf", "dense"], default="tfidf")
    parser.add_argument("--doc", default=SAMPLE_DOC_PATH)
    args = parser.parse_args()
    evaluate(mode=args.mode, doc_path=args.doc)


if __name__ == "__main__":
    main()
