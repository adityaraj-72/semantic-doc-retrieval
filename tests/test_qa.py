from qa import build_rag_prompt, extractive_synthesize, generate_answer


SAMPLE_CONTEXTS = [
    {
        "id": 0,
        "source": "rag.md (Page 1, Chunk 1)",
        "content": (
            "FAISS uses IndexFlatIP over L2-normalized vectors to compute cosine similarity. "
            "Query latency stays below a few milliseconds for thousands of document chunks."
        ),
        "relevance_score": 0.84,
    },
    {
        "id": 1,
        "source": "rag.md (Page 1, Chunk 2)",
        "content": (
            "Overlapping text chunks preserve context across paragraph boundaries during ingestion."
        ),
        "relevance_score": 0.41,
    },
]


def test_build_rag_prompt_includes_citations_and_query():
    prompt = build_rag_prompt("How does FAISS compute similarity?", SAMPLE_CONTEXTS)
    assert "[S1]" in prompt
    assert "[S2]" in prompt
    assert "How does FAISS compute similarity?" in prompt


def test_extractive_synthesize_returns_cited_answer():
    answer, citations = extractive_synthesize(
        "How does FAISS compute cosine similarity?",
        SAMPLE_CONTEXTS,
        min_score=0.2,
    )
    assert "FAISS" in answer
    assert "S1" in citations


def test_extractive_synthesize_abstains_below_threshold():
    low_conf = [{"id": 0, "source": "x.md", "content": "Unrelated text here.", "relevance_score": 0.05}]
    answer, citations = extractive_synthesize("Quantum chromodynamics?", low_conf, min_score=0.25)
    assert "could not find sufficiently relevant context" in answer.lower()
    assert citations == []


def test_generate_answer_defaults_to_extractive_without_api_key():
    res = generate_answer(
        query="Why use overlapping chunks?",
        contexts=SAMPLE_CONTEXTS,
        min_score=0.2,
        api_key="",
    )
    assert res["mode"] == "extractive"
    assert res["confidence"] == 0.84
    assert len(res["citations"]) >= 1
