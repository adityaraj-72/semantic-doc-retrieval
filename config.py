import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    model_name: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    index_dir: str = os.getenv("INDEX_DIR", "data/index")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "180"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "40"))
    top_k_default: int = int(os.getenv("TOP_K_DEFAULT", "3"))
    min_score_threshold: float = float(os.getenv("MIN_SCORE_THRESHOLD", "0.20"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")

    # Optional OpenAI-compatible LLM endpoint for generative RAG synthesis.
    # When unset, the engine automatically uses grounded extractive synthesis.
    llm_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


settings = Settings()
