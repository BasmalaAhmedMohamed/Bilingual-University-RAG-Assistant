"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Campus Mind backend, ingestion, and UI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI
    openai_api_key: str = ""
    openai_vlm_model: str = "gpt-4.1"
    openai_llm_model: str = "gpt-4.1"
    openai_fast_model: str = "gpt-4.1-mini"
    openai_embedding_model: str = "text-embedding-3-large"
    openai_embedding_dims: int = 3072
    openai_stt_model: str = "gpt-4o-transcribe"
    openai_stt_fallback_model: str = "whisper-1"

    # Qdrant
    qdrant_mode: Literal["server", "local", "memory"] = "local"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_path: Path = Path("./data/qdrant_local")
    qdrant_collection: str = "campus_mind_chunks"
    sparse_model_name: str = "Qdrant/bm25"

    # Storage
    data_dir: Path = Path("./data")
    sqlite_db_path: Path = Path("./data/campus_mind.db")

    # Retrieval & Memory
    retrieval_top_k: int = 8
    retrieval_min_score: float = 0.01
    memory_window_turns: int = 6
    memory_summary_interval: int = 6
    vlm_max_concurrency: int = 2
    openai_timeout_seconds: float = 90.0
    pdf_render_dpi: int = 200
    max_prose_chunk_chars: int = 1200
    prose_chunk_overlap: int = 180

    # API & UI
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    campus_mind_api_url: str = "http://localhost:8000"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def page_images_dir(self) -> Path:
        return self.data_dir / "page_images"

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.page_images_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.qdrant_mode == "local":
            self.qdrant_path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings and ensure directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
