"""Centralized application settings using Pydantic."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Multilingual Voice AI Customer Support"
    APP_ENV: str = "development"
    DEBUG: bool = False
    HOST: str = "127.0.0.1"
    PORT: int = 8000

    SUPPORTED_LANGUAGES: List[str] = ["en", "hi"]
    DEFAULT_LANGUAGE: str = "en"

    # Speech Recognition
    WHISPER_MODEL_SIZE: str = "small"
    WHISPER_COMPUTE_TYPE: str = "auto"

    # Embeddings & RAG
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    RAG_TOP_K: int = 3
    RAG_SCORE_THRESHOLD: float = 0.25

    # Local LLM
    LLM_MODEL_NAME: str = "google/flan-t5-small"
    LLM_MAX_NEW_TOKENS: int = 256

    # Database
    DATABASE_URL: str = "sqlite:///./neve_support.db"

    # Security & Limits
    MAX_AUDIO_SIZE_MB: int = 10
    MAX_AUDIO_DURATION_SEC: int = 60
    RATE_LIMIT_REQUESTS: int = 60
    RATE_LIMIT_WINDOW_SEC: int = 60

    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    KNOWLEDGE_BASE_DIR: Path = DATA_DIR / "knowledge_base"
    LOGS_DIR: Path = BASE_DIR / "logs"
    ROOT_LOG_FILE: Path = BASE_DIR / "logs.txt"


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
