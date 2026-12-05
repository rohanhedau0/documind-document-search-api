from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "DocuMind API"
    environment: Literal["development", "production", "test"] = "development"
    database_url: str
    allowed_origins: str = "http://127.0.0.1:8000,http://localhost:8000"
    openai_api_key: str | None = None
    embedding_provider: Literal["openai", "gemini", "mock", "local"] = "gemini"
    embedding_model: str = "text-embedding-3-small"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: Literal["openai", "gemini", "mock"] = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    gemini_api_key: str | None = None
    ocr_enabled: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()