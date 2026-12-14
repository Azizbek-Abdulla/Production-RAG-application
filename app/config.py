import os
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: str | None = None
    LANGFUSE_BASE_URL: str = Field(default="https://jp.cloud.langfuse.com")

    openai_api_key: str = Field(default=...)
    model_backend: str = Field(default="api")  # "api" or "oss"
    embedding_backend: str = Field(default="api")  # "api" or "oss"
    api_model: str = Field(default="gpt-4o-mini")
    oss_base_url: str = Field(default="http://localhost:11434/v1")
    oss_model: str = Field(default="qwen2.5:3b")
    oss_api_key: str = Field(default="ollama")
    better_model: str = Field(default="gpt-4.1")
    judge_model: str = Field(default="gpt-6.2-sol")
    llm_temperature: float = Field(default=0.0)

    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str | None = Field(default=None)
    qdrant_collection: str = Field(default="rag_documents")

    api_embedding_model: str = Field(default="text-embedding-3-small")
    oss_embedding_model: str = Field(default="BAAI/bge-m3")
    embedding_dim: int = Field(default=1024)

    reranker_provider: str = Field(default="api") # api or oss
    api_reranker_model: str = Field(default="cohere/rerank-v3.5")
    oss_reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3")
    reranker_top_k: int = Field(default=5)

    retrieval_top_k: int = Field(default=20)
    hybrid_enabled: bool = Field(default=True)
    hybrid_alpha: float = Field(default=0.5)

    notion_api_key: str | None = Field(default=None)
    notion_page_id: str | None = Field(default=None)
    web_search_api_key: str | None = Field(default=None)

    database_url: str = Field(default="./data/memory.db")
    api_key: str = Field(default="dev-secret-key")

    def model_post_init(self, __context) -> None:
        if self.LANGFUSE_PUBLIC_KEY and self.LANGFUSE_SECRET_KEY:
            os.environ.setdefault("LANGFUSE_PUBLIC_KEY", self.LANGFUSE_PUBLIC_KEY)
            os.environ.setdefault("LANGFUSE_SECRET_KEY", self.LANGFUSE_SECRET_KEY)
            os.environ.setdefault("LANGFUSE_BASE_URL", self.LANGFUSE_BASE_URL)


@lru_cache
def get_settings() -> Settings:
    """Cached so .env is parsed once per process, not on every input."""
    return Settings()


settings = get_settings()
