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
    embedding_backend: str = Field(default="api")  # "api", "", "oss" or
    # "siliconflow_embedding_model"
    api_model: str = Field(default="gpt-4o-mini")
    oss_base_url: str = Field(default="http://localhost:11434/v1")
    oss_model: str = Field(default="qwen2.5:3b")
    oss_api_key: str = Field(default="ollama")
    better_model: str = Field(default="gpt-4.1")
    judge_model: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.0)
    qwen_model: str = Field(default="qwen3.8-flash")
    qwen_api_key: str | None = Field(default=None)
    qwen_base_url: str = Field(
        default="https://ws-8awv3gcrq1yxa9em.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
    )
    qwen_enable_thinking: bool = Field(default=False)
    qwen_better_model: str = Field(default="qwen3.8-flash")
    siliconflow_api_key: str | None = None
    siliconflow_base_url: str = "https://api.siliconflow.com/v1"
    siliconflow_embedding_model: str = "Qwen/Qwen3-Embedding-8B"
    siliconflow_embedding_dimensions: int = 1024

    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_api_key: str | None = Field(default=None)
    qdrant_collection: str = Field(default="rag_documents")

    api_embedding_model: str = Field(default="text-embedding-3-small")
    oss_embedding_model: str = Field(default="BAAI/bge-m3")
    embedding_dim: int = Field(default=1024)

    reranker_provider: str = Field(default="api")  # api or oss
    api_reranker_model: str = Field(default="rerank-v3.5")
    oss_reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3")
    cohere_api_key: str | None = Field(default=None)
    reranker_top_k: int = Field(default=5)
    rerank_threshold: float = Field(default=0.22)

    retrieval_top_k: int = Field(default=20)
    hybrid_enabled: bool = Field(default=True)
    hybrid_alpha: float = Field(default=0.5)

    notion_api_key: str | None = Field(default=None)
    notion_page_id: str | None = Field(default=None)
    web_search_api_key: str | None = Field(default=None)

    database_url: str = Field(default="./data/memory.db")
    api_key: str = Field(default="dev-secret-key")

    @property
    def embedding_model(self) -> str:
        if self.embedding_backend.lower() == "oss":
            return self.oss_embedding_model
        return self.api_embedding_model

    @property
    def reranker_model(self) -> str:
        if self.reranker_provider.lower() == "oss":
            return self.oss_reranker_model
        return self.api_reranker_model

    def model_post_init(self, __context) -> None:
        if self.openai_api_key:
            os.environ.setdefault("OPENAI_API_KEY", self.openai_api_key)
        if self.LANGFUSE_PUBLIC_KEY and self.LANGFUSE_SECRET_KEY:
            os.environ.setdefault("LANGFUSE_PUBLIC_KEY", self.LANGFUSE_PUBLIC_KEY)
            os.environ.setdefault("LANGFUSE_SECRET_KEY", self.LANGFUSE_SECRET_KEY)
            os.environ.setdefault("LANGFUSE_BASE_URL", self.LANGFUSE_BASE_URL)


@lru_cache
def get_settings() -> Settings:
    """Cached so .env is parsed once per process, not on every input."""
    return Settings()


settings = get_settings()
