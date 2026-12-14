"""
Rerank retrieved chunks using either a local open-source cross-encoder
(FlagEmbedding) or a hosted rerank API (Cohere), selected via settings.

Usage:
    from rag.reranker import get_reranker, rerank

    reranker_model = get_reranker()
    chunks_for_context = rerank(
        reranker_model, "Kitob qachon yozilgan?", chunks, top_k=7
    )
"""

from functools import lru_cache
from typing import Any

import cohere
from FlagEmbedding import FlagReranker
from langfuse import observe

from app.config import settings
from utils.log import get_logger

logger = get_logger(__name__)


def _get_provider() -> str:
    return getattr(settings, "reranker_provider", "oss").lower()


@lru_cache(maxsize=1)
def get_reranker() -> Any:
    provider = _get_provider()
    if provider == "oss":
        logger.info("Initializing OSS reranker: {}", settings.reranker_model)
        return FlagReranker(
            model_name_or_path=settings.reranker_model,
            use_fp16=True,
        )
    if provider in {"api", "cohere"}:
        model_name = getattr(settings, "cohere_rerank_model", settings.reranker_model)
        logger.info("Initializing Cohere reranker: {}", model_name)
        return cohere.ClientV2(api_key=settings.cohere_api_key)

    raise ValueError(f"Unsupported reranker_provider: {provider!r}")


def _rerank_oss(
    model: FlagReranker, query: str, chunks: list[dict], top_k: int
) -> list[dict]:
    pairs = [[query, chunk["text"]] for chunk in chunks]
    scores = model.compute_score(sentence_pairs=pairs, normalize=True)

    if isinstance(scores, float):
        scores = [scores]

    scored = sorted(
        zip(scores, chunks, strict=True),
        key=lambda item: item[0],
        reverse=True,
    )[:top_k]

    return [
        {**chunk, "rerank_score": round(float(score), 4)}
        for score, chunk in scored
    ]


def _rerank_cohere(
    client: cohere.ClientV2, query: str, chunks: list[dict], top_k: int
) -> list[dict]:
    model_name = getattr(settings, "cohere_rerank_model", settings.reranker_model)
    docs = [chunk["text"] for chunk in chunks]
    response = client.rerank(
        model=model_name,
        query=query,
        documents=docs,
        top_n=top_k,
    )

    reranked: list[dict] = []
    for item in response.results:
        source_chunk = chunks[item.index]
        reranked.append(
            {
                **source_chunk,
                "rerank_score": round(float(item.relevance_score), 4),
            }
        )
    return reranked


@observe(name="rerank")
def rerank(
    model: Any, query: str, chunks: list[dict], top_k: int = 7
) -> list[dict]:
    if not chunks:
        logger.warning("rerank function is called with empty list of chunks")
        return []

    provider = _get_provider()
    if provider == "oss":
        ranked = _rerank_oss(model, query, chunks, top_k)
    elif provider in {"api", "cohere"}:
        ranked = _rerank_cohere(model, query, chunks, top_k)
    else:
        raise ValueError(f"Unsupported reranker_provider: {provider!r}")

    logger.info("reranking is complete (provider={})", provider)
    return ranked