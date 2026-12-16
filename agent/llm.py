from functools import lru_cache
from typing import Literal

from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from app.config import settings
from tools.calculator import calculate
from tools.notion_tool import save_to_notion
from tools.web_search import search_on_web

ModelTier = Literal["base", "better", "judge"]


def _resolve_model_name(tier: ModelTier, override: str | None = None) -> str:
    if override:
        return override
    if settings.model_backend == "oss":
        return settings.oss_model
    if settings.model_backend == "qwen":
        if tier == "better":
            return settings.qwen_better_model
        return settings.qwen_model
    if tier == "better":
        return getattr(settings, "better_model", settings.api_model)
    if tier == "judge":
        return getattr(settings, "judge_model", settings.better_model)
    return settings.api_model


@lru_cache(maxsize=4)
def get_base_llm(
    model_name: str | None = None, tier: ModelTier = "base", temperature: float | None = None
) -> ChatOpenAI:
    resolved_model = _resolve_model_name(tier=tier, override=model_name)
    resolved_temperature = settings.llm_temperature if temperature is None else temperature

    if settings.model_backend == "oss":
        return ChatOpenAI(
            model=resolved_model,
            api_key=settings.oss_api_key,
            base_url=settings.oss_base_url,
            temperature=resolved_temperature,
        )

    if settings.model_backend == "qwen":
        return ChatOpenAI(
            model=resolved_model,
            api_key=settings.qwen_api_key,
            base_url=settings.qwen_base_url,
            temperature=resolved_temperature,
            extra_body={"enable_thinking": settings.qwen_enable_thinking},
        )

    return ChatOpenAI(model=resolved_model, temperature=resolved_temperature)


@lru_cache(maxsize=1)
def get_llm() -> Runnable:
    model = get_base_llm(tier="better")
    tools = [calculate, save_to_notion, search_on_web]
    return model.bind_tools(tools=tools)


def get_judge_llm() -> ChatOpenAI:
    return get_base_llm(tier="judge", temperature=0.0)
