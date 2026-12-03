from functools import lru_cache

from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from app.config import settings
from tools.calculator import calculate
from tools.notion_tool import save_to_notion
from tools.web_search import search_on_web


@lru_cache(maxsize=2)
def get_base_llm(model_name: str | None = None) -> ChatOpenAI:
    model = ChatOpenAI(
        model=model_name or settings.simple_llm,
        api_key=settings.openai_api_key, 
        temperature=settings.llm_temperature,
        )
    return model

@lru_cache(maxsize=1)
def get_llm() -> Runnable:
    model = get_base_llm(model_name=settings.better_model)
    tools = [calculate, save_to_notion, search_on_web]
    agent = model.bind_tools(tools=tools)
    return agent