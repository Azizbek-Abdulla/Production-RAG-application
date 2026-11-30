from app.config import settings
from langchain_openai import ChatOpenAI
from tools.calculator import calculate
from tools.notion_tool import save_to_notion
from tools.web_search import search_on_web
from functools import lru_cache
from langchain_core.runnables import Runnable

@lru_cache(maxsize=1)
def get_base_llm():
    model = ChatOpenAI(api_key=settings.openai_api_key, 
                       model=settings.llm_model,
                       temperature=settings.llm_temperature)
    return model

@lru_cache(maxsize=1)
def get_llm() -> Runnable:
    model = get_base_llm()
    tools = [calculate, save_to_notion, search_on_web]
    agent = model.bind_tools(tools=tools)
    return agent