from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage
from langfuse.langchain import CallbackHandler
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.nodes import agent_node, classify_node, retrieve_node
from agent.state import AgentState
from app.config import settings
from database.memory import get_history, save_turn
from tools.calculator import calculate
from tools.notion_tool import save_to_notion
from tools.web_search import search_on_web


def route_after_classify(state: AgentState) -> str:
    if state.get("intent") == "rag":
        return "retrieve"
    return "agent"


@lru_cache(maxsize=1)
def get_graph():
    builder = StateGraph(AgentState)
    builder.add_node("classify", classify_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode([calculate, search_on_web, save_to_notion]))

    builder.add_edge(START, "classify")

    builder.add_conditional_edges(
        "classify", route_after_classify, {"retrieve": "retrieve", "agent": "agent"}
    )

    builder.add_edge("retrieve", "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    return builder.compile()


def _extract_text(content: str | list) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
    return str(content)


def run_agent(query: str, session_id: str) -> dict:
    history = get_history(session_id=session_id)
    messages = []
    config: dict = {}

    if settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY:
        handler = CallbackHandler()
        config = {
            "callbacks": [handler],
            "metadata": {
                "langfuse_session_id": session_id,
                "langfuse_tags": ["production-rag"],
            },
        }

    for item in history:
        if item["role"] == "user":
            messages.append(HumanMessage(content=item["content"]))
        else:
            messages.append(AIMessage(content=item["content"]))
    messages.append(HumanMessage(content=query))

    result = get_graph().invoke(
        {
            "messages": messages,
            "session_id": session_id,
            "intent": "",
            "retrieved_chunks": [],
            "candidate_chunks": [],
        },
        config=config,
    )

    answer = _extract_text(result["messages"][-1].content)
    save_turn(session_id=session_id, user_text=query, assistant_text=answer)

    return {
        "answer": answer,
        "sources": result.get("retrieved_chunks", []),
        "candidates": result.get("candidate_chunks", []),
        "intent": result.get("intent", "direct"),
    }
