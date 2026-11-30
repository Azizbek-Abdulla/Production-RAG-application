from langgraph.graph import START, END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from agent.state import AgentState
from agent.nodes import classify_node, retrieve_node, agent_node
from tools.calculator import calculate
from tools.web_search import search_on_web
from tools.notion_tool import save_to_notion
from database.memory import save_turn, get_history

builder = StateGraph(AgentState)
builder.add_node("classify", classify_node)
builder.add_node("retrieve", retrieve_node)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode([calculate, search_on_web, save_to_notion]))

builder.add_edge(START, "classify")

def route_after_classify(state: AgentState) -> str:
    if state.get("intent") == "rag":
        return "retrieve"
    else:
        return "agent"

builder.add_conditional_edges("agent", tools_condition)
