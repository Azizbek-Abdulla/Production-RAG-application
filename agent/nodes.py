from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import get_base_llm, get_llm
from agent.state import AgentState
from rag.retriever import format_context, retrieve


def classify_node(state: AgentState) -> dict:
    last_message = state["messages"][-1].content
    model = get_base_llm()
    raw = model.invoke(
        [
            SystemMessage(
                content="Agar foydalanuvchi yuklangan PDF hujjatlar/kitoblar haqida so‘rasa"
                " faqat 'rag' so‘zini qaytar, aks holda (oddiy suhbat, hisob-kitob, "
                "internet qidiruvi yoki Notion uchun) faqat 'direct' so‘zini qaytar."
            ),
            HumanMessage(content=last_message),
        ]
    )
    raw_text = str(raw.content).strip().lower()
    intent = "rag" if "rag" in raw_text else "direct"

    return {"intent": intent}


def retrieve_node(state: AgentState) -> dict:
    last_message = state["messages"][-1].content
    chunks = retrieve(query=last_message)
    return {"retrieved_chunks": chunks}


def agent_node(state: AgentState) -> dict:
    chunks = state.get("retrieved_chunks") or []
    system_prompt = (
        "Sen foydali AI yordamchisan. Agar kerak bo'lsa, kalkulyator, veb-qidiruv "
        "yoki Notion'ga saqlash vositalaridan foydalan."
    )
    if chunks:
        context = format_context(chunks=chunks)
        system_prompt += (
            "\n\nQuyidagi hujjat manbalariga asoslanib aniq javob ber. "
            "Agar javob manbalarda bo'lmasa, ochiq ayt yoki veb-qidiruvdan foydalan:\n\n"
            f"{context}"
        )
    message = [SystemMessage(content=system_prompt)] + state["messages"]
    response = get_llm().invoke(message)
    return {"messages": [response]}
