from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.llm import get_base_llm, get_llm
from agent.state import AgentState
from rag.retriever import format_context, retrieve

PRONOUN_HINTS = (
    "bu ",
    "shu ",
    "o'sha",
    "uning",
    "ular",
    "u haqida",
    "batafsil",
    "yana",
    "it ",
    "this ",
    "that ",
    "they ",
    "more about",
)


def _format_recent_history(messages: list, limit: int = 4) -> str:
    """Formats recent user/assistant turns for coreference resolution."""
    recent = messages[-limit:]
    lines = []
    for msg in recent:
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage) and msg.content:
            lines.append(f"Assistant: {msg.content[:300]}")
    return "\n".join(lines)


def classify_node(state: AgentState) -> dict:
    history = _format_recent_history(state["messages"], limit=4)
    model = get_base_llm()
    raw = model.invoke(
        [
            SystemMessage(
                content=(
                    "Suhbat tarixi va oxirgi savolga qarab foydalanuvchi niyatini aniqlang.\n"
                    "- Agar savol yuklangan hujjat/PDF mazmuniga oid bo'lsa yoki oldingi "
                    "hujjat mavzusini davom ettirsa, faqat 'rag' so'zini qaytaring.\n"
                    "- Faqat salomlashish, matematika kalkulyatori, ochiq internet qidiruvi "
                    "yoki Notion'ga saqlash so'ralsa, faqat 'direct' so'zini qaytaring."
                )
            ),
            HumanMessage(content=f"Suhbat tarixi:\n{history}"),
        ]
    )
    raw_text = str(raw.content).strip().lower()
    intent = "rag" if "rag" in raw_text else "direct"
    return {"intent": intent}


def retrieve_node(state: AgentState) -> dict:
    last_message = str(state["messages"][-1].content)
    search_query = last_message

    needs_rewrite = len(state["messages"]) > 1 and any(
        hint in last_message.lower() for hint in PRONOUN_HINTS
    )

    if needs_rewrite:
        history = _format_recent_history(state["messages"][:-1], limit=4)
        model = get_base_llm()
        rewritten = model.invoke(
            [
                SystemMessage(
                    content=(
                        "Oldingi suhbat tarixiga tayangan holda oxirgi savoldagi olmoshlarni "
                        "(masalan, 'bu meva', 'u') aniq nom bilan almashtirib mustaqil qidiruv "
                        "savolini yozing. Savolga javob bermang, faqat qayta yozilgan savolni "
                        "qaytaring."
                    )
                ),
                HumanMessage(
                    content=f"Suhbat tarixi:\n{history}\n\nOxirgi savol: {last_message}"
                    ),
            ]
        )
        candidate = str(rewritten.content).strip()
        if candidate:
            search_query = candidate

    chunks = retrieve(query=search_query)
    return {"retrieved_chunks": chunks}


def agent_node(state: AgentState) -> dict:
    chunks = state.get("retrieved_chunks") or []
    intent = state.get("intent", "direct")

    if intent == "rag":
        if not chunks:
            return {
                "messages": [
                    AIMessage(
                        content="Yuklangan hujjatda bu savolga oid ma'lumot topilmadi. "
                        "Iltimos, hujjat to'g'ri indekslanganini tekshiring yoki savolni " \
                        "aniqlashtiring."
                    )
                ]
            }

        context = format_context(chunks=chunks)
        system_prompt = (
            "Sen hujjatga asoslangan (RAG) AI yordamchisan.\n"
            "QOIDALAR:\n"
            "1. Quyida berilgan <context> bo'laklari ingliz, rus yoki o'zbek tilida bo'lishi "
            "mumkin. Ularni diqqat bilan o'qi va foydalanuvchi savol bergan tilda "
            "(masalan, o'zbek tilida) to'liq, aniq tarjima qilib tushuntirib ber.\n"
            "2. Javobni FAQAT <context> ichidagi faktlar va qadamlarga asosla. "
            "O'z xotirangdan qo'shimcha qadamlar yoki tashqi saytlar (masalan, The Spruce, RHS) "
            "qo'shma. 3. Agar <context> ichida savolga tegishli hech qanday ma'lumot bo'lmasagina, "
            "'Yuklangan hujjatda bu haqida ma'lumot topilmadi' deb javob ber.\n"
            "4. Javob oxirida faqat <context> ichidagi fayl nomi va sahifa raqamini "
            f"(masalan, VH021.pdf, 2-sahifa) keltir.\n\n <context>\n{context}\n</context>"
        )
    else:
        system_prompt = (
            "Sen foydali AI yordamchisan. Agar kerak bo'lsa, kalkulyator, veb-qidiruv "
            "yoki Notion'ga saqlash vositalaridan foydalan. Hech qonun-qoidasiz soxta manba "
            "to'qima."
        )

    message = [SystemMessage(content=system_prompt)] + state["messages"]
    response = get_llm().invoke(message)
    return {"messages": [response]}
