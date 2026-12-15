from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.llm import get_base_llm, get_llm
from agent.state import AgentState
from rag.retriever import format_context, rerank_candidates, retrieve_candidates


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
                    "- Har qanday faktik, tarixiy, ilmiy yoki yuklangan hujjat/PDF mazmuniga "
                    "oid savollar uchun har doim faqat 'rag' so'zini qaytaring.\n"
                    "- FAQAT oddiy salomlashish ('salom', 'hello'), matematika hisob-kitobi, "
                    "bugungi ob-havo/yangiliklar kabi jonli internet qidiruvi yoki Notion'ga "
                    "saqlash so'ralgandagina 'direct' so'zini qaytaring."
                )
            ),
            HumanMessage(content=f"Suhbat tarixi:\n{history}"),
        ]
    )
    raw_text = str(raw.content).strip().lower()
    intent = "direct" if raw_text == "direct" else "rag"
    return {"intent": intent}


def _expand_queries(last_message: str, history: str) -> list[str]:
    """Resolves pronouns and generates 3 focused English queries for hybrid retrieval."""
    model = get_base_llm()
    resp = model.invoke(
        [
            SystemMessage(
                content=(
                    "You are a search query optimizer for a cross-lingual "
                    "(Uzbek/Russian/English) RAG system.\n"
                    "Given the conversation history and the user's latest question:\n"
                    "1. Resolve any pronouns ('bu', 'ular', 'it', 'that') using "
                    "the history.\n"
                    "2. Output exactly 3 concise, keyword-rich search queries in "
                    "ENGLISH.\n"
                    " - Line 1 must be the clearest direct English translation "
                    "of the user's question (used for cross-encoder reranking).\n"
                    " - Lines 2 and 3 must add specific historical/domain entities, "
                    "battles, or synonyms likely found in English textbooks.\n"
                    "Return ONLY one English query per line, no numbering, "
                    "no bullets, no extra languages."
                )
            ),
            HumanMessage(content=f"History:\n{history}\n\nLatest question: {last_message}"),
        ]
    )
    queries = [line.strip() for line in str(resp.content).splitlines() if line.strip()]
    return queries[:3] if queries else [last_message]


def retrieve_node(state: AgentState) -> dict:
    last_message = str(state["messages"][-1].content)
    history = (
        _format_recent_history(state["messages"][:-1], limit=4)
        if len(state["messages"]) > 1
        else ""
    )
    queries = _expand_queries(last_message=last_message, history=history)

    # 1. Hybrid vector search across all 3 English queries
    candidates = retrieve_candidates(queries=queries, per_query_k=12, max_candidates=25)

    # 2. Single-pass cross-encoder reranking against the primary English query
    ranked, annotated_candidates = rerank_candidates(
        rerank_query=queries[0],
        candidates=candidates,
        top_k=8,
    )

    return {
        "retrieved_chunks": ranked,
        "candidate_chunks": annotated_candidates,
    }


def agent_node(state: AgentState) -> dict:
    chunks = state.get("retrieved_chunks") or []
    intent = state.get("intent", "direct")

    if intent == "rag":
        if not chunks:
            return {
                "messages": [
                    AIMessage(
                        content="Yuklangan hujjatda bu savolga oid ma'lumot topilmadi. "
                        "Iltimos, hujjat to'g'ri indekslanganini tekshiring yoki savolni "
                        "aniqlashtiring."
                    )
                ]
            }

        context = format_context(chunks=chunks)
        source_names = sorted({str(c.get("source", "document.pdf")) for c in chunks})
        sources_hint = ", ".join(source_names)

        system_prompt = (
            "Sen hujjatga asoslangan (RAG) AI yordamchisan.\n"
            "QOIDALAR:\n"
            "1. Quyida berilgan <context> bo'laklari ingliz, rus yoki o'zbek tilida bo'lishi "
            "mumkin. Ularni diqqat bilan o'qi va foydalanuvchi savol bergan tilda "
            "(masalan, o'zbek tilida) barcha tegishli faktlarni "
            "birlashtirib, to'liq va aniq tushuntirib ber.\n"
            "2. Javobni FAQAT <context> ichidagi faktlarga asosla. "
            "Tashqi bilimlarni qo'shma.\n"
            "3. Har bir fakt yoki gap oxirida tegishli manba belgisini "
            "aniq ko'rsat: masalan, [C1] yoki [C1, C3].\n"
            "4. Agar <context> ichida savolga tegishli hech qanday ma'lumot bo'lmasagina, "
            "'Yuklangan hujjatda bu haqida ma'lumot topilmadi' deb javob ber.\n"
            f"5. Javob oxirida faqat haqiqiy fayl nomi ({sources_hint}) va sahifa raqamlarini keltir "
            "(masalan, world_war.pdf, 142-sahifa). Boshqa fayl nomi to'qima.\n\n"
            f"<context>\n{context}\n</context>"
        )
        message = [SystemMessage(content=system_prompt)] + state["messages"]
        response = get_base_llm().invoke(message)
        return {"messages": [response]}

    system_prompt = (
        "Sen foydali AI yordamchisan. Agar kerak bo'lsa, kalkulyator, veb-qidiruv "
        "yoki Notion'ga saqlash vositalaridan foydalan. Soxta manba to'qima."
    )
    message = [SystemMessage(content=system_prompt)] + state["messages"]
    response = get_llm().invoke(message)
    return {"messages": [response]}
