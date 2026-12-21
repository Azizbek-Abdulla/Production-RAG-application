import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.llm import get_base_llm, get_llm
from agent.state import AgentState
from rag.retriever import format_context, rerank_candidates, retrieve_candidates

_DIRECT_HINT_RE = re.compile(
    r"\b(salom|assalom|hello|hi|hey|привет|здравствуй|ob-havo|weather|погода|"
    r"yangilik|news|новости|notion|hisobla|calculate|посчитай)\b",
    flags=re.IGNORECASE,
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
    last_msg = str(state["messages"][-1].content).strip()

    # Fast-path heuristic: skip LLM round-trip for clear single-turn factual questions
    if (
        len(state["messages"]) == 1
        and len(last_msg.split()) > 4
        and not _DIRECT_HINT_RE.search(last_msg)
    ):
        return {"intent": "rag"}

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


def _expand_queries(
    last_message: str, history: str, target_lang: str = "English"
) -> list[str]:
    model = get_base_llm()
    resp = model.invoke(
        [
            SystemMessage(
                content=(
                    "You are a search query optimizer for a cross-lingual RAG system.\n"
                    f"The indexed documents are written in {target_lang}.\n"
                    "Given the conversation history and the user's latest question:\n"
                    "1. Resolve any pronouns using the history.\n"
                    f"2. Output exactly 3 lines in {target_lang}:\n"
                    "   - Line 1: a faithful, complete translation of the user's question.\n"
                    "   - Lines 2-3: keyword-rich queries for DIFFERENT sub-topics.\n"
                    "If the question has multiple parts, time periods, or theaters "
                    "(e.g., Europe vs Pacific, TORCH vs Normandy), dedicate each line to a "
                    "DIFFERENT part so retrieval covers every sub-topic. Include exact "
                    f"historical names, battles, and concrete nouns likely found in {target_lang} "
                    "textbooks.\n"
                    f"Return ONLY one {target_lang} query per line, no numbering, "
                    "no bullets, no extra languages."
                )
            ),
            HumanMessage(
                content=f"History:\n{history}\n\nLatest question: {last_message}"
            ),
        ]
    )
    queries = [
        line.strip() for line in str(resp.content).splitlines() if line.strip()
    ]
    return queries[:3] if queries else [last_message]


def retrieve_node(state: AgentState) -> dict:
    last_message = str(state["messages"][-1].content)
    history = (
        _format_recent_history(state["messages"][:-1], limit=4)
        if len(state["messages"]) > 1
        else ""
    )
    queries = _expand_queries(last_message=last_message, history=history)

    candidates = retrieve_candidates(queries=queries, per_query_k=12, max_candidates=25)

    # Pass all 3 sub-queries joined together so multi-hop/chapter-spanning hits rank in top_k=7
    rerank_query = " | ".join(queries)
    ranked, annotated_candidates = rerank_candidates(
        rerank_query=rerank_query,
        candidates=candidates,
        top_k=7,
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

        system_prompt = (
            "You are a strict document-grounded RAG assistant.\n"
            "RULES:\n"
            "1. LANGUAGE MATCHING (CRITICAL): Write your ENTIRE response in the EXACT "
            "same language as the user's latest question (Uzbek, Russian, or "
            "English), regardless of the <context> language. Never switch "
            "languages.\n"
            "2. ANSWER FIRST: Start with the direct answer, reusing the key terms of "
            "the question. Answer exactly what is asked and nothing more: no "
            'background, no "why it matters", no dates, numbers or names unless they '
            "are in <context> AND needed by the question. Single-fact question -> "
            "1-2 sentences. Multi-part question -> one short line per sub-part, in "
            "the order asked. No enumerated tangents.\n"
            "3. INLINE CITATION MARKERS ONLY: Cite the supporting chunk ID at the end "
            "of each sentence or claim using ONLY [C1] or [C1, C3].\n"
            "4. NO SOURCE FOOTERS (CRITICAL): NEVER print filenames, PDF names, page "
            "numbers, or labels like 'Source:', 'Manba:', 'Источник:', or 'Filename:' "
            "anywhere in your answer. The application attaches source metadata "
            "separately.\n"
            "5. NO TRAILING DISCLAIMERS: If <context> supports answering the question, "
            "state the supported facts cleanly and stop. Do NOT add trailing sentences "
            "about missing intermediate years, unmentioned details, or what is not in "
            "the context. Reply 'not found' (in the user's language) ONLY if <context> "
            "contains zero relevant facts.\n\n"
            f"<context>\n{context}\n</context>"
        )

        message = [SystemMessage(content=system_prompt)] + state["messages"]
        response = get_base_llm(tier="better").invoke(message)
        return {"messages": [response]}

    system_prompt = (
        "Sen foydali AI yordamchisan. Agar kerak bo'lsa, kalkulyator, veb-qidiruv "
        "yoki Notion'ga saqlash vositalaridan foydalan. Soxta manba to'qima."
    )
    message = [SystemMessage(content=system_prompt)] + state["messages"]
    response = get_llm().invoke(message)
    return {"messages": [response]}