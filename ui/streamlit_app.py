
import uuid

import requests
import streamlit as st

# --- API CONFIGURATION ---
API_BASE = "http://127.0.0.1:8000/api/v1"


# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Production RAG Agent",
    page_icon="📚",
    layout="wide"
)


# --- SESSION STATE INITIALIZATION ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


# --- LOAD EXISTING SESSION ---
def load_session(session_id: str) -> None:
    st.session_state.session_id = session_id

    res = requests.get(
        f"{API_BASE}/sessions/{session_id}/messages",
        timeout=10
    )

    if res.status_code == 200:
        st.session_state.messages = res.json().get("messages", [])


# --- LEFT SIDEBAR ---
with st.sidebar:

    st.title("📚 RAG Agent")

    # New Chat
    if st.button(
        "➕ New Chat",
        use_container_width=True,
        type="primary"
    ):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # PDF Upload
    st.subheader("📄 Upload Knowledge Base")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        label_visibility="collapsed"
    )

    if uploaded_file and st.button(
        "Index PDF",
        use_container_width=True
    ):
        try:
            with st.spinner("Chunking & indexing PDF..."):

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        "application/pdf"
                    )
                }

                res = requests.post(
                    f"{API_BASE}/documents",
                    files=files,
                    timeout=300
                )

                if res.status_code == 201:
                    st.success(
                        res.json().get("message", "Indexed!")
                    )
                else:
                    st.error(res.text)

        except requests.RequestException as e:
            st.error(f"Backend connection error: {e}")

    st.divider()

    # Chat History
    st.subheader("💬 Chat History")

    try:
        sessions_res = requests.get(
            f"{API_BASE}/sessions",
            timeout=5
        )

        threads = (
            sessions_res.json().get("sessions", [])
            if sessions_res.status_code == 200
            else []
        )

    except requests.RequestException:
        threads = []

    for thread in threads:

        sid = thread["session_id"]
        is_active = sid == st.session_state.session_id

        col1, col2 = st.columns([0.82, 0.18])

        with col1:

            label = (
                f"🟢 {thread['title']}"
                if is_active
                else thread["title"]
            )

            if st.button(
                label,
                key=f"sel_{sid}",
                use_container_width=True
            ):
                load_session(sid)
                st.rerun()

        with col2:

            if st.button("🗑️", key=f"del_{sid}"):

                try:
                    requests.delete(
                        f"{API_BASE}/sessions/{sid}/messages",
                        timeout=5
                    )

                    if is_active:
                        st.session_state.session_id = str(uuid.uuid4())
                        st.session_state.messages = []

                    st.rerun()

                except requests.RequestException as e:
                    st.error(f"Could not delete history: {e}")


# --- MAIN CHAT AREA ---

st.caption(
    f"Active Thread ID: `{st.session_state.session_id[:8]}`"
)


# Display Existing Messages
for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):

        st.markdown(msg["content"])

        if msg.get("sources"):

            with st.expander("📌 Sources"):

                for src in msg["sources"]:

                    st.markdown(
                        f"- **{src['source']}** "
                        f"(Page {src.get('page', 'N/A')}): "
                        f"{src['text'][:200]}..."
                    )


# --- CHAT INPUT ---

if prompt := st.chat_input(
    "Ask a question about your PDFs, web, or Notion..."
):

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                res = requests.post(
                    f"{API_BASE}/sessions/{st.session_state.session_id}/messages",
                    json={"query": prompt},
                    timeout=60
                )

                if res.status_code == 201:

                    data = res.json()

                    st.markdown(data["answer"])

                    sources = data.get("sources", [])

                    if sources:

                        with st.expander("📌 Sources"):

                            for src in sources:

                                st.markdown(
                                    f"- **{src['source']}** "
                                    f"(Page {src.get('page', 'N/A')}): "
                                    f"{src['text'][:200]}..."
                                )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": data["answer"],
                            "sources": sources
                        }
                    )

                    st.rerun()

                else:
                    st.error(
                        f"Error {res.status_code}: {res.text}"
                    )

            except requests.RequestException as e:
                st.error(f"Backend connection error: {e}")