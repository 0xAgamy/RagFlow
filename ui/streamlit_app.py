"""Streamlit UI for the RAG Mini FastAPI application.

Run from the repository root:

    pip install -r ui/requirements.txt
    streamlit run ui/streamlit_app.py

The backend API base URL defaults to http://localhost:8000 and can be
changed in the sidebar or via the API_BASE_URL environment variable.
"""

import os

import requests
import streamlit as st

DEFAULT_API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="RAG Mini UI", layout="wide")


def api_url(path: str) -> str:
    return f"{st.session_state.api_base_url.rstrip('/')}{path}"


def request_json(method: str, path: str, *, timeout: int = 120, **kwargs):
    """Call the API and return the JSON body, showing errors in the UI."""
    try:
        response = requests.request(method, api_url(path), timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        st.error(
            f"Could not reach the API at {api_url(path)}.\n\n"
            f"Is the backend running (uvicorn main:app on port 8000)?\n\n`{exc}`"
        )
        return None

    try:
        data = response.json()
    except ValueError:
        data = {"detail": response.text}

    if response.status_code >= 400:
        signal = data.get("signal", data.get("singal", "")) if isinstance(data, dict) else ""
        detail = data.get("detail", response.text) if isinstance(data, dict) else response.text
        st.error(f"HTTP {response.status_code}" + (f" — {signal}" if signal else "") + f"\n\n{detail}")
        return None

    return data


def show_result(data) -> None:
    if data is None:
        return
    if isinstance(data, dict):
        # The process endpoints use the legacy "singal" key.
        signal = data.get("signal", data.get("singal", "ok"))
        st.success(f"Signal: {signal}")
        st.json(data)
    else:
        st.json(data)


# ---------------------------------------------------------------------------
# Sidebar: connection + project selection
# ---------------------------------------------------------------------------

st.title("RAG Mini")
st.caption("Streamlit front-end for the FastAPI RAG API (see `src/routes/`).")

with st.sidebar:
    st.header("Connection")
    st.text_input(
        "API base URL",
        value=DEFAULT_API_BASE_URL,
        key="api_base_url",
        help="Base URL of the uvicorn backend, e.g. http://localhost:8000",
    )
    project_id = st.number_input(
        "Project ID",
        min_value=1,
        value=1,
        step=1,
        help="All endpoints are scoped to a project. Uploading/searching an "
        "unknown project creates it (get-or-create semantics in the API).",
    )

    if st.button("Check API health"):
        health = request_json("GET", "/api/v1/", timeout=10)
        if health is not None:
            st.success(f"API up: {health.get('app', '?')} v{health.get('version', '?')}")

    st.caption(
        "Processing/indexing endpoints enqueue Celery tasks — the response "
        "contains a task id, but the API has no task-status endpoint to poll."
    )

upload_tab, process_tab, search_tab, ask_tab, info_tab = st.tabs(
    ["Upload", "Process & Index", "Search", "Ask (RAG)", "Index info"]
)

# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

with upload_tab:
    st.subheader("Upload a document")
    st.caption("POST /api/v1/data/upload/{project_id} — txt/pdf, size limit enforced by the API.")

    uploaded_file = st.file_uploader("Choose a file", type=["txt", "pdf"])
    if uploaded_file is not None:
        st.caption(
            f"{uploaded_file.name} · {uploaded_file.size} bytes · "
            f"{uploaded_file.type or 'unknown type'}"
        )
        if st.button("Upload", type="primary"):
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                )
            }
            data = request_json(
                "POST",
                f"/api/v1/data/upload/{project_id}",
                files=files,
                timeout=600,
            )
            if data is not None:
                file_id = str(data.get("file_id", ""))
                st.session_state.last_file_id = file_id
                # Prefill the Process tab's File ID widget on the next run.
                st.session_state.process_file_id = file_id
                st.success(f"Uploaded. signal: {data.get('signal', 'ok')}")
                st.json(data)

# ---------------------------------------------------------------------------
# Process & index
# ---------------------------------------------------------------------------

with process_tab:
    st.subheader("Process and/or index documents")
    st.caption(
        "These endpoints enqueue Celery tasks and return immediately with a task id. "
        "Leave File ID blank to process all files already uploaded to this project."
    )

    file_id = st.text_input(
        "File ID",
        value="",
        key="process_file_id",
        placeholder="Blank = all files in the project",
    )
    col_chunk, col_overlap, col_reset = st.columns(3)
    with col_chunk:
        chunk_size = st.number_input("Chunk size", min_value=1, value=100, step=1)
    with col_overlap:
        overlap_size = st.number_input("Overlap size", min_value=0, value=20, step=1)
    with col_reset:
        do_reset = 1 if st.checkbox("Reset collection/chunks first (do_reset)") else 0

    process_payload = {
        "file_id": file_id or None,
        "chunk_size": int(chunk_size),
        "overlap_size": int(overlap_size),
        "do_reset": int(do_reset),
    }

    col_process, col_push, col_index = st.columns(3)
    with col_process:
        if st.button("Process only", use_container_width=True):
            data = request_json(
                "POST", f"/api/v1/data/process/{project_id}", json=process_payload, timeout=30
            )
            show_result(data)
    with col_push:
        if st.button("Process & push (index)", type="primary", use_container_width=True):
            data = request_json(
                "POST",
                f"/api/v1/data/process-and-push/{project_id}",
                json=process_payload,
                timeout=30,
            )
            show_result(data)
    with col_index:
        if st.button("Index only (already processed)", use_container_width=True):
            data = request_json(
                "POST",
                f"/api/v1/nlp/index/push/{project_id}",
                json={"do_reset": int(do_reset)},
                timeout=30,
            )
            show_result(data)

# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

with search_tab:
    st.subheader("Semantic search over indexed chunks")
    st.caption("POST /api/v1/nlp/index/search/{project_id}")

    search_query = st.text_input("Query", key="search_query", placeholder="Ask the index a question…")
    search_limit = st.slider("Results", min_value=1, max_value=50, value=10, key="search_limit")

    if st.button("Search", type="primary", key="search_button"):
        if not search_query.strip():
            st.warning("Enter a query first.")
        else:
            data = request_json(
                "POST",
                f"/api/v1/nlp/index/search/{project_id}",
                json={"text": search_query, "limit": int(search_limit)},
                timeout=180,
            )
            if data is not None:
                results = data.get("search_results", [])
                st.success(f"Signal: {data.get('signal', 'ok')} · {len(results)} result(s)")
                for idx, result in enumerate(results, start=1):
                    st.markdown(f"**#{idx} — score {result.get('score')}**")
                    st.write(result.get("text", ""))

# ---------------------------------------------------------------------------
# Ask (RAG)
# ---------------------------------------------------------------------------

with ask_tab:
    st.subheader("Ask a question (RAG)")
    st.caption("POST /api/v1/nlp/index/ask/{project_id}")

    ask_query = st.text_input("Question", key="ask_query", placeholder="What does the document say about…?")
    ask_limit = st.slider("Context documents", min_value=1, max_value=50, value=10, key="ask_limit")

    if st.button("Ask", type="primary", key="ask_button"):
        if not ask_query.strip():
            st.warning("Enter a question first.")
        else:
            data = request_json(
                "POST",
                f"/api/v1/nlp/index/ask/{project_id}",
                json={"text": ask_query, "limit": int(ask_limit)},
                timeout=300,
            )
            if data is not None:
                st.success(f"Signal: {data.get('signal', 'ok')}")
                # The API serializes the answer under the key "answer " (trailing space).
                answer = data.get("answer ", data.get("answer", ""))
                st.markdown("### Answer")
                st.write(answer)
                with st.expander("Full prompt sent to the LLM"):
                    st.code(data.get("full_prompt") or "", language=None)
                with st.expander("Chat history"):
                    st.json(data.get("chat_history"))

# ---------------------------------------------------------------------------
# Index info
# ---------------------------------------------------------------------------

with info_tab:
    st.subheader("Vector index info")
    st.caption("GET /api/v1/nlp/index/info/{project_id}")

    if st.button("Fetch index info", type="primary"):
        data = request_json("GET", f"/api/v1/nlp/index/info/{project_id}", timeout=60)
        show_result(data)
