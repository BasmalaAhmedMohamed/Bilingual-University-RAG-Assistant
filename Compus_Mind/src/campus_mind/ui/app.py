"""Streamlit bilingual (Arabic/English) text & voice frontend for Campus Mind."""

import hashlib
import html
import re

import httpx
import streamlit as st

from campus_mind.config import get_settings

API_BASE_URL = get_settings().campus_mind_api_url.rstrip("/")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _is_primarily_arabic(text: str) -> bool:
    ar_chars = len(_ARABIC_RE.findall(text))
    return ar_chars >= 4 and ar_chars >= len(text) * 0.15


def _render_bilingual_text(text: str) -> None:
    if _is_primarily_arabic(text):
        escaped = html.escape(text).replace("\n", "<br>")
        st.markdown(
            f'<div dir="rtl" style="text-align: right; line-height: 1.7;">{escaped}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(text)


def _api_get(path: str):
    with httpx.Client(base_url=API_BASE_URL, timeout=60.0) as client:
        resp = client.get(path)
        resp.raise_for_status()
        return resp.json()


def _api_post_json(path: str, payload: dict):
    with httpx.Client(base_url=API_BASE_URL, timeout=120.0) as client:
        resp = client.post(path, json=payload)
        resp.raise_for_status()
        return resp.json()


def _api_delete(path: str):
    with httpx.Client(base_url=API_BASE_URL, timeout=30.0) as client:
        resp = client.delete(path)
        resp.raise_for_status()
        return resp.json()


def _fetch_page_image_bytes(page_image_url: str) -> bytes | None:
    try:
        with httpx.Client(base_url=API_BASE_URL, timeout=30.0) as client:
            resp = client.get(page_image_url)
            if resp.status_code == 200:
                return resp.content
    except Exception:
        return None
    return None


def _render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Page-Level Citations ({len(citations)})", expanded=False):
        for idx, cit in enumerate(citations, start=1):
            col_meta, col_img = st.columns([3, 2])
            with col_meta:
                st.markdown(
                    f"**[{idx}] {cit['doc_name']} — Page {cit['page_number']}**  \n"
                    f"Category: `{cit['doc_category']}` | Subject: `{cit['subject_name']}` | "
                    f"Block: `{cit['block_type']}` | Score: `{cit['score']}`"
                )
                if cit.get("section_heading"):
                    st.caption(f"Section: {cit['section_heading']}")
                _render_bilingual_text(cit.get("excerpt", ""))
            with col_img:
                img_bytes = _fetch_page_image_bytes(cit["page_image_url"])
                if img_bytes:
                    st.image(
                        img_bytes,
                        caption=f"{cit['doc_name']} (p.{cit['page_number']})",
                        use_container_width=True,
                    )
            if idx < len(citations):
                st.divider()


def _send_chat_question(
    question: str,
    input_mode: str,
    filters: dict,
    answer_lang_override: str,
) -> None:
    payload = {
        "session_id": st.session_state.get("active_session_id"),
        "question": question,
        "input_mode": input_mode,
        "filters": filters,
        "answer_language_override": answer_lang_override,
    }
    with st.spinner("Thinking and searching university documents..."):
        result = _api_post_json("/api/v1/chat", payload)
    st.session_state["active_session_id"] = result["session_id"]
    st.session_state["last_debug_info"] = {
        "route": result["route"],
        "detected_language": result["detected_language"],
        "answer_language": result["answer_language"],
        "standalone_query": result.get("standalone_query"),
        "rewritten_queries": result.get("rewritten_queries"),
    }


def main() -> None:
    st.set_page_config(
        page_title="Campus Mind | المساعد الجامعي الذكي",
        page_icon="🎓",
        layout="wide",
    )

    st.title("🎓 Campus Mind — Bilingual University RAG Assistant")
    st.caption(
        "Ask questions in Arabic or English (text or voice) over course PDFs and university rules with page-level visual citations."
    )

    # Fetch backend state safely.
    try:
        docs = _api_get("/api/v1/documents")
        sessions = _api_get("/api/v1/sessions")
    except Exception as exc:
        st.error(
            f"Cannot connect to Campus Mind FastAPI backend at `{API_BASE_URL}`.\n\nError: {exc}"
        )
        st.stop()

    # ------------------------------------------------------------------
    # Sidebar: Persistent Sessions, Metadata Filters & Language Settings
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Conversations")
        if st.button("➕ New Chat Session", use_container_width=True):
            created = _api_post_json("/api/v1/sessions", {})
            st.session_state["active_session_id"] = created["session_id"]
            st.rerun()

        if sessions:
            session_map = {s["session_id"]: s["title"] for s in sessions}
            session_ids = list(session_map.keys())
            current_sid = st.session_state.get("active_session_id")
            if current_sid not in session_map:
                current_sid = session_ids[0]
                st.session_state["active_session_id"] = current_sid

            selected_sid = st.selectbox(
                "Saved Sessions (SQLite)",
                options=session_ids,
                index=session_ids.index(current_sid),
                format_func=lambda sid: session_map[sid],
            )
            st.session_state["active_session_id"] = selected_sid

            if st.button("🗑️ Delete Selected Session", use_container_width=True):
                _api_delete(f"/api/v1/sessions/{selected_sid}")
                st.session_state.pop("active_session_id", None)
                st.rerun()
        else:
            st.info("Start a chat below to create your first persistent session.")

        st.divider()
        st.header("Metadata Filters")
        cat_choice = st.selectbox(
            "Document Category",
            options=["Auto (Router)", "subject_material", "university_rules"],
        )
        subjects = sorted({d["subject_name"] for d in docs})
        subj_choice = st.selectbox(
            "Subject / Collection",
            options=["All Subjects", *subjects],
        )
        lang_choice = st.selectbox(
            "Source Document Language",
            options=["All Languages", "ar", "en", "bilingual"],
        )

        st.divider()
        st.header("Language & Voice")
        answer_lang = st.selectbox(
            "Answer Language",
            options=["auto", "ar", "en"],
            help="'auto' matches the language of your question.",
        )
        voice_auto_submit = st.toggle(
            "Auto-submit voice transcript",
            value=True,
            help="Turn off to preview and edit transcribed voice questions before sending.",
        )

    filters = {
        "doc_category": None if cat_choice == "Auto (Router)" else cat_choice,
        "subject_name": None if subj_choice == "All Subjects" else subj_choice,
        "language": None if lang_choice == "All Languages" else lang_choice,
    }

    chat_tab, docs_tab = st.tabs(["💬 Chat & Voice Q&A", "📚 Knowledge Base (PDFs)"])

    # ------------------------------------------------------------------
    # Tab 1: Chat & Voice Q&A
    # ------------------------------------------------------------------
    with chat_tab:
        active_sid = st.session_state.get("active_session_id")
        messages: list[dict] = []
        if active_sid:
            try:
                messages = _api_get(f"/api/v1/sessions/{active_sid}/messages")
            except Exception:
                messages = []

        for msg in messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant" and msg.get("route"):
                    st.caption(f"Route: `{msg['route']}`")
                if msg["role"] == "user" and msg.get("input_mode") == "voice":
                    st.caption("🎤 Voice question")
                _render_bilingual_text(msg["content"])
                if msg["role"] == "assistant":
                    _render_citations(msg.get("citations", []))

        if debug := st.session_state.get("last_debug_info"):
            with st.expander("Pipeline Trace (Router & Bilingual Query Rewriter)", expanded=False):
                st.json(debug)

        st.divider()
        st.subheader("Ask a Question (Text or Voice)")

        # Voice input via Streamlit native microphone recorder
        audio_data = st.audio_input("Record voice question (Arabic or English)")
        if audio_data is not None:
            audio_bytes = audio_data.getvalue()
            audio_hash = hashlib.sha256(audio_bytes).hexdigest()
            if st.session_state.get("last_audio_hash") != audio_hash:
                st.session_state["last_audio_hash"] = audio_hash
                with st.spinner("Transcribing audio..."):
                    with httpx.Client(base_url=API_BASE_URL, timeout=60.0) as client:
                        resp = client.post(
                            "/api/v1/audio/transcribe",
                            files={"file": ("voice_question.wav", audio_bytes, "audio/wav")},
                        )
                        resp.raise_for_status()
                        transcript = resp.json()

                if voice_auto_submit:
                    _send_chat_question(
                        question=transcript["text"],
                        input_mode="voice",
                        filters=filters,
                        answer_lang_override=answer_lang,
                    )
                    st.rerun()
                else:
                    st.session_state["pending_voice_transcript"] = transcript["text"]

        if pending_transcript := st.session_state.get("pending_voice_transcript"):
            edited = st.text_area("Review & edit voice transcript", value=pending_transcript)
            col_send, col_clear = st.columns([1, 1])
            with col_send:
                if st.button("Send Voice Question", type="primary"):
                    st.session_state.pop("pending_voice_transcript", None)
                    _send_chat_question(
                        question=edited,
                        input_mode="voice",
                        filters=filters,
                        answer_lang_override=answer_lang,
                    )
                    st.rerun()
            with col_clear:
                if st.button("Discard Transcript"):
                    st.session_state.pop("pending_voice_transcript", None)
                    st.rerun()

        if prompt := st.chat_input("Type your question in Arabic or English..."):
            _send_chat_question(
                question=prompt,
                input_mode="text",
                filters=filters,
                answer_lang_override=answer_lang,
            )
            st.rerun()

    # ------------------------------------------------------------------
    # Tab 2: Documents & Ingestion
    # ------------------------------------------------------------------
    with docs_tab:
        st.subheader("Upload & Index a PDF (VLM Layout Extractor)")
        with st.form("ingest_pdf_form", clear_on_submit=True):
            uploaded_pdf = st.file_uploader("Choose PDF file", type=["pdf"])
            col1, col2, col3 = st.columns(3)
            with col1:
                in_category = st.selectbox(
                    "Category",
                    options=["subject_material", "university_rules"],
                )
            with col2:
                in_subject = st.text_input(
                    "Subject / Policy Name",
                    placeholder="e.g., Machine Learning, University Rules",
                )
            with col3:
                in_language = st.selectbox("Primary Language", options=["en", "ar", "bilingual"])
            force_reingest = st.checkbox("Force re-ingest if duplicate hash exists", value=False)
            submitted = st.form_submit_button("Ingest PDF", type="primary")

            if submitted:
                if not uploaded_pdf or not in_subject.strip():
                    st.warning("Please provide both a PDF file and a Subject / Policy Name.")
                else:
                    with st.spinner(
                        "Rendering PDF pages and running OpenAI Vision layout extraction..."
                    ):
                        with httpx.Client(base_url=API_BASE_URL, timeout=300.0) as client:
                            resp = client.post(
                                "/api/v1/documents/ingest",
                                files={
                                    "file": (
                                        uploaded_pdf.name,
                                        uploaded_pdf.getvalue(),
                                        "application/pdf",
                                    )
                                },
                                data={
                                    "doc_category": in_category,
                                    "subject_name": in_subject.strip(),
                                    "language": in_language,
                                    "force_reingest": str(force_reingest).lower(),
                                },
                            )
                            resp.raise_for_status()
                            res = resp.json()
                    st.success(
                        f"Status: `{res['status']}` — `{res['document']['doc_name']}` "
                        f"({res['document']['page_count']} pages, {res['document']['chunk_count']} chunks)"
                    )
                    st.rerun()

        st.divider()
        st.subheader(f"Indexed Documents ({len(docs)})")
        for doc in docs:
            c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
            with c1:
                st.markdown(f"**{doc['doc_name']}**")
                st.caption(f"ID: `{doc['doc_id']}`")
            with c2:
                st.markdown(f"Category: `{doc['doc_category']}`  \nSubject: `{doc['subject_name']}`")
            with c3:
                st.markdown(
                    f"Lang: `{doc['language']}` | Pages: `{doc['page_count']}` | Chunks: `{doc['chunk_count']}`"
                )
            with c4:
                if st.button("Delete", key=f"del_{doc['doc_id']}"):
                    _api_delete(f"/api/v1/documents/{doc['doc_id']}")
                    st.rerun()


if __name__ == "__main__":
    main()
