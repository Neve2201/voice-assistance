"""Streamlit frontend for the Multilingual Voice-Based AI Customer Support Assistant."""

import base64
import os
import uuid
from typing import Any, Dict, Optional

import httpx
import streamlit as st

_api_host = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
if not _api_host.startswith(("http://", "https://")):
    _api_host = f"https://{_api_host}"
API_BASE = f"{_api_host}/api/v1"

st.set_page_config(
    page_title="Neve - Voice AI Support",
    layout="centered",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
        color: #f8fafc;
    }
    .hero-title {
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #94a3b8;
        margin: 0;
    }
    .badge {
        display: inline-block;
        background: #1e293b;
        color: #cbd5e1;
        border: 1px solid #334155;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.75rem;
        margin-right: 6px;
    }
    .status-pill {
        display: inline-block;
        background: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.35);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        float: right;
    }
    div.stButton > button {
        border-radius: 10px;
        border: 1px solid #334155;
        transition: transform 0.12s ease, border-color 0.15s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        border-color: #60a5fa;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <span class="status-pill">Live</span>
        <div class="hero-title">Multilingual Voice AI Support</div>
        <p class="hero-sub">Ask by voice or text in <b>English (en)</b> or <b>Hindi (hi)</b>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []


def _send_text_query(query: str, language_choice: str) -> None:
    """Send a text query to the backend and append the turn to session state."""
    with st.spinner("Generating response..."):
        try:
            body = {
                "session_id": st.session_state.session_id,
                "text": query,
                "language": None if language_choice == "auto" else language_choice,
            }
            resp = httpx.post(f"{API_BASE}/support/text", json=body, timeout=60.0)
            if resp.status_code == 200:
                payload: Dict[str, Any] = resp.json()
                st.session_state.messages.append(
                    {
                        "role": "user",
                        "content": payload["query_text"],
                        "badges": [
                            f"Lang: {payload['detected_language'].upper()}",
                            f"Intent: {payload['intent']}",
                        ],
                    }
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": payload["answer_text"],
                        "badges": [f"{payload['latency_ms']} ms"],
                        "sources": payload.get("sources", []),
                    }
                )
                st.rerun()
            else:
                st.error(f"API Error ({resp.status_code}): {resp.text}")
        except Exception as exc:
            st.error(f"Connection error: {exc}")


def _send_voice_query(audio_bytes_in: bytes, language_choice: str) -> None:
    """Send a voice query to the backend and append the turn to session state."""
    with st.spinner("Processing voice..."):
        try:
            files = {"audio": ("recording.wav", audio_bytes_in, "audio/wav")}
            data = {
                "session_id": st.session_state.session_id,
                "language": language_choice,
            }
            resp = httpx.post(f"{API_BASE}/support/voice", data=data, files=files, timeout=120.0)
            if resp.status_code == 200:
                payload = resp.json()
                st.session_state.messages.append(
                    {
                        "role": "user",
                        "content": payload["query_text"] or "[Unclear speech]",
                        "badges": [
                            f"Lang: {payload['detected_language'].upper()}",
                            f"Intent: {payload['intent']}",
                        ],
                    }
                )
                audio_bytes: Optional[bytes] = (
                    base64.b64decode(payload["audio_base64"])
                    if payload.get("audio_base64")
                    else None
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": payload["answer_text"],
                        "badges": [f"{payload['latency_ms']} ms"],
                        "audio_bytes": audio_bytes,
                        "sources": payload.get("sources", []),
                    }
                )
                st.rerun()
            else:
                st.error(f"API Error ({resp.status_code}): {resp.text}")
        except Exception as exc:
            st.error(f"Connection error: {exc}")


ctrl_col1, ctrl_col2 = st.columns([3, 1])
with ctrl_col1:
    language_choice = st.selectbox(
        "Language",
        options=["auto", "en", "hi"],
        format_func=lambda x: {"auto": "Auto-detect", "en": "English", "hi": "Hindi"}[x],
        label_visibility="collapsed",
    )
with ctrl_col2:
    if st.button("Reset", use_container_width=True):
        try:
            httpx.delete(f"{API_BASE}/support/history/{st.session_state.session_id}", timeout=10.0)
        except Exception:
            pass
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

# Quick-start sample questions when conversation is empty
if not st.session_state.messages:
    st.caption("Try a sample question:")
    cols = st.columns(2)
    samples = [
        "How do I reset my password?",
        "What is the refund policy?",
        "Where is my order?",
        "My device is not turning on",
    ]
    for idx, sample in enumerate(samples):
        if cols[idx % 2].button(sample, use_container_width=True):
            _send_text_query(sample, language_choice)

# Conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("badges"):
            badges_html = "".join(f'<span class="badge">{b}</span>' for b in msg["badges"])
            st.markdown(badges_html, unsafe_allow_html=True)
        if msg.get("audio_bytes"):
            st.audio(msg["audio_bytes"], format="audio/mp3")
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.caption(f"- **{src.get('title', 'Doc')}** (score: {src.get('score', 0)})")

prompt = st.chat_input("Ask any query", accept_audio=True)
if prompt:
    if getattr(prompt, "audio", None):
        _send_voice_query(prompt.audio.getvalue(), language_choice)
    elif getattr(prompt, "text", None):
        _send_text_query(prompt.text, language_choice)
