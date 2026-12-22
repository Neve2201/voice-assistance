"""Streamlit frontend for the Multilingual Voice-Based AI Customer Support Assistant."""

import base64
import os
import uuid

import httpx
import streamlit as st

_api_host = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
if not _api_host.startswith(("http://", "https://")):
    _api_host = f"https://{_api_host}"
API_BASE = f"{_api_host}/api/v1"

st.set_page_config(page_title="Multilingual Voice AI Customer Support", layout="centered")
st.title("Multilingual Voice AI Customer Support")
st.caption("Supported languages: English (en) and Hindi (hi)")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Session Controls")
    language_choice = st.selectbox(
        "Language",
        options=["auto", "en", "hi"],
        format_func=lambda x: {"auto": "Auto-detect", "en": "English", "hi": "Hindi"}[x],
    )
    if st.button("Reset Conversation", use_container_width=True):
        try:
            httpx.delete(f"{API_BASE}/support/history/{st.session_state.session_id}", timeout=10.0)
        except Exception:
            pass
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(f"Session ID: {st.session_state.session_id[:8]}...")

# Display conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])
        if msg.get("audio_bytes"):
            st.audio(msg["audio_bytes"], format="audio/mp3")

st.divider()
st.subheader("Voice Input")
audio_value = st.audio_input("Record your customer support question")

if audio_value is not None:
    if st.button("Send Voice Query", type="primary"):
        with st.spinner("Processing voice query (ASR -> NLP -> RAG -> TTS)..."):
            try:
                files = {"audio": ("recording.wav", audio_value.getvalue(), "audio/wav")}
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
                            "meta": f"Lang: {payload['detected_language']} | Intent: {payload['intent']}",
                        }
                    )
                    audio_bytes = (
                        base64.b64decode(payload["audio_base64"])
                        if payload.get("audio_base64")
                        else None
                    )
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": payload["answer_text"],
                            "meta": f"Latency: {payload['latency_ms']} ms",
                            "audio_bytes": audio_bytes,
                        }
                    )
                    st.rerun()
                else:
                    st.error(f"API Error ({resp.status_code}): {resp.text}")
            except Exception as exc:
                st.error(f"Connection error: {exc}")

st.subheader("Text Input")
text_query = st.chat_input("Type your support question in English or Hindi...")
if text_query:
    with st.spinner("Generating response..."):
        try:
            body = {
                "session_id": st.session_state.session_id,
                "text": text_query,
                "language": None if language_choice == "auto" else language_choice,
            }
            resp = httpx.post(f"{API_BASE}/support/text", json=body, timeout=60.0)
            if resp.status_code == 200:
                payload = resp.json()
                st.session_state.messages.append(
                    {
                        "role": "user",
                        "content": payload["query_text"],
                        "meta": f"Lang: {payload['detected_language']} | Intent: {payload['intent']}",
                    }
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": payload["answer_text"],
                        "meta": f"Latency: {payload['latency_ms']} ms",
                    }
                )
                st.rerun()
            else:
                st.error(f"API Error ({resp.status_code}): {resp.text}")
        except Exception as exc:
            st.error(f"Connection error: {exc}")
