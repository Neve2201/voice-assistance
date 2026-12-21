"""End-to-end customer support orchestration service."""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.ai.response_generator import get_response_generator
from app.core.logging import get_logger
from app.core.security import sanitize_text_input
from app.database.repository import ConversationRepository
from app.nlp.entity_extractor import extract_entities
from app.nlp.intent_classifier import classify_intent
from app.rag.retriever import RetrievedDocument, get_retriever
from app.speech.audio_processor import load_and_preprocess_audio
from app.speech.language_detection import detect_text_language, validate_supported_language
from app.speech.speech_recognition import get_speech_recognizer
from app.speech.text_to_speech import synthesize_speech

logger = get_logger("services.support")


@dataclass
class SupportResponse:
    """Structured response from the customer support pipeline."""

    session_id: str
    query_text: str
    detected_language: str
    intent: str
    intent_confidence: float
    entities: Dict[str, List[str]]
    answer_text: str
    sources: List[Dict[str, object]]
    audio_bytes: Optional[bytes]
    latency_ms: float


class CustomerSupportService:
    """Coordinates Speech, NLP, RAG, LLM, TTS, and Conversation persistence."""

    def __init__(self, db: Session) -> None:
        self.repo = ConversationRepository(db)

    def process_text_query(
        self,
        session_id: str,
        text: str,
        language_override: Optional[str] = None,
    ) -> SupportResponse:
        """Process a text query through NLP, RAG, LLM, and persist the turn."""
        start = time.perf_counter()
        cleaned_text = sanitize_text_input(text)

        if language_override:
            lang = validate_supported_language(language_override)
        else:
            lang, _ = detect_text_language(cleaned_text)

        conv = self.repo.get_or_create_conversation(session_id=session_id, language=lang)
        history = self.repo.get_history(session_id=session_id, limit=6)
        history_summary = " | ".join(f"{m.role}: {m.content[:80]}" for m in history[-4:])

        intent_res = classify_intent(cleaned_text)
        entities = extract_entities(cleaned_text)
        retrieved: List[RetrievedDocument] = get_retriever().retrieve(cleaned_text)

        answer = get_response_generator().generate(
            query=cleaned_text,
            language=lang,
            intent=intent_res.intent,
            retrieved_docs=retrieved,
            history_summary=history_summary,
        )

        self.repo.add_message(
            conversation_id=conv.id,
            role="user",
            content=cleaned_text,
            detected_language=lang,
            intent=intent_res.intent,
        )
        self.repo.add_message(
            conversation_id=conv.id,
            role="assistant",
            content=answer,
            detected_language=lang,
            intent=intent_res.intent,
        )

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        sources = [
            {"doc_id": d.doc_id, "title": d.title, "category": d.category, "score": d.score}
            for d in retrieved
        ]
        return SupportResponse(
            session_id=session_id,
            query_text=cleaned_text,
            detected_language=lang,
            intent=intent_res.intent,
            intent_confidence=intent_res.confidence,
            entities=entities,
            answer_text=answer,
            sources=sources,
            audio_bytes=None,
            latency_ms=elapsed_ms,
        )

    async def process_voice_query(
        self,
        session_id: str,
        audio_bytes: bytes,
        language_hint: Optional[str] = None,
    ) -> SupportResponse:
        """Process a voice query: Audio -> ASR -> NLP -> RAG -> LLM -> TTS."""
        start = time.perf_counter()
        waveform, _, duration = load_and_preprocess_audio(audio_bytes)
        asr_result = get_speech_recognizer().transcribe(
            waveform, duration_seconds=duration, language_hint=language_hint
        )

        if not asr_result.text:
            lang = language_hint or "en"
            fallback_msg = (
                "I could not hear any clear speech. Please try speaking again."
                if lang == "en"
                else "मुझे कोई स्पष्ट आवाज़ सुनाई नहीं दी। कृपया फिर से बोलें।"
            )
            tts_bytes = await synthesize_speech(fallback_msg, language=lang)
            return SupportResponse(
                session_id=session_id,
                query_text="",
                detected_language=lang,
                intent="unclear_speech",
                intent_confidence=0.0,
                entities={"order_ids": [], "emails": [], "phones": []},
                answer_text=fallback_msg,
                sources=[],
                audio_bytes=tts_bytes,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )

        text_resp = self.process_text_query(
            session_id=session_id,
            text=asr_result.text,
            language_override=language_hint or asr_result.language,
        )

        tts_audio: Optional[bytes] = None
        try:
            tts_audio = await synthesize_speech(
                text_resp.answer_text, language=text_resp.detected_language
            )
        except Exception as exc:
            logger.warning(f"TTS synthesis failed, returning text-only response: {exc}")

        text_resp.audio_bytes = tts_audio
        text_resp.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return text_resp
