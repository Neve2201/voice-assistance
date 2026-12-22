"""Grounded, multilingual AI response generation with local LLM and safe fallback."""

import os
import time
from typing import Any, List, Optional

import torch

from app.config.settings import get_settings
from app.core.device import DEVICE, DEVICE_INFO
from app.core.logging import get_logger
from app.rag.retriever import RetrievedDocument

logger = get_logger("ai.response_generator")

NO_INFO_MESSAGES = {
    "en": (
        "I could not find verified information about that in our support knowledge base. "
        "Please contact our human support team for further assistance."
    ),
    "hi": (
        "मुझे हमारे सहायता ज्ञानकोष में इस विषय की सत्यापित जानकारी नहीं मिली। "
        "कृपया अधिक सहायता के लिए हमारी मानव सहायता टीम से संपर्क करें।"
    ),
}

GREETING_MESSAGES = {
    "en": "Hello! Welcome to customer support. How can I help you today?",
    "hi": "नमस्ते! ग्राहक सहायता में आपका स्वागत है। आज मैं आपकी क्या मदद कर सकता हूँ?",
}


class ResponseGenerator:
    """Generates grounded customer support responses in English and Hindi."""

    def __init__(self) -> None:
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_failed = False

    def _load_llm(self) -> bool:
        if os.getenv("USE_LIGHTWEIGHT_MODE", "false").lower() == "true":
            self._load_failed = True
            return False
        if self._model is not None:
            return True
        if self._load_failed:
            return False

        settings = get_settings()
        start = time.perf_counter()
        logger.info(
            f"Loading local LLM '{settings.LLM_MODEL_NAME}' on device='{DEVICE_INFO.device_str}'"
        )
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                settings.LLM_MODEL_NAME, local_files_only=True
            )
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                settings.LLM_MODEL_NAME, local_files_only=True
            ).to(DEVICE)
            self._model.eval()
            elapsed = time.perf_counter() - start
            logger.info(f"Local LLM loaded in {elapsed:.2f}s")
            return True
        except Exception as exc:
            logger.warning(f"Local LLM unavailable ({exc}); using grounded extractive fallback.")
            self._load_failed = True
            return False

    def generate(
        self,
        query: str,
        language: str,
        intent: str,
        retrieved_docs: List[RetrievedDocument],
        history_summary: str = "",
    ) -> str:
        """Generate a grounded response based on retrieved knowledge and intent."""
        if intent == "greeting" and not retrieved_docs:
            return GREETING_MESSAGES.get(language, GREETING_MESSAGES["en"])

        if not retrieved_docs:
            return NO_INFO_MESSAGES.get(language, NO_INFO_MESSAGES["en"])

        # For Hindi, return the grounded Hindi knowledge or translated summary directly
        # because flan-t5-small is English-centric.
        if language == "hi":
            hindi_docs = [d for d in retrieved_docs if d.category == "hindi_support"]
            chosen = hindi_docs[0] if hindi_docs else retrieved_docs[0]
            return f"{chosen.title}: {chosen.content}"

        context = "\n".join(f"- {d.title}: {d.content}" for d in retrieved_docs[:2])
        if self._load_llm() and self._tokenizer is not None and self._model is not None:
            try:
                prompt = (
                    "Answer the customer support question concisely using only the context below.\n"
                    f"Context:\n{context}\n"
                    f"History: {history_summary}\n"
                    f"Question: {query}\n"
                    "Answer:"
                )
                inputs = self._tokenizer(
                    prompt, return_tensors="pt", truncation=True, max_length=512
                ).to(DEVICE)
                with torch.inference_mode():
                    outputs = self._model.generate(
                        **inputs,
                        max_new_tokens=get_settings().LLM_MAX_NEW_TOKENS,
                        do_sample=False,
                    )
                answer = self._tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
                if answer:
                    return answer
            except Exception as exc:
                logger.warning(f"LLM generation error ({exc}); falling back to extractive context.")

        return retrieved_docs[0].content


_generator_instance: Optional[ResponseGenerator] = None


def get_response_generator() -> ResponseGenerator:
    """Return singleton ResponseGenerator instance."""
    global _generator_instance
    if _generator_instance is None:
        _generator_instance = ResponseGenerator()
    return _generator_instance
