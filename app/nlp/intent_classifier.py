"""Multilingual customer support intent classification (English & Hindi)."""

from dataclasses import dataclass
from typing import Dict, List

from app.core.logging import get_logger
from app.nlp.text_processor import normalize_text

logger = get_logger("nlp.intent")

INTENT_KEYWORDS: Dict[str, List[str]] = {
    "order_status": [
        "order", "track", "tracking", "where is my", "shipment", "shipped", "status",
        "ऑर्डर", "ट्रैक", "कहाँ है", "स्थिति", "शिपमेंट",
    ],
    "delivery_info": [
        "delivery", "deliver", "shipping", "arrive", "how long", "express", "standard",
        "डिलीवरी", "पहुंच", "कितने दिन", "शिपिंग",
    ],
    "return_policy": [
        "return", "send back", "exchange", "replace", "replacement", "damaged", "defective",
        "वापसी", "रिटर्न", "बदलना", "एक्सचेंज", "खराब",
    ],
    "refund_policy": [
        "refund", "money back", "reimbursement", "credited", "cancel", "cancellation",
        "रिफंड", "पैसे वापस", "रद्द", "कैंसल",
    ],
    "account_help": [
        "account", "password", "login", "sign in", "reset", "profile", "email",
        "अकाउंट", "खाता", "पासवर्ड", "लॉगिन",
    ],
    "product_info": [
        "product", "warranty", "specification", "price", "available", "stock", "features",
        "प्रोडक्ट", "वारंटी", "कीमत", "उपलब्ध",
    ],
    "troubleshooting": [
        "not working", "error", "issue", "problem", "broken", "fix", "troubleshoot", "help",
        "काम नहीं", "समस्या", "दिक्कत", "ठीक", "मदद",
    ],
    "greeting": [
        "hello", "hi", "hey", "good morning", "good evening", "namaste",
        "नमस्ते", "हेलो", "हाय",
    ],
}


@dataclass
class IntentResult:
    """Predicted intent and confidence score."""

    intent: str
    confidence: float


def classify_intent(query: str) -> IntentResult:
    """Classify customer query into a structured support intent."""
    cleaned = normalize_text(query).lower()
    if not cleaned:
        return IntentResult(intent="unknown", confidence=0.0)

    scores: Dict[str, int] = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in cleaned)
        if hits > 0:
            scores[intent] = hits

    if not scores:
        logger.debug(f"No intent matched for query: '{cleaned[:60]}'")
        return IntentResult(intent="general_inquiry", confidence=0.35)

    best_intent = max(scores, key=lambda k: scores[k])
    confidence = min(0.95, 0.55 + 0.15 * scores[best_intent])
    logger.debug(f"Classified intent='{best_intent}' (conf={confidence:.2f})")
    return IntentResult(intent=best_intent, confidence=round(confidence, 3))
