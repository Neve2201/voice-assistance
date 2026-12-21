"""Tests for multilingual NLP intent classification and entity extraction."""

from app.nlp.entity_extractor import extract_entities
from app.nlp.intent_classifier import classify_intent
from app.nlp.text_processor import normalize_text


def test_normalize_text():
    assert normalize_text("  Hello   world  ") == "Hello world"


def test_intent_classification_english():
    assert classify_intent("Where is my order ORD123456?").intent == "order_status"
    assert classify_intent("How long does standard delivery take?").intent == "delivery_info"
    assert classify_intent("I want to return a damaged item").intent == "return_policy"
    assert classify_intent("When will I get my refund?").intent == "refund_policy"
    assert classify_intent("I forgot my account password").intent == "account_help"


def test_intent_classification_hindi():
    assert classify_intent("मेरा ऑर्डर कहाँ है?").intent == "order_status"
    assert classify_intent("डिलीवरी में कितने दिन लगते हैं?").intent == "delivery_info"
    assert classify_intent("मुझे रिफंड कब मिलेगा?").intent == "refund_policy"


def test_intent_empty_and_unknown():
    assert classify_intent("").intent == "unknown"
    assert classify_intent("xyzzyx qwerty").intent == "general_inquiry"


def test_entity_extraction():
    entities = extract_entities("My order ORD987654 email is user@example.com phone 9876543210")
    assert "ORD987654" in entities["order_ids"]
    assert "user@example.com" in entities["emails"]
    assert "9876543210" in entities["phones"]
