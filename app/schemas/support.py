"""Pydantic schemas for FastAPI request and response models."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class TextQueryRequest(BaseModel):
    """Request payload for text-based customer support queries."""

    session_id: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=2000)
    language: Optional[str] = Field(default=None, description="Optional 'en' or 'hi' override")


class SupportQueryResponse(BaseModel):
    """Response payload for both text and voice support queries."""

    session_id: str
    query_text: str
    detected_language: str
    intent: str
    intent_confidence: float
    entities: Dict[str, List[str]]
    answer_text: str
    sources: List[Dict[str, object]]
    audio_base64: Optional[str] = None
    latency_ms: float


class MessageItem(BaseModel):
    """Single message in conversation history."""

    role: str
    content: str
    detected_language: Optional[str] = None
    intent: Optional[str] = None
    created_at: str


class HistoryResponse(BaseModel):
    """Conversation history response."""

    session_id: str
    messages: List[MessageItem]
