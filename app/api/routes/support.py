"""FastAPI routes for health, hardware diagnostics, voice/text support, and history."""

import base64
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from app.config.settings import get_settings
from app.core.device import DEVICE_INFO, get_gpu_memory_stats
from app.core.exceptions import NeveBaseError
from app.core.security import InMemoryRateLimiter, validate_audio_upload
from app.database.database import get_db
from app.database.repository import ConversationRepository
from app.schemas.support import HistoryResponse, MessageItem, SupportQueryResponse, TextQueryRequest
from app.services.customer_support_service import CustomerSupportService

router = APIRouter(prefix="/api/v1", tags=["support"])
_rate_limiter = InMemoryRateLimiter(
    max_requests=get_settings().RATE_LIMIT_REQUESTS,
    window_seconds=get_settings().RATE_LIMIT_WINDOW_SEC,
)


def _check_rate_limit(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    if not _rate_limiter.is_allowed(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again later.")


@router.get("/health")
def health_check() -> dict:
    """Return service health and hardware device status."""
    return {
        "status": "ok",
        "device": DEVICE_INFO.device_str,
        "cuda_available": DEVICE_INFO.cuda_available,
        "gpu_name": DEVICE_INFO.gpu_name,
        "pytorch_version": DEVICE_INFO.pytorch_version,
        "gpu_memory": get_gpu_memory_stats(),
    }


@router.post("/support/text", response_model=SupportQueryResponse)
def text_support(
    payload: TextQueryRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> SupportQueryResponse:
    """Process a text customer support query."""
    _check_rate_limit(request)
    try:
        service = CustomerSupportService(db)
        res = service.process_text_query(
            session_id=payload.session_id,
            text=payload.text,
            language_override=payload.language,
        )
        return SupportQueryResponse(
            session_id=res.session_id,
            query_text=res.query_text,
            detected_language=res.detected_language,
            intent=res.intent,
            intent_confidence=res.intent_confidence,
            entities=res.entities,
            answer_text=res.answer_text,
            sources=res.sources,
            audio_base64=None,
            latency_ms=res.latency_ms,
        )
    except NeveBaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/support/voice", response_model=SupportQueryResponse)
async def voice_support(
    request: Request,
    session_id: str = Form(...),
    language: Optional[str] = Form(default=None),
    audio: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> SupportQueryResponse:
    """Process a voice customer support query (Audio -> ASR -> RAG -> LLM -> TTS)."""
    _check_rate_limit(request)
    content = await audio.read()
    try:
        validate_audio_upload(audio.filename or "audio.wav", content)
        service = CustomerSupportService(db)
        res = await service.process_voice_query(
            session_id=session_id,
            audio_bytes=content,
            language_hint=language if language and language != "auto" else None,
        )
        audio_b64 = base64.b64encode(res.audio_bytes).decode("ascii") if res.audio_bytes else None
        return SupportQueryResponse(
            session_id=res.session_id,
            query_text=res.query_text,
            detected_language=res.detected_language,
            intent=res.intent,
            intent_confidence=res.intent_confidence,
            entities=res.entities,
            answer_text=res.answer_text,
            sources=res.sources,
            audio_base64=audio_b64,
            latency_ms=res.latency_ms,
        )
    except NeveBaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("/support/history/{session_id}", response_model=HistoryResponse)
def get_history(session_id: str, db: Session = Depends(get_db)) -> HistoryResponse:
    """Retrieve conversation history for a session."""
    repo = ConversationRepository(db)
    msgs = repo.get_history(session_id=session_id)
    return HistoryResponse(
        session_id=session_id,
        messages=[
            MessageItem(
                role=m.role,
                content=m.content,
                detected_language=m.detected_language,
                intent=m.intent,
                created_at=m.created_at.isoformat(),
            )
            for m in msgs
        ],
    )


@router.delete("/support/history/{session_id}")
def reset_history(session_id: str, db: Session = Depends(get_db)) -> dict:
    """Reset/delete conversation history for a session."""
    repo = ConversationRepository(db)
    deleted = repo.reset_conversation(session_id=session_id)
    return {"session_id": session_id, "reset": deleted}
