"""Repository layer for conversation and message persistence."""

from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Conversation, Message


class ConversationRepository:
    """Data access methods for conversations and messages."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def get_or_create_conversation(self, session_id: str, language: str = "en") -> Conversation:
        """Fetch existing conversation by session_id or create a new one."""
        stmt = select(Conversation).where(Conversation.session_id == session_id)
        conv = self.db.execute(stmt).scalar_one_or_none()
        if conv is None:
            conv = Conversation(session_id=session_id, language=language)
            self.db.add(conv)
            self.db.commit()
            self.db.refresh(conv)
        return conv

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        detected_language: Optional[str] = None,
        intent: Optional[str] = None,
        status: str = "completed",
    ) -> Message:
        """Persist a new message in a conversation."""
        msg = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            detected_language=detected_language,
            intent=intent,
            status=status,
        )
        self.db.add(msg)
        self.db.commit()
        self.db.refresh(msg)
        return msg

    def get_history(self, session_id: str, limit: int = 20) -> List[Message]:
        """Return recent messages for a session ordered chronologically."""
        stmt = (
            select(Message)
            .join(Conversation)
            .where(Conversation.session_id == session_id)
            .order_by(Message.id.asc())
            .limit(limit)
        )
        return list(self.db.execute(stmt).scalars().all())

    def reset_conversation(self, session_id: str) -> bool:
        """Delete a conversation and all its messages. Returns True if existed."""
        stmt = select(Conversation).where(Conversation.session_id == session_id)
        conv = self.db.execute(stmt).scalar_one_or_none()
        if conv is None:
            return False
        self.db.delete(conv)
        self.db.commit()
        return True
