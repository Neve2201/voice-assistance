"""Custom domain exceptions for the customer support assistant."""


class NeveBaseError(Exception):
    """Base exception for all application errors."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class AudioValidationError(NeveBaseError):
    """Raised when uploaded audio is empty, corrupted, or exceeds limits."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class UnsupportedLanguageError(NeveBaseError):
    """Raised when detected or requested language is not supported."""

    def __init__(self, language: str) -> None:
        super().__init__(f"Unsupported language: {language}", status_code=400)


class SpeechRecognitionError(NeveBaseError):
    """Raised when ASR fails to transcribe audio."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=500)


class TTSError(NeveBaseError):
    """Raised when Text-to-Speech synthesis fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=500)


class RAGError(NeveBaseError):
    """Raised when knowledge base indexing or retrieval fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=500)
