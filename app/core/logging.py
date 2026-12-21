"""Centralized logging configuration with root-level logs.txt and rotation."""

import logging
import sys
from logging.handlers import RotatingFileHandler
from typing import Optional

from app.config.settings import get_settings


def setup_logging(level: Optional[int] = None) -> logging.Logger:
    """Configure centralized logging to console, logs.txt, and logs/app.log."""
    settings = get_settings()
    settings.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    log_level = level if level is not None else (logging.DEBUG if settings.DEBUG else logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger("neve")
    root_logger.setLevel(log_level)

    if root_logger.handlers:
        return root_logger

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Root-level logs.txt handler
    root_file_handler = RotatingFileHandler(
        settings.ROOT_LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    root_file_handler.setLevel(log_level)
    root_file_handler.setFormatter(formatter)
    root_logger.addHandler(root_file_handler)

    # Structured logs directory handler
    app_file_handler = RotatingFileHandler(
        settings.LOGS_DIR / "app.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    app_file_handler.setLevel(log_level)
    app_file_handler.setFormatter(formatter)
    root_logger.addHandler(app_file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the centralized 'neve' namespace."""
    setup_logging()
    return logging.getLogger(f"neve.{name}")
