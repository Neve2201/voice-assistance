"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.support import router as support_router
from app.config.settings import get_settings
from app.core.device import DEVICE_INFO
from app.core.logging import get_logger
from app.database.database import init_db

logger = get_logger("main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database and log startup hardware configuration."""
    settings = get_settings()
    logger.info(
        f"Starting {settings.APP_NAME} | env={settings.APP_ENV} | device={DEVICE_INFO.device_str}"
    )
    init_db()
    yield
    logger.info("Shutting down application.")


app = FastAPI(
    title=get_settings().APP_NAME,
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(support_router)


@app.get("/health")
def health_check():
    """Health check endpoint for deployment platforms."""
    return {"status": "ok"}
