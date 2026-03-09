import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import ORJSONResponse

from app.api.router import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.services.vision.detection.insightface_detector import InsightFaceDetector
from app.services.vision.embedding.arcface_embedder import ArcFaceEmbedder

settings = get_settings()
configure_logging(settings.log_level)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting application")
    logger.info(f"Environment={settings.app_env}")

    detector = None
    embedder = None

    try:
        detector = InsightFaceDetector()
        detector.load()
        logger.info("Detector warm load complete")

        embedder = ArcFaceEmbedder(use_gpu=False)
        embedder.load()
        logger.info("Embedder warm load complete")
    except Exception:
        logger.exception("Startup warm loading failed; application will continue without preload")

    app.state.detector = detector
    app.state.embedder = embedder

    yield

    logger.info("Shutting down application")


app = FastAPI(
    title=settings.app_name,
    debug=settings.app_debug,
    default_response_class=ORJSONResponse,
    lifespan=lifespan,
)

app.include_router(api_router)