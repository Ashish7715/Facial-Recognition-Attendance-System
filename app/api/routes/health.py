import logging

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import get_db_session
from app.schemas.health import HealthResponse, ReadinessResponse
from app.services.vision.detection.insightface_detector import InsightFaceDetector
from app.services.vision.embedding.arcface_embedder import ArcFaceEmbedder
from app.services.vision.recognition.faiss_index_service import FaissIndexService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
    )


@router.get("/ready", response_model=ReadinessResponse)
def ready(db: Session = Depends(get_db_session)) -> ReadinessResponse:
    settings = get_settings()

    db.execute(text("SELECT 1"))

    faiss_service = FaissIndexService(
        enabled=settings.recognition_faiss_enabled,
        min_profiles=settings.recognition_faiss_min_profiles,
    )
    faiss_status = faiss_service.get_cache_status()

    detector_status = "loaded" if InsightFaceDetector.is_shared_loaded() else "not_loaded"
    embedder_status = "loaded" if ArcFaceEmbedder.is_shared_loaded() else "not_loaded"

    logger.info(
        "Readiness check passed",
        extra={
            "database": "ok",
            "detector_status": detector_status,
            "embedder_status": embedder_status,
            "faiss_enabled": faiss_status.enabled,
            "faiss_available": faiss_status.available,
            "faiss_cached": faiss_status.cached,
            "faiss_index_size": faiss_status.index_size,
        },
    )

    return ReadinessResponse(
        status="ready",
        database="ok",
        detector=detector_status,
        embedder=embedder_status,
        faiss_enabled=faiss_status.enabled,
        faiss_available=faiss_status.available,
        faiss_cached=faiss_status.cached,
        faiss_index_size=faiss_status.index_size,
    )