from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from uuid import UUID

import numpy as np
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import (
    LivenessStatus,
    RecognitionLog,
    RecognitionResultStatus,
)
from app.repositories.face_profile_repository import FaceProfileRepository
from app.repositories.recognition_log_repository import RecognitionLogRepository
from app.services.vision.alignment.landmark_aligner import LandmarkFaceAligner
from app.services.vision.detection.insightface_detector import InsightFaceDetector
from app.services.vision.detection.utils import require_landmarks
from app.services.vision.embedding.arcface_embedder import ArcFaceEmbedder
from app.services.vision.recognition.faiss_index_service import FaissIndexService
from app.services.vision.recognition.schemas import EnrolledEmbedding
from app.services.vision.recognition.service import RecognitionService


@dataclass(frozen=True, slots=True)
class PersistedRecognitionResult:
    matched: bool
    user_id: UUID | None
    similarity: float | None
    threshold: float
    result_status: str
    recognition_log_id: UUID
    message: str
    detection_latency_ms: int | None
    alignment_latency_ms: int | None
    embedding_latency_ms: int | None
    retrieval_latency_ms: int | None
    matching_latency_ms: int | None
    recognition_latency_ms: int | None


class FaceRecognitionService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.face_profile_repository = FaceProfileRepository(db)
        self.recognition_log_repository = RecognitionLogRepository(db)

        self.detector = InsightFaceDetector()
        self.aligner = LandmarkFaceAligner(output_size=(112, 112))
        self.embedder = ArcFaceEmbedder(use_gpu=False)
        self.matcher = RecognitionService()

        settings = get_settings()
        self.faiss_index_service = FaissIndexService(
            enabled=settings.recognition_faiss_enabled,
            min_profiles=settings.recognition_faiss_min_profiles,
        )
        self.faiss_top_k = settings.recognition_faiss_top_k

    def _get_profile_embedding_vector(self, profile) -> np.ndarray:
        if profile.embedding_vector_pgvector is not None:
            return np.array(profile.embedding_vector_pgvector, dtype=np.float32)

        return np.array(profile.embedding_vector, dtype=np.float32)

    def recognize_from_bytes(
        self,
        image_bytes: bytes,
        device_id: UUID | None = None,
    ) -> PersistedRecognitionResult:
        if not image_bytes:
            raise ValueError("Image bytes are empty.")

        import cv2

        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Failed to decode uploaded image bytes.")

        started = perf_counter()

        detection_latency_ms: int | None = None
        alignment_latency_ms: int | None = None
        embedding_latency_ms: int | None = None
        retrieval_latency_ms: int | None = None
        matching_latency_ms: int | None = None

        try:
            detection_started = perf_counter()
            detections = self.detector.detect(image)
            detection_latency_ms = int((perf_counter() - detection_started) * 1000)

            if len(detections) == 0:
                log = self._create_recognition_log(
                    matched_user_id=None,
                    top_similarity_score=None,
                    second_best_score=None,
                    result_status=RecognitionResultStatus.NO_FACE,
                    device_id=device_id,
                )
                return PersistedRecognitionResult(
                    matched=False,
                    user_id=None,
                    similarity=None,
                    threshold=self.matcher.threshold,
                    result_status=RecognitionResultStatus.NO_FACE.value,
                    recognition_log_id=log.id,
                    message="No face detected.",
                    detection_latency_ms=detection_latency_ms,
                    alignment_latency_ms=None,
                    embedding_latency_ms=None,
                    retrieval_latency_ms=None,
                    matching_latency_ms=None,
                    recognition_latency_ms=int((perf_counter() - started) * 1000),
                )

            if len(detections) > 1:
                log = self._create_recognition_log(
                    matched_user_id=None,
                    top_similarity_score=None,
                    second_best_score=None,
                    result_status=RecognitionResultStatus.MULTIPLE_FACES,
                    device_id=device_id,
                )
                return PersistedRecognitionResult(
                    matched=False,
                    user_id=None,
                    similarity=None,
                    threshold=self.matcher.threshold,
                    result_status=RecognitionResultStatus.MULTIPLE_FACES.value,
                    recognition_log_id=log.id,
                    message="Multiple faces detected.",
                    detection_latency_ms=detection_latency_ms,
                    alignment_latency_ms=None,
                    embedding_latency_ms=None,
                    retrieval_latency_ms=None,
                    matching_latency_ms=None,
                    recognition_latency_ms=int((perf_counter() - started) * 1000),
                )

            detection = require_landmarks(detections[0])

            alignment_started = perf_counter()
            aligned_face = self.aligner.align(image, detection)
            alignment_latency_ms = int((perf_counter() - alignment_started) * 1000)

            embedding_started = perf_counter()
            embedding = self.embedder.embed(aligned_face)
            embedding_latency_ms = int((perf_counter() - embedding_started) * 1000)

            face_profiles = self.face_profile_repository.list_all_active()
            enrolled_embeddings = [
                EnrolledEmbedding(
                    user_id=str(profile.user_id),
                    embedding=self._get_profile_embedding_vector(profile),
                    source_label=str(profile.id),
                )
                for profile in face_profiles
            ]

            retrieval_started = perf_counter()
            shortlisted_embeddings = enrolled_embeddings
            if enrolled_embeddings:
                faiss_result = self.faiss_index_service.search(
                    query_vector=embedding.vector,
                    enrolled_embeddings=enrolled_embeddings,
                    top_k=self.faiss_top_k,
                )
                shortlisted_embeddings = faiss_result.candidates
            retrieval_latency_ms = int((perf_counter() - retrieval_started) * 1000)

            matching_started = perf_counter()
            decision = self.matcher.recognize(
                embedding,
                shortlisted_embeddings,
                top_k=5,
            )
            matching_latency_ms = int((perf_counter() - matching_started) * 1000)

            ranked = decision.ranked_candidates
            second_best = ranked[1].best_similarity if len(ranked) > 1 else None

            if decision.matched and decision.user_id is not None:
                matched_user_id = UUID(decision.user_id)
                log = self._create_recognition_log(
                    matched_user_id=matched_user_id,
                    top_similarity_score=decision.similarity,
                    second_best_score=second_best,
                    result_status=RecognitionResultStatus.MATCHED,
                    detector_name=detection.detector_name,
                    embedding_model_name=embedding.model_name,
                    embedding_model_version="v1",
                    device_id=device_id,
                )
                return PersistedRecognitionResult(
                    matched=True,
                    user_id=matched_user_id,
                    similarity=decision.similarity,
                    threshold=decision.threshold,
                    result_status=RecognitionResultStatus.MATCHED.value,
                    recognition_log_id=log.id,
                    message="Face recognized successfully.",
                    detection_latency_ms=detection_latency_ms,
                    alignment_latency_ms=alignment_latency_ms,
                    embedding_latency_ms=embedding_latency_ms,
                    retrieval_latency_ms=retrieval_latency_ms,
                    matching_latency_ms=matching_latency_ms,
                    recognition_latency_ms=int((perf_counter() - started) * 1000),
                )

            log = self._create_recognition_log(
                matched_user_id=None,
                top_similarity_score=decision.similarity,
                second_best_score=second_best,
                result_status=RecognitionResultStatus.UNKNOWN,
                detector_name=detection.detector_name,
                embedding_model_name=embedding.model_name,
                embedding_model_version="v1",
                device_id=device_id,
            )
            return PersistedRecognitionResult(
                matched=False,
                user_id=None,
                similarity=decision.similarity,
                threshold=decision.threshold,
                result_status=RecognitionResultStatus.UNKNOWN.value,
                recognition_log_id=log.id,
                message="Face not recognized.",
                detection_latency_ms=detection_latency_ms,
                alignment_latency_ms=alignment_latency_ms,
                embedding_latency_ms=embedding_latency_ms,
                retrieval_latency_ms=retrieval_latency_ms,
                matching_latency_ms=matching_latency_ms,
                recognition_latency_ms=int((perf_counter() - started) * 1000),
            )

        except ValueError:
            raise
        except Exception as exc:
            log = self._create_recognition_log(
                matched_user_id=None,
                top_similarity_score=None,
                second_best_score=None,
                result_status=RecognitionResultStatus.PIPELINE_ERROR,
                device_id=device_id,
            )
            return PersistedRecognitionResult(
                matched=False,
                user_id=None,
                similarity=None,
                threshold=self.matcher.threshold,
                result_status=RecognitionResultStatus.PIPELINE_ERROR.value,
                recognition_log_id=log.id,
                message=f"Recognition pipeline failed: {str(exc)}",
                detection_latency_ms=detection_latency_ms,
                alignment_latency_ms=alignment_latency_ms,
                embedding_latency_ms=embedding_latency_ms,
                retrieval_latency_ms=retrieval_latency_ms,
                matching_latency_ms=matching_latency_ms,
                recognition_latency_ms=int((perf_counter() - started) * 1000),
            )

    def _create_recognition_log(
        self,
        matched_user_id: UUID | None,
        top_similarity_score: float | None,
        second_best_score: float | None,
        result_status: RecognitionResultStatus,
        detector_name: str | None = None,
        embedding_model_name: str | None = None,
        embedding_model_version: str | None = None,
        device_id: UUID | None = None,
    ) -> RecognitionLog:
        log = RecognitionLog(
            matched_user_id=matched_user_id,
            top_similarity_score=top_similarity_score,
            second_best_score=second_best_score,
            threshold_used=self.matcher.threshold,
            result_status=result_status,
            liveness_score=None,
            liveness_method=None,
            liveness_status=LivenessStatus.NOT_RUN,
            detector_name=detector_name,
            embedding_model_name=embedding_model_name,
            embedding_model_version=embedding_model_version,
            latency_ms=None,
            device_id=device_id,
            image_retained=False,
        )
        persisted = self.recognition_log_repository.create(log)
        self.db.commit()
        return persisted