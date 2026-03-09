from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import FaceProfile, SampleStatus
from app.repositories.face_profile_repository import FaceProfileRepository
from app.repositories.user_repository import UserRepository
from app.services.vision.enrollment.schemas import EnrollmentArtifact
from app.services.vision.enrollment.service import FaceEnrollmentPipeline
from app.services.vision.recognition.faiss_index_service import FaissIndexService


@dataclass(frozen=True, slots=True)
class PersistedEnrollmentResult:
    user_id: UUID
    face_profile_id: UUID
    detection_confidence: float
    embedding_dimension: int
    active_face_profile_count: int


class FaceEnrollmentService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.user_repository = UserRepository(db)
        self.face_profile_repository = FaceProfileRepository(db)
        self.pipeline = FaceEnrollmentPipeline()

        settings = get_settings()
        self.faiss_index_service = FaissIndexService(
            enabled=settings.recognition_faiss_enabled,
            min_profiles=settings.recognition_faiss_min_profiles,
        )

    def enroll_user_face_from_bytes(
        self,
        user_id: UUID,
        image_bytes: bytes,
    ) -> PersistedEnrollmentResult:
        user = self.user_repository.get_by_id(user_id)
        if user is None:
            raise ValueError(f"User not found: {user_id}")

        artifact = self.pipeline.enroll_from_bytes(image_bytes)
        face_profile = self._build_face_profile(user_id=user_id, artifact=artifact)

        persisted = self.face_profile_repository.create(face_profile)
        active_count = self.face_profile_repository.count_active_by_user_id(user_id)

        # Stage 10: invalidate FAISS cache after enrollment mutates active profiles.
        # This preserves correctness without changing recognition contracts.
        self.faiss_index_service.invalidate_cache()

        return PersistedEnrollmentResult(
            user_id=user_id,
            face_profile_id=persisted.id,
            detection_confidence=float(artifact.detection.confidence),
            embedding_dimension=int(artifact.embedding.dimension),
            active_face_profile_count=active_count,
        )

    def _build_face_profile(
        self,
        user_id: UUID,
        artifact: EnrollmentArtifact,
    ) -> FaceProfile:
        bbox = artifact.detection.bbox
        embedding_list = artifact.embedding.vector.astype(float).tolist()

        return FaceProfile(
            user_id=user_id,
            embedding_vector=embedding_list,
            embedding_vector_pgvector=embedding_list,
            embedding_model_name=artifact.embedding.model_name,
            embedding_model_version="v1",
            detector_name=artifact.detection.detector_name,
            aligner_name="landmark_face_aligner",
            quality_score=None,
            capture_device_id=None,
            face_box_width=int(round(bbox.width)),
            face_box_height=int(round(bbox.height)),
            brightness_score=None,
            blur_score=None,
            pose_yaw_estimate=None,
            pose_pitch_estimate=None,
            liveness_status_at_enroll=None,
            sample_status=SampleStatus.ACCEPTED,
            is_active=True,
        )