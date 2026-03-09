from __future__ import annotations

from dataclasses import dataclass

from app.services.vision.alignment.schemas import AlignedFace
from app.services.vision.detection.schemas import FaceDetection
from app.services.vision.embedding.schemas import FaceEmbedding


@dataclass(frozen=True, slots=True)
class EnrollmentArtifact:
    detection: FaceDetection
    aligned_face: AlignedFace
    embedding: FaceEmbedding