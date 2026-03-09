from __future__ import annotations

import cv2
import numpy as np

from app.services.vision.alignment.landmark_aligner import LandmarkFaceAligner
from app.services.vision.detection.insightface_detector import InsightFaceDetector
from app.services.vision.detection.utils import require_exactly_one_face, require_landmarks
from app.services.vision.embedding.arcface_embedder import ArcFaceEmbedder
from app.services.vision.enrollment.schemas import EnrollmentArtifact


class FaceEnrollmentPipeline:
    def __init__(
        self,
        detector: InsightFaceDetector | None = None,
        aligner: LandmarkFaceAligner | None = None,
        embedder: ArcFaceEmbedder | None = None,
    ) -> None:
        self._detector = detector or InsightFaceDetector()
        self._aligner = aligner or LandmarkFaceAligner(output_size=(112, 112))
        self._embedder = embedder or ArcFaceEmbedder(use_gpu=False)

    def enroll_from_image(self, image: np.ndarray) -> EnrollmentArtifact:
        self._validate_image(image)

        detections = self._detector.detect(image)
        detection = require_exactly_one_face(detections)
        detection = require_landmarks(detection)

        aligned_face = self._aligner.align(image, detection)
        embedding = self._embedder.embed(aligned_face)

        return EnrollmentArtifact(
            detection=detection,
            aligned_face=aligned_face,
            embedding=embedding,
        )

    def enroll_from_bytes(self, image_bytes: bytes) -> EnrollmentArtifact:
        if not image_bytes:
            raise ValueError("Image bytes are empty.")

        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError("Failed to decode uploaded image bytes.")

        return self.enroll_from_image(image)

    def _validate_image(self, image: np.ndarray) -> None:
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a numpy.ndarray.")
        if image.ndim != 3:
            raise ValueError("Image must have shape (H, W, C).")
        if image.shape[2] != 3:
            raise ValueError("Image must have exactly 3 channels.")
        if image.dtype != np.uint8:
            raise ValueError("Image dtype must be uint8.")
        if image.size == 0:
            raise ValueError("Image is empty.")