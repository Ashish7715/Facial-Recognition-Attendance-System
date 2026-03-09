from __future__ import annotations

from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.vision.detection.base import FaceDetector
from app.services.vision.detection.schemas import (
    BoundingBox,
    DetectionConfig,
    FaceDetection,
    FaceLandmarks,
    Point2D,
)
from app.services.vision.detection.utils import (
    filter_by_min_face_size,
    sort_detections_by_area_desc,
)

settings = get_settings()
logger = get_logger(__name__)


class InsightFaceDetector(FaceDetector):
    _shared_apps: dict[tuple[Any, ...], Any] = {}
    _shared_lock = RLock()

    def __init__(self, config: DetectionConfig | None = None) -> None:
        if config is None:
            config = build_retinaface_detection_config()

        super().__init__(config)
        self._app: Any | None = None
        self._resolved_use_gpu: bool | None = None

    @property
    def name(self) -> str:
        return "insightface_retinaface"

    def is_loaded(self) -> bool:
        return self._app is not None

    @classmethod
    def is_shared_loaded(cls) -> bool:
        with cls._shared_lock:
            return len(cls._shared_apps) > 0

    def load(self) -> None:
        if self._app is not None:
            return

        resolved_use_gpu = self._resolve_use_gpu()
        cache_key = self._build_cache_key(resolved_use_gpu)

        with self._shared_lock:
            cached_app = self._shared_apps.get(cache_key)
            if cached_app is not None:
                self._app = cached_app
                self._resolved_use_gpu = resolved_use_gpu

                logger.debug(
                    "Reusing shared InsightFace detector",
                    extra={
                        "backend": self.config.backend,
                        "resolved_use_gpu": resolved_use_gpu,
                        "input_size": self.config.input_size,
                    },
                )
                return

            logger.info(
                "Loading InsightFace detector",
                extra={
                    "backend": self.config.backend,
                    "requested_use_gpu": self.config.use_gpu,
                    "resolved_use_gpu": resolved_use_gpu,
                    "input_size": self.config.input_size,
                    "min_face_size": self.config.min_face_size,
                    "available_providers": ort.get_available_providers(),
                },
            )

            ctx_id = 0 if resolved_use_gpu else -1

            app = FaceAnalysis(
                name="buffalo_l",
                allowed_modules=["detection"],
            )
            app.prepare(ctx_id=ctx_id, det_size=self.config.input_size)

            self._shared_apps[cache_key] = app
            self._app = app
            self._resolved_use_gpu = resolved_use_gpu

            logger.info(
                "InsightFace detector loaded successfully",
                extra={
                    "ctx_id": ctx_id,
                    "detector_name": self.name,
                    "resolved_use_gpu": resolved_use_gpu,
                },
            )

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        self._validate_input_image(image)

        if self._app is None:
            self.load()

        assert self._app is not None

        try:
            raw_faces = self._app.get(image)
        except Exception as exc:
            logger.exception("InsightFace inference failed")
            raise RuntimeError("InsightFace inference failed.") from exc

        detections = [self._convert_face(face) for face in raw_faces]
        detections = filter_by_min_face_size(detections, self.config.min_face_size)
        detections = sort_detections_by_area_desc(detections)

        logger.debug(
            "InsightFace detection complete",
            extra={"faces_detected": len(detections)},
        )

        return detections

    def _resolve_use_gpu(self) -> bool:
        if self._resolved_use_gpu is not None:
            return self._resolved_use_gpu

        available_providers = ort.get_available_providers()
        cuda_available = "CUDAExecutionProvider" in available_providers

        if self.config.use_gpu and not cuda_available:
            logger.warning(
                "CUDA requested for InsightFace detector but not available; falling back to CPU",
                extra={"available_providers": available_providers},
            )

        self._resolved_use_gpu = self.config.use_gpu and cuda_available
        return self._resolved_use_gpu

    def _build_cache_key(self, resolved_use_gpu: bool) -> tuple[Any, ...]:
        return (
            self.config.backend,
            str(self.config.model_path),
            resolved_use_gpu,
            self.config.input_size,
            self.config.confidence_threshold,
            self.config.nms_threshold,
            self.config.max_faces,
            self.config.min_face_size,
        )

    def _validate_input_image(self, image: np.ndarray) -> None:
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

    def _convert_face(self, face: object) -> FaceDetection:
        bbox_array = np.asarray(face.bbox, dtype=float)
        bbox = BoundingBox(
            x1=float(bbox_array[0]),
            y1=float(bbox_array[1]),
            x2=float(bbox_array[2]),
            y2=float(bbox_array[3]),
        )

        landmarks = None
        if hasattr(face, "kps") and face.kps is not None:
            kps = np.asarray(face.kps, dtype=float)
            if kps.shape == (5, 2):
                landmarks = FaceLandmarks(
                    left_eye=Point2D(x=float(kps[0][0]), y=float(kps[0][1])),
                    right_eye=Point2D(x=float(kps[1][0]), y=float(kps[1][1])),
                    nose=Point2D(x=float(kps[2][0]), y=float(kps[2][1])),
                    mouth_left=Point2D(x=float(kps[3][0]), y=float(kps[3][1])),
                    mouth_right=Point2D(x=float(kps[4][0]), y=float(kps[4][1])),
                )

        confidence = float(getattr(face, "det_score", 0.0))

        return FaceDetection(
            bbox=bbox,
            confidence=confidence,
            detector_name=self.name,
            landmarks=landmarks,
        )


def build_retinaface_detection_config() -> DetectionConfig:
    return DetectionConfig(
        backend=settings.face_detector_backend,
        model_path=Path(settings.face_detector_model_path),
        use_gpu=settings.face_detector_use_gpu,
        input_size=(
            settings.face_detector_input_width,
            settings.face_detector_input_height,
        ),
        confidence_threshold=settings.face_detector_confidence_threshold,
        nms_threshold=settings.face_detector_nms_threshold,
        max_faces=settings.face_detector_max_faces,
        min_face_size=settings.face_detector_min_face_size,
    )


def build_retinaface_detector() -> InsightFaceDetector:
    config = build_retinaface_detection_config()
    return InsightFaceDetector(config=config)