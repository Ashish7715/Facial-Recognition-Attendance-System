from __future__ import annotations

from pathlib import Path
from threading import RLock
from typing import Any

import cv2
import numpy as np
import insightface
import onnxruntime as ort

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.vision.alignment.schemas import AlignedFace
from app.services.vision.embedding.base import FaceEmbedder
from app.services.vision.embedding.schemas import FaceEmbedding

settings = get_settings()
logger = get_logger(__name__)


class ArcFaceEmbedder(FaceEmbedder):
    """
    ArcFace-style embedder using a directly loaded InsightFace recognition model.

    This avoids the FaceAnalysis assertion that requires detection to be present.
    """

    _shared_models: dict[tuple[Any, ...], Any] = {}
    _shared_lock = RLock()

    def __init__(
        self,
        model_name: str = "buffalo_l",
        use_gpu: bool | None = None,
    ) -> None:
        self._model_name = model_name
        self._use_gpu = settings.face_detector_use_gpu if use_gpu is None else use_gpu
        self._resolved_use_gpu: bool | None = None
        self._recognition_model: Any | None = None

    @property
    def name(self) -> str:
        return "arcface_insightface"

    def is_loaded(self) -> bool:
        return self._recognition_model is not None

    @classmethod
    def is_shared_loaded(cls) -> bool:
        with cls._shared_lock:
            return len(cls._shared_models) > 0

    def load(self) -> None:
        if self._recognition_model is not None:
            return

        model_path = self._resolve_recognition_model_path()
        if not model_path.exists():
            raise FileNotFoundError(
                f"Recognition model not found at: {model_path}. "
                "Make sure the buffalo_l model pack has been downloaded."
            )

        resolved_use_gpu = self._resolve_use_gpu()
        cache_key = self._build_cache_key(model_path=model_path, resolved_use_gpu=resolved_use_gpu)

        with self._shared_lock:
            cached_model = self._shared_models.get(cache_key)
            if cached_model is not None:
                self._recognition_model = cached_model

                logger.debug(
                    "Reusing shared ArcFace recognition model",
                    extra={
                        "model_name": self._model_name,
                        "model_path": str(model_path),
                        "resolved_use_gpu": resolved_use_gpu,
                    },
                )
                return

            ctx_id = 0 if resolved_use_gpu else -1

            logger.info(
                "Loading ArcFace recognition model",
                extra={
                    "model_name": self._model_name,
                    "model_path": str(model_path),
                    "requested_use_gpu": self._use_gpu,
                    "resolved_use_gpu": resolved_use_gpu,
                    "available_providers": ort.get_available_providers(),
                },
            )

            model = insightface.model_zoo.get_model(str(model_path))
            if model is None:
                raise RuntimeError(f"Failed to load recognition model from: {model_path}")

            model.prepare(ctx_id=ctx_id)

            self._shared_models[cache_key] = model
            self._recognition_model = model

            logger.info(
                "ArcFace recognition model loaded successfully",
                extra={
                    "ctx_id": ctx_id,
                    "embedder_name": self.name,
                    "resolved_use_gpu": resolved_use_gpu,
                },
            )

    def embed(self, aligned_face: AlignedFace) -> FaceEmbedding:
        self._validate_aligned_face(aligned_face)

        if self._recognition_model is None:
            self.load()

        assert self._recognition_model is not None

        normalized_crop = self._prepare_input(aligned_face.image)

        try:
            embedding = self._recognition_model.get_feat(normalized_crop).flatten()
        except Exception as exc:
            logger.exception("ArcFace embedding inference failed")
            raise RuntimeError("ArcFace embedding inference failed.") from exc

        embedding = self._l2_normalize(embedding.astype(np.float32))

        return FaceEmbedding(
            vector=embedding,
            model_name=self.name,
            dimension=int(embedding.shape[0]),
            source_aligned_face=aligned_face,
        )

    def _resolve_recognition_model_path(self) -> Path:
        return (
            Path.home()
            / ".insightface"
            / "models"
            / self._model_name
            / "w600k_r50.onnx"
        )

    def _resolve_use_gpu(self) -> bool:
        if self._resolved_use_gpu is not None:
            return self._resolved_use_gpu

        available_providers = ort.get_available_providers()
        cuda_available = "CUDAExecutionProvider" in available_providers

        if self._use_gpu and not cuda_available:
            logger.warning(
                "CUDA requested for ArcFace embedder but not available; falling back to CPU",
                extra={"available_providers": available_providers},
            )

        self._resolved_use_gpu = self._use_gpu and cuda_available
        return self._resolved_use_gpu

    def _build_cache_key(
        self,
        model_path: Path,
        resolved_use_gpu: bool,
    ) -> tuple[Any, ...]:
        return (
            self._model_name,
            str(model_path),
            resolved_use_gpu,
        )

    def _prepare_input(self, image: np.ndarray) -> np.ndarray:
        if image.shape[:2] != (112, 112):
            image = cv2.resize(image, (112, 112), interpolation=cv2.INTER_LINEAR)
        return image

    def _validate_aligned_face(self, aligned_face: AlignedFace) -> None:
        image = aligned_face.image

        if not isinstance(image, np.ndarray):
            raise TypeError("Aligned face image must be a numpy.ndarray.")
        if image.ndim != 3:
            raise ValueError("Aligned face image must have shape (H, W, C).")
        if image.shape[2] != 3:
            raise ValueError("Aligned face image must have exactly 3 channels.")
        if image.dtype != np.uint8:
            raise ValueError("Aligned face image dtype must be uint8.")
        if image.size == 0:
            raise ValueError("Aligned face image is empty.")

    def _l2_normalize(self, vector: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            raise ValueError("Cannot normalize zero embedding vector.")
        return vector / norm