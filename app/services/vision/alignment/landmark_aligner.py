from __future__ import annotations

import numpy as np
import cv2

from app.services.vision.alignment.base import FaceAligner
from app.services.vision.alignment.schemas import AlignedFace
from app.services.vision.detection.schemas import FaceDetection


class LandmarkFaceAligner(FaceAligner):
    """
    5-point landmark-based face aligner.

    Produces a normalized face crop suitable for ArcFace-style embedding pipelines.
    """

    def __init__(self, output_size: tuple[int, int] = (112, 112)) -> None:
        self._output_size = output_size

        # Canonical 5-point template for 112x112 aligned face crops.
        # Order:
        # left_eye, right_eye, nose, mouth_left, mouth_right
        self._template = np.array(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        )

        if self._output_size != (112, 112):
            self._template = self._scale_template(
                self._template,
                source_size=(112, 112),
                target_size=self._output_size,
            )

    @property
    def name(self) -> str:
        return "landmark_face_aligner"

    def align(self, image: np.ndarray, detection: FaceDetection) -> AlignedFace:
        self._validate_image(image)

        if detection.landmarks is None:
            raise ValueError("Face detection does not contain landmarks required for alignment.")

        src = np.array(
            [
                [detection.landmarks.left_eye.x, detection.landmarks.left_eye.y],
                [detection.landmarks.right_eye.x, detection.landmarks.right_eye.y],
                [detection.landmarks.nose.x, detection.landmarks.nose.y],
                [detection.landmarks.mouth_left.x, detection.landmarks.mouth_left.y],
                [detection.landmarks.mouth_right.x, detection.landmarks.mouth_right.y],
            ],
            dtype=np.float32,
        )

        matrix, _ = cv2.estimateAffinePartial2D(
            src,
            self._template,
            method=cv2.LMEDS,
        )

        if matrix is None:
            raise RuntimeError("Failed to estimate face alignment transform.")

        aligned = cv2.warpAffine(
            image,
            matrix,
            self._output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        return AlignedFace(
            image=aligned,
            output_size=self._output_size,
            transform_matrix=matrix,
            source_detection=detection,
        )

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

    def _scale_template(
        self,
        template: np.ndarray,
        source_size: tuple[int, int],
        target_size: tuple[int, int],
    ) -> np.ndarray:
        source_w, source_h = source_size
        target_w, target_h = target_size

        scaled = template.copy()
        scaled[:, 0] = scaled[:, 0] * (target_w / source_w)
        scaled[:, 1] = scaled[:, 1] * (target_h / source_h)
        return scaled