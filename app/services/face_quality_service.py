from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class FaceQualityResult:
    checked: bool
    passed: bool
    status: str
    blur_score: float | None
    brightness_score: float | None
    message: str


class FaceQualityService:
    """
    Request-time face quality validator.

    Stage 3 baseline checks:
    - blur
    - brightness

    This service evaluates the uploaded image as a lightweight quality gate
    before attendance is allowed.
    """

    MIN_BLUR_SCORE = 80.0
    MIN_BRIGHTNESS = 50.0
    MAX_BRIGHTNESS = 205.0

    def evaluate_from_bytes(self, image_bytes: bytes) -> FaceQualityResult:
        image = self._decode_image(image_bytes)
        return self.evaluate_image(image)

    def evaluate_image(self, image: np.ndarray) -> FaceQualityResult:
        if image is None or image.size == 0:
            raise ValueError("Invalid image provided for quality evaluation.")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness_score = float(np.mean(gray))

        if blur_score < self.MIN_BLUR_SCORE:
            return FaceQualityResult(
                checked=True,
                passed=False,
                status="too_blurry",
                blur_score=round(blur_score, 4),
                brightness_score=round(brightness_score, 4),
                message="Image rejected because it is too blurry.",
            )

        if brightness_score < self.MIN_BRIGHTNESS:
            return FaceQualityResult(
                checked=True,
                passed=False,
                status="too_dark",
                blur_score=round(blur_score, 4),
                brightness_score=round(brightness_score, 4),
                message="Image rejected because it is too dark.",
            )

        if brightness_score > self.MAX_BRIGHTNESS:
            return FaceQualityResult(
                checked=True,
                passed=False,
                status="too_bright",
                blur_score=round(blur_score, 4),
                brightness_score=round(brightness_score, 4),
                message="Image rejected because it is too bright.",
            )

        return FaceQualityResult(
            checked=True,
            passed=True,
            status="passed",
            blur_score=round(blur_score, 4),
            brightness_score=round(brightness_score, 4),
            message="Image quality checks passed.",
        )

    @staticmethod
    def _decode_image(image_bytes: bytes) -> np.ndarray:
        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to decode image bytes for quality evaluation.")
        return image