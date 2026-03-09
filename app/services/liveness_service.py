from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.models.entities import LivenessStatus


@dataclass(frozen=True, slots=True)
class LivenessCheckResult:
    checked: bool
    passed: bool | None
    status: str
    score: float | None
    method: str
    message: str


class LivenessService:
    """
    Passive single-image liveness hardening.

    This remains heuristic-based, but it is stronger than the Stage 2 baseline.
    It combines:
    - focus / blur
    - brightness balance
    - contrast
    - glare / underexposure penalties
    - edge density heuristics
    - saturation consistency
    - screen / replay suspicion cues

    This is still not a full anti-spoofing model, but it is a better production
    guardrail with minimal latency and no contract changes.
    """

    METHOD_NAME = "passive_single_image_v2"

    def evaluate_from_bytes(self, image_bytes: bytes) -> LivenessCheckResult:
        image = self._decode_image(image_bytes)
        return self.evaluate_image(image)

    def evaluate_image(self, image: np.ndarray) -> LivenessCheckResult:
        if image is None or image.size == 0:
            raise ValueError("Invalid image provided for liveness evaluation.")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness_mean = float(np.mean(gray))
        contrast_std = float(np.std(gray))

        overexposed_ratio = float(np.mean(gray >= 245))
        dark_ratio = float(np.mean(gray <= 15))

        edges = cv2.Canny(gray, 80, 160)
        edge_density = float(np.mean(edges > 0))

        saturation_mean = float(np.mean(hsv[:, :, 1]))
        saturation_std = float(np.std(hsv[:, :, 1]))

        # Heuristic normalization to [0, 1]
        blur_component = min(blur_score / 220.0, 1.0)
        contrast_component = min(contrast_std / 64.0, 1.0)
        brightness_component = 1.0 - min(abs(brightness_mean - 128.0) / 128.0, 1.0)

        # Very low edge density often indicates flat / washed-out / display-like presentation.
        # Extremely high edge density can indicate harsh screen artifacts or noisy print textures.
        if edge_density < 0.03:
            edge_component = edge_density / 0.03
        elif edge_density > 0.22:
            edge_component = max(0.0, 1.0 - ((edge_density - 0.22) / 0.18))
        else:
            edge_component = 1.0

        # Low saturation variation can indicate flat display-like regions.
        saturation_component = min(saturation_std / 45.0, 1.0)

        glare_penalty = min(overexposed_ratio / 0.18, 1.0)
        dark_penalty = min(dark_ratio / 0.25, 1.0)

        # Suspicion bonuses/penalties
        suspicious_screen_pattern = (
            overexposed_ratio > 0.12
            and contrast_std < 35.0
            and saturation_std < 25.0
        )

        suspicious_flat_presentation = (
            blur_score < 60.0
            and edge_density < 0.035
            and contrast_std < 30.0
        )

        suspicion_penalty = 0.0
        if suspicious_screen_pattern:
            suspicion_penalty += 0.12
        if suspicious_flat_presentation:
            suspicion_penalty += 0.12

        score = (
            0.26 * blur_component
            + 0.20 * contrast_component
            + 0.16 * brightness_component
            + 0.14 * edge_component
            + 0.12 * saturation_component
            + 0.12 * (1.0 - max(glare_penalty, dark_penalty))
        )

        score -= suspicion_penalty
        score = max(0.0, min(float(score), 1.0))

        rounded_score = round(score, 4)

        if score < 0.40:
            return LivenessCheckResult(
                checked=True,
                passed=False,
                status=LivenessStatus.FAILED.value,
                score=rounded_score,
                method=self.METHOD_NAME,
                message="Passive liveness hardening flagged this image as suspicious.",
            )

        if score < 0.62:
            return LivenessCheckResult(
                checked=True,
                passed=None,
                status=LivenessStatus.INCONCLUSIVE.value,
                score=rounded_score,
                method=self.METHOD_NAME,
                message="Passive liveness hardening was inconclusive.",
            )

        return LivenessCheckResult(
            checked=True,
            passed=True,
            status=LivenessStatus.PASSED.value,
            score=rounded_score,
            method=self.METHOD_NAME,
            message="Passive liveness hardening passed.",
        )

    @staticmethod
    def _decode_image(image_bytes: bytes) -> np.ndarray:
        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to decode image bytes for liveness evaluation.")
        return image