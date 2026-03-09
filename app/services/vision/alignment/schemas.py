from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.services.vision.detection.schemas import FaceDetection


@dataclass(frozen=True, slots=True)
class AlignedFace:
    image: np.ndarray
    output_size: tuple[int, int]
    transform_matrix: np.ndarray
    source_detection: FaceDetection