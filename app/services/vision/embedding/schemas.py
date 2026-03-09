from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.services.vision.alignment.schemas import AlignedFace


@dataclass(frozen=True, slots=True)
class FaceEmbedding:
    vector: np.ndarray
    model_name: str
    dimension: int
    source_aligned_face: AlignedFace

    @property
    def l2_norm(self) -> float:
        return float(np.linalg.norm(self.vector))