from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.services.vision.alignment.schemas import AlignedFace
from app.services.vision.detection.schemas import FaceDetection


class FaceAligner(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def align(self, image: np.ndarray, detection: FaceDetection) -> AlignedFace:
        raise NotImplementedError