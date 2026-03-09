from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.services.vision.detection.schemas import DetectionConfig, FaceDetection


class FaceDetector(ABC):
    def __init__(self, config: DetectionConfig) -> None:
        self.config = config

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        raise NotImplementedError

    @abstractmethod
    def is_loaded(self) -> bool:
        raise NotImplementedError