from __future__ import annotations

from abc import ABC, abstractmethod

from app.services.vision.alignment.schemas import AlignedFace
from app.services.vision.embedding.schemas import FaceEmbedding


class FaceEmbedder(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def embed(self, aligned_face: AlignedFace) -> FaceEmbedding:
        raise NotImplementedError