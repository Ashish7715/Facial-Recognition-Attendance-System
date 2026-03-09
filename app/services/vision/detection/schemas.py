from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Point2D:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_int_tuple(self) -> tuple[int, int, int, int]:
        return (
            int(round(self.x1)),
            int(round(self.y1)),
            int(round(self.x2)),
            int(round(self.y2)),
        )


@dataclass(frozen=True, slots=True)
class FaceLandmarks:
    left_eye: Point2D
    right_eye: Point2D
    nose: Point2D
    mouth_left: Point2D
    mouth_right: Point2D


@dataclass(frozen=True, slots=True)
class FaceDetection:
    bbox: BoundingBox
    confidence: float
    detector_name: str
    landmarks: FaceLandmarks | None = None

    @property
    def face_size(self) -> float:
        return min(self.bbox.width, self.bbox.height)

    @property
    def area(self) -> float:
        return self.bbox.area


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    backend: str
    model_path: Path
    use_gpu: bool
    input_size: tuple[int, int]
    confidence_threshold: float
    nms_threshold: float
    max_faces: int
    min_face_size: int