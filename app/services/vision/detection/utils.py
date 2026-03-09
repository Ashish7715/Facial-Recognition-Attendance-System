from __future__ import annotations

from app.services.vision.detection.schemas import FaceDetection


def sort_detections_by_area_desc(detections: list[FaceDetection]) -> list[FaceDetection]:
    return sorted(detections, key=lambda d: d.area, reverse=True)


def filter_by_min_face_size(
    detections: list[FaceDetection],
    min_face_size: int,
) -> list[FaceDetection]:
    return [d for d in detections if d.face_size >= float(min_face_size)]


def require_exactly_one_face(detections: list[FaceDetection]) -> FaceDetection:
    if len(detections) == 0:
        raise ValueError("No face detected.")
    if len(detections) > 1:
        raise ValueError("Multiple faces detected; exactly one face is required.")
    return detections[0]


def require_landmarks(detection: FaceDetection) -> FaceDetection:
    if detection.landmarks is None:
        raise ValueError("Detected face does not contain landmarks.")
    return detection