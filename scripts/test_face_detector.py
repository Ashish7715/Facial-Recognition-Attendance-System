from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.services.vision.detection.retinaface_detector import build_retinaface_detector


def main(image_path: str) -> None:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

    detector = build_retinaface_detector()
    detections = detector.detect(image)

    payload = []
    for det in detections:
        item = {
            "bbox": {
                "x1": det.bbox.x1,
                "y1": det.bbox.y1,
                "x2": det.bbox.x2,
                "y2": det.bbox.y2,
                "width": det.bbox.width,
                "height": det.bbox.height,
            },
            "confidence": det.confidence,
            "detector_name": det.detector_name,
            "landmarks": None,
        }
        if det.landmarks:
            item["landmarks"] = {
                "left_eye": {"x": det.landmarks.left_eye.x, "y": det.landmarks.left_eye.y},
                "right_eye": {"x": det.landmarks.right_eye.x, "y": det.landmarks.right_eye.y},
                "nose": {"x": det.landmarks.nose.x, "y": det.landmarks.nose.y},
                "mouth_left": {"x": det.landmarks.mouth_left.x, "y": det.landmarks.mouth_left.y},
                "mouth_right": {"x": det.landmarks.mouth_right.x, "y": det.landmarks.mouth_right.y},
            }
        payload.append(item)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/test_face_detector.py <image_path>")
    main(sys.argv[1])