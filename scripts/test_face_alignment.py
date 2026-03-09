from __future__ import annotations

from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.services.vision.detection.insightface_detector import InsightFaceDetector
from app.services.vision.detection.utils import require_exactly_one_face, require_landmarks
from app.services.vision.alignment.landmark_aligner import LandmarkFaceAligner


def main(image_path: str) -> None:
    image_file = Path(image_path)
    if not image_file.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_file}")

    image = cv2.imread(str(image_file))
    if image is None:
        raise FileNotFoundError(f"OpenCV could not read image: {image_file}")

    detector = InsightFaceDetector()

    aligner = LandmarkFaceAligner(output_size=(112, 112))

    detections = detector.detect(image)
    detection = require_exactly_one_face(detections)
    detection = require_landmarks(detection)

    aligned_face = aligner.align(image, detection)

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "aligned_face.jpg"
    success = cv2.imwrite(str(output_path), aligned_face.image)
    if not success:
        raise RuntimeError(f"Failed to save aligned image to: {output_path}")

    print("\nAlignment successful")
    print(f"Saved aligned face to: {output_path}")
    print(f"Output size: {aligned_face.output_size}")
    print(f"Transform matrix:\n{aligned_face.transform_matrix}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/test_face_alignment.py <path_to_image>")

    main(sys.argv[1])