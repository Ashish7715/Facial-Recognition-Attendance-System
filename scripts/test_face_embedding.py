from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.services.vision.alignment.landmark_aligner import LandmarkFaceAligner
from app.services.vision.detection.insightface_detector import InsightFaceDetector
from app.services.vision.detection.utils import require_exactly_one_face, require_landmarks
from app.services.vision.embedding.arcface_embedder import ArcFaceEmbedder


def main(image_path: str) -> None:
    image_file = Path(image_path)
    if not image_file.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_file}")

    image = cv2.imread(str(image_file))
    if image is None:
        raise FileNotFoundError(f"OpenCV could not read image: {image_file}")

    detector = InsightFaceDetector()
    aligner = LandmarkFaceAligner(output_size=(112, 112))
    embedder = ArcFaceEmbedder(use_gpu=False)

    detections = detector.detect(image)
    detection = require_exactly_one_face(detections)
    detection = require_landmarks(detection)

    aligned_face = aligner.align(image, detection)
    embedding = embedder.embed(aligned_face)

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "face_embedding.npy", embedding.vector)

    print("\nEmbedding successful")
    print(f"Saved embedding to: {output_dir / 'face_embedding.npy'}")
    print(f"Embedding dimension: {embedding.dimension}")
    print(f"L2 norm: {embedding.l2_norm:.6f}")
    print(f"First 10 values: {embedding.vector[:10]}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/test_face_embedding.py <path_to_image>")

    main(sys.argv[1])