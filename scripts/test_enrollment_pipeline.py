from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.services.vision.enrollment.service import FaceEnrollmentPipeline


def main(image_path: str) -> None:
    image_file = Path(image_path)
    if not image_file.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_file}")

    image = cv2.imread(str(image_file))
    if image is None:
        raise FileNotFoundError(f"OpenCV could not read image: {image_file}")

    pipeline = FaceEnrollmentPipeline()
    artifact = pipeline.enroll_from_image(image)

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "enrollment_embedding.npy", artifact.embedding.vector)
    cv2.imwrite(str(output_dir / "enrollment_aligned_face.jpg"), artifact.aligned_face.image)

    print("\nEnrollment successful")
    print(f"Detection confidence: {artifact.detection.confidence:.6f}")
    print(f"Bounding box: {artifact.detection.bbox}")
    print(f"Embedding dimension: {artifact.embedding.dimension}")
    print(f"Embedding L2 norm: {artifact.embedding.l2_norm:.6f}")
    print(f"Saved aligned face to: {output_dir / 'enrollment_aligned_face.jpg'}")
    print(f"Saved embedding to: {output_dir / 'enrollment_embedding.npy'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/test_enrollment_pipeline.py <image_path>")

    main(sys.argv[1])