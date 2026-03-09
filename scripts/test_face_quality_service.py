from __future__ import annotations

from pathlib import Path

from app.services.face_quality_service import FaceQualityService

TEST_IMAGE_PATH = Path("test_images/face1.jpg")


def main() -> None:
    if not TEST_IMAGE_PATH.exists():
        raise FileNotFoundError(f"Test image not found: {TEST_IMAGE_PATH}")

    image_bytes = TEST_IMAGE_PATH.read_bytes()
    service = FaceQualityService()
    result = service.evaluate_from_bytes(image_bytes)

    print("checked:", result.checked)
    print("passed:", result.passed)
    print("status:", result.status)
    print("blur_score:", result.blur_score)
    print("brightness_score:", result.brightness_score)
    print("message:", result.message)


if __name__ == "__main__":
    main()