from __future__ import annotations

from pathlib import Path
import sys
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.db.session import SessionLocal
from app.services.face_enrollment_service import FaceEnrollmentService


def main(user_id: str, image_path: str) -> None:
    image_file = Path(image_path)
    if not image_file.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_file}")

    image_bytes = image_file.read_bytes()

    db = SessionLocal()
    try:
        service = FaceEnrollmentService(db)
        result = service.enroll_user_face_from_bytes(
            user_id=uuid.UUID(user_id),
            image_bytes=image_bytes,
        )

        print("\nDB-backed enrollment successful")
        print(f"user_id: {result.user_id}")
        print(f"face_profile_id: {result.face_profile_id}")
        print(f"detection_confidence: {result.detection_confidence:.6f}")
        print(f"embedding_dimension: {result.embedding_dimension}")
        print(f"active_face_profile_count: {result.active_face_profile_count}")
    finally:
        db.close()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python scripts/test_db_enrollment.py <user_id> <image_path>")

    main(sys.argv[1], sys.argv[2])