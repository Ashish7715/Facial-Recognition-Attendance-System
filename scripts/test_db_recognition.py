from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.db.session import SessionLocal
from app.services.face_recognition_service import FaceRecognitionService


def main(image_path: str) -> None:
    image_file = Path(image_path)
    if not image_file.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_file}")

    image_bytes = image_file.read_bytes()

    db = SessionLocal()
    try:
        service = FaceRecognitionService(db)
        result = service.recognize_from_bytes(image_bytes)

        print("\nDB-backed recognition successful")
        print(f"matched: {result.matched}")
        print(f"user_id: {result.user_id}")
        print(f"similarity: {result.similarity}")
        print(f"threshold: {result.threshold}")
        print(f"result_status: {result.result_status}")
        print(f"recognition_log_id: {result.recognition_log_id}")
        print(f"message: {result.message}")
    finally:
        db.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/test_db_recognition.py <image_path>")

    main(sys.argv[1])