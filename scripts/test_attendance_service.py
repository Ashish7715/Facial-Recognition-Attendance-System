from __future__ import annotations

import sys
from uuid import UUID

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.db.session import SessionLocal
from app.services.attendance_service import AttendanceService


def main(user_id: str) -> None:
    db = SessionLocal()
    try:
        service = AttendanceService(db)

        first = service.mark_attendance(user_id=UUID(user_id))
        print("\nFirst attendance attempt")
        print(first)

        second = service.mark_attendance(user_id=UUID(user_id))
        print("\nSecond attendance attempt")
        print(second)
    finally:
        db.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/test_attendance_service.py <user_id>")

    main(sys.argv[1])