from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from app.models.entities import FaceProfile


class FaceProfileRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, face_profile: FaceProfile) -> FaceProfile:
        self.db.add(face_profile)
        self.db.commit()
        self.db.refresh(face_profile)
        return face_profile

    def list_active_by_user_id(self, user_id: uuid.UUID) -> list[FaceProfile]:
        return (
            self.db.query(FaceProfile)
            .filter(
                FaceProfile.user_id == user_id,
                FaceProfile.is_active.is_(True),
            )
            .order_by(FaceProfile.created_at.desc())
            .all()
        )

    def count_active_by_user_id(self, user_id: uuid.UUID) -> int:
        return (
            self.db.query(FaceProfile)
            .filter(
                FaceProfile.user_id == user_id,
                FaceProfile.is_active.is_(True),
            )
            .count()
        )

    def list_all_active(self) -> list[FaceProfile]:
        return (
            self.db.query(FaceProfile)
            .filter(FaceProfile.is_active.is_(True))
            .order_by(FaceProfile.created_at.desc())
            .all()
        )