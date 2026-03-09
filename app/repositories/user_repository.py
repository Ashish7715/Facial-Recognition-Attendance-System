from __future__ import annotations

from typing import Optional
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import User


class UserRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, user: User) -> User:
        self.db.add(user)
        self.db.flush()
        self.db.refresh(user)
        return user

    def get_by_id(self, user_id: UUID) -> Optional[User]:
        stmt = select(User).where(User.id == user_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_email(self, email: str) -> Optional[User]:
        stmt = select(User).where(User.email == email)
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_external_user_code(self, external_user_code: str) -> Optional[User]:
        stmt = select(User).where(User.external_user_code == external_user_code)
        return self.db.execute(stmt).scalar_one_or_none()

    def list_users(
        self,
        status: Optional[str] = None,
        consent_status: Optional[str] = None,
        external_user_code: Optional[str] = None,
    ) -> list[User]:
        stmt = select(User)

        if status is not None:
            stmt = stmt.where(User.status == status)

        if consent_status is not None:
            stmt = stmt.where(User.consent_status == consent_status)

        if external_user_code is not None:
            stmt = stmt.where(User.external_user_code == external_user_code)

        stmt = stmt.order_by(User.created_at.desc())
        return list(self.db.execute(stmt).scalars().all())