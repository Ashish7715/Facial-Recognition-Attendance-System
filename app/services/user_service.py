from __future__ import annotations

from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.entities import AuditActorType, User
from app.repositories.user_repository import UserRepository
from app.schemas.user import UserCreate
from app.services.audit_service import AuditService


class UserConflictError(Exception):
    pass


class UserNotFoundError(Exception):
    pass


class UserService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.user_repository = UserRepository(db)
        self.audit_service = AuditService(db)

    def create_user(self, payload: UserCreate) -> User:
        if payload.email:
            existing_email = self.user_repository.get_by_email(payload.email)
            if existing_email:
                raise UserConflictError("A user with this email already exists.")

        if payload.external_user_code:
            existing_code = self.user_repository.get_by_external_user_code(payload.external_user_code)
            if existing_code:
                raise UserConflictError("A user with this external_user_code already exists.")

        user = User(
            full_name=payload.full_name,
            external_user_code=payload.external_user_code,
            email=payload.email,
            consent_status=payload.consent_status,
            consent_timestamp=payload.consent_timestamp,
        )

        try:
            created_user = self.user_repository.create(user)

            self.audit_service.log_event(
                actor_type=AuditActorType.SYSTEM,
                actor_identifier="system",
                action="create_user",
                target_type="user",
                target_id=str(created_user.id),
                metadata_json={
                    "full_name": created_user.full_name,
                    "email": created_user.email,
                    "external_user_code": created_user.external_user_code,
                    "consent_status": created_user.consent_status.value,
                },
            )

            self.db.commit()
            return created_user

        except IntegrityError as exc:
            self.db.rollback()
            raise UserConflictError("User creation failed due to a uniqueness conflict.") from exc
        except Exception:
            self.db.rollback()
            raise

    def get_user(self, user_id: UUID) -> User:
        user = self.user_repository.get_by_id(user_id)
        if not user:
            raise UserNotFoundError("User not found.")
        return user

    def list_users(
        self,
        status: str | None = None,
        consent_status: str | None = None,
        external_user_code: str | None = None,
    ) -> list[User]:
        return self.user_repository.list_users(
            status=status,
            consent_status=consent_status,
            external_user_code=external_user_code,
        )