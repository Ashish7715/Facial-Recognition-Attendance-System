from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from app.models.entities import AuditActorType, AuditLog
from app.repositories.audit_repository import AuditRepository


class AuditService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.audit_repository = AuditRepository(db)

    def log_event(
        self,
        actor_type: AuditActorType,
        actor_identifier: str,
        action: str,
        target_type: str,
        target_id: Optional[str] = None,
        metadata_json: Optional[dict] = None,
    ) -> AuditLog:
        audit_log = AuditLog(
            actor_type=actor_type,
            actor_identifier=actor_identifier,
            action=action,
            target_type=target_type,
            target_id=target_id,
            metadata_json=metadata_json or {},
        )
        return self.audit_repository.create(audit_log)