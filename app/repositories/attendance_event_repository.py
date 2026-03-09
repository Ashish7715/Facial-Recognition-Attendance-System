from __future__ import annotations

from datetime import datetime
from typing import Optional
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import AttendanceEvent, AttendanceEventStatus


class AttendanceEventRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, attendance_event: AttendanceEvent) -> AttendanceEvent:
        self.db.add(attendance_event)
        self.db.flush()
        self.db.refresh(attendance_event)
        return attendance_event

    def get_latest_accepted_for_user(self, user_id: UUID) -> Optional[AttendanceEvent]:
        stmt = (
            select(AttendanceEvent)
            .where(
                AttendanceEvent.user_id == user_id,
                AttendanceEvent.status == AttendanceEventStatus.ACCEPTED,
            )
            .order_by(AttendanceEvent.timestamp_utc.desc())
        )
        return self.db.execute(stmt).scalars().first()