from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import (
    AttendanceDecisionSource,
    AttendanceEvent,
    AttendanceEventStatus,
    AttendanceEventType,
)
from app.repositories.attendance_event_repository import AttendanceEventRepository


@dataclass(frozen=True, slots=True)
class AttendanceDecisionResult:
    attendance_event_id: UUID
    user_id: UUID
    accepted: bool
    status: str
    event_type: str
    attendance_date: str
    timestamp_utc: str
    cooldown_minutes: int
    message: str


class AttendanceService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.repository = AttendanceEventRepository(db)
        self.settings = get_settings()

    def mark_attendance(
        self,
        user_id: UUID,
        recognition_log_id: UUID | None = None,
        device_id: UUID | None = None,
        event_type: AttendanceEventType = AttendanceEventType.CHECK_IN,
    ) -> AttendanceDecisionResult:
        now = datetime.now(timezone.utc)
        cooldown_minutes = self.settings.attendance_cooldown_minutes

        latest_event = self.repository.get_latest_accepted_for_user(user_id)
        cutoff = now - timedelta(minutes=cooldown_minutes)

        if latest_event is not None and latest_event.timestamp_utc >= cutoff:
            blocked_event = AttendanceEvent(
                user_id=user_id,
                recognition_log_id=recognition_log_id,
                device_id=device_id,
                event_type=event_type,
                attendance_date=now.date(),
                timestamp_utc=now,
                decision_source=AttendanceDecisionSource.FACE_AUTO,
                status=AttendanceEventStatus.DUPLICATE_BLOCKED,
            )
            persisted = self.repository.create(blocked_event)
            self.db.commit()

            return AttendanceDecisionResult(
                attendance_event_id=persisted.id,
                user_id=user_id,
                accepted=False,
                status=AttendanceEventStatus.DUPLICATE_BLOCKED.value,
                event_type=event_type.value,
                attendance_date=str(persisted.attendance_date),
                timestamp_utc=persisted.timestamp_utc.isoformat(),
                cooldown_minutes=cooldown_minutes,
                message="Attendance blocked due to cooldown window.",
            )

        accepted_event = AttendanceEvent(
            user_id=user_id,
            recognition_log_id=recognition_log_id,
            device_id=device_id,
            event_type=event_type,
            attendance_date=now.date(),
            timestamp_utc=now,
            decision_source=AttendanceDecisionSource.FACE_AUTO,
            status=AttendanceEventStatus.ACCEPTED,
        )
        persisted = self.repository.create(accepted_event)
        self.db.commit()

        return AttendanceDecisionResult(
            attendance_event_id=persisted.id,
            user_id=user_id,
            accepted=True,
            status=AttendanceEventStatus.ACCEPTED.value,
            event_type=event_type.value,
            attendance_date=str(persisted.attendance_date),
            timestamp_utc=persisted.timestamp_utc.isoformat(),
            cooldown_minutes=cooldown_minutes,
            message="Attendance marked successfully.",
        )