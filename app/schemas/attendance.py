from datetime import date, datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel

from app.models.entities import (
    AttendanceDecisionSource,
    AttendanceEventStatus,
    AttendanceEventType,
)


class AttendanceEventRead(BaseModel):
    id: UUID
    user_id: UUID
    recognition_log_id: Optional[UUID] = None
    device_id: Optional[UUID] = None
    event_type: AttendanceEventType
    attendance_date: date
    timestamp_utc: datetime
    decision_source: AttendanceDecisionSource
    status: AttendanceEventStatus
    created_at: datetime