from pydantic import BaseModel, Field
from typing import Optional


class AttendanceResponse(BaseModel):
    attendance_event_id: str = Field(..., description="Attendance event ID.")
    user_id: str = Field(..., description="User ID.")
    accepted: bool = Field(..., description="Whether attendance was accepted.")
    status: str = Field(..., description="Attendance event status.")
    event_type: str = Field(..., description="Attendance event type.")
    attendance_date: str = Field(..., description="Attendance date.")
    timestamp_utc: str = Field(..., description="UTC timestamp of the event.")
    cooldown_minutes: int = Field(..., description="Cooldown window used for duplicate blocking.")
    message: str = Field(..., description="Attendance decision message.")
class RecognizeAndAttendRecognitionPayload(BaseModel):
    matched: bool
    user_id: Optional[str] = None
    similarity: Optional[float] = None
    threshold: Optional[float] = None
    result_status: Optional[str] = None
    recognition_log_id: Optional[str] = None
    message: str


class RecognizeAndAttendAttendancePayload(BaseModel):
    attempted: bool
    created: bool
    event_id: Optional[str] = None
    event_type: Optional[str] = None
    status: Optional[str] = None
    decision_source: Optional[str] = None
    message: str


class RecognizeAndAttendResponse(BaseModel):
    success: bool
    recognition: RecognizeAndAttendRecognitionPayload
    attendance: RecognizeAndAttendAttendancePayload
    message: str