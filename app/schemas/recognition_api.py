from typing import Optional

from pydantic import BaseModel, Field


class RecognitionResponse(BaseModel):
    success: bool = Field(..., description="Whether the recognition request completed successfully.")
    matched: bool = Field(..., description="Whether a user match was found above threshold.")
    user_id: str | None = Field(None, description="Matched user ID if recognized.")
    similarity: float | None = Field(None, description="Top similarity score.")
    threshold: float | None = Field(None, description="Threshold used for match decision.")
    result_status: str = Field(..., description="Recognition result status.")
    recognition_log_id: str | None = Field(None, description="Persisted recognition log ID.")
    message: str = Field(..., description="Recognition result message.")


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
    attendance_event_id: Optional[str] = None
    user_id: Optional[str] = None
    accepted: Optional[bool] = None
    status: Optional[str] = None
    event_type: Optional[str] = None
    attendance_date: Optional[str] = None
    timestamp_utc: Optional[str] = None
    cooldown_minutes: Optional[int] = None
    message: str


class RecognizeAndAttendLivenessPayload(BaseModel):
    checked: bool
    passed: Optional[bool] = None
    status: str
    score: Optional[float] = None
    method: Optional[str] = None
    message: str


class RecognizeAndAttendQualityPayload(BaseModel):
    checked: bool
    passed: bool
    status: str
    blur_score: Optional[float] = None
    brightness_score: Optional[float] = None
    message: str


class RecognizeAndAttendTelemetryPayload(BaseModel):
    latency_ms: Optional[int] = None
    device_id: Optional[str] = None
    detector_name: Optional[str] = None
    embedding_model_name: Optional[str] = None
    embedding_model_version: Optional[str] = None
    liveness_method: Optional[str] = None

    # Stage 8: latency breakdown telemetry
    detection_latency_ms: Optional[int] = None
    alignment_latency_ms: Optional[int] = None
    embedding_latency_ms: Optional[int] = None
    retrieval_latency_ms: Optional[int] = None
    matching_latency_ms: Optional[int] = None
    recognition_latency_ms: Optional[int] = None
    liveness_latency_ms: Optional[int] = None
    quality_latency_ms: Optional[int] = None
    attendance_latency_ms: Optional[int] = None


class RecognizeAndAttendResponse(BaseModel):
    success: bool
    recognition: RecognizeAndAttendRecognitionPayload
    liveness: RecognizeAndAttendLivenessPayload
    quality: RecognizeAndAttendQualityPayload
    attendance: RecognizeAndAttendAttendancePayload
    telemetry: RecognizeAndAttendTelemetryPayload
    message: str