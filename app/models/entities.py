import enum
import uuid
from datetime import date, datetime, timezone
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UserStatus(str, enum.Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    SUSPENDED = "suspended"


class ConsentStatus(str, enum.Enum):
    PENDING = "pending"
    GRANTED = "granted"
    REVOKED = "revoked"


class LivenessStatus(str, enum.Enum):
    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    NOT_RUN = "not_run"


class SampleStatus(str, enum.Enum):
    ACCEPTED = "accepted"
    REVIEWED = "reviewed"
    RETIRED = "retired"


class RecognitionResultStatus(str, enum.Enum):
    MATCHED = "matched"
    UNKNOWN = "unknown"
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    LOW_QUALITY = "low_quality"
    LIVENESS_FAILED = "liveness_failed"
    PIPELINE_ERROR = "pipeline_error"


class AttendanceEventType(str, enum.Enum):
    CHECK_IN = "check_in"
    CHECK_OUT = "check_out"


class AttendanceDecisionSource(str, enum.Enum):
    FACE_AUTO = "face_auto"
    MANUAL_OVERRIDE = "manual_override"


class AttendanceEventStatus(str, enum.Enum):
    ACCEPTED = "accepted"
    DUPLICATE_BLOCKED = "duplicate_blocked"
    REVERSED = "reversed"


class AuditActorType(str, enum.Enum):
    ADMIN = "admin"
    SYSTEM = "system"


class Device(Base):
    __tablename__ = "devices"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    device_name: Mapped[str] = mapped_column(String(255), nullable=False)
    location_label: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    face_profiles: Mapped[list["FaceProfile"]] = relationship(back_populates="capture_device")
    recognition_logs: Mapped[list["RecognitionLog"]] = relationship(back_populates="device")
    attendance_events: Mapped[list["AttendanceEvent"]] = relationship(back_populates="device")


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    external_user_code: Mapped[Optional[str]] = mapped_column(String(100), unique=True, nullable=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True)
    status: Mapped[UserStatus] = mapped_column(
        Enum(UserStatus, name="user_status_enum"),
        default=UserStatus.ACTIVE,
        nullable=False,
    )
    consent_status: Mapped[ConsentStatus] = mapped_column(
        Enum(ConsentStatus, name="consent_status_enum"),
        default=ConsentStatus.PENDING,
        nullable=False,
    )
    consent_timestamp: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    face_profiles: Mapped[list["FaceProfile"]] = relationship(back_populates="user")
    attendance_events: Mapped[list["AttendanceEvent"]] = relationship(back_populates="user")
    recognition_logs: Mapped[list["RecognitionLog"]] = relationship(back_populates="matched_user")


class FaceProfile(Base):
    __tablename__ = "face_profiles"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)

    # Legacy JSON storage retained for backward-compatible migration.
    embedding_vector: Mapped[list[float]] = mapped_column(JSON, nullable=False)

    # New pgvector storage for native vector operations.
    embedding_vector_pgvector: Mapped[Optional[list[float]]] = mapped_column(
        Vector(512),
        nullable=True,
    )

    embedding_model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    embedding_model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    detector_name: Mapped[str] = mapped_column(String(100), nullable=False)
    aligner_name: Mapped[str] = mapped_column(String(100), nullable=False)

    quality_score: Mapped[Optional[float]] = mapped_column(Numeric(6, 4), nullable=True)
    capture_device_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("devices.id"),
        nullable=True,
    )

    face_box_width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    face_box_height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    brightness_score: Mapped[Optional[float]] = mapped_column(Numeric(8, 4), nullable=True)
    blur_score: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)
    pose_yaw_estimate: Mapped[Optional[float]] = mapped_column(Numeric(8, 4), nullable=True)
    pose_pitch_estimate: Mapped[Optional[float]] = mapped_column(Numeric(8, 4), nullable=True)

    liveness_status_at_enroll: Mapped[Optional[LivenessStatus]] = mapped_column(
        Enum(LivenessStatus, name="liveness_status_enum"),
        nullable=True,
    )
    sample_status: Mapped[SampleStatus] = mapped_column(
        Enum(SampleStatus, name="sample_status_enum"),
        default=SampleStatus.ACCEPTED,
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    user: Mapped["User"] = relationship(back_populates="face_profiles")
    capture_device: Mapped[Optional["Device"]] = relationship(back_populates="face_profiles")


class RecognitionLog(Base):
    __tablename__ = "recognition_logs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), unique=True, default=uuid.uuid4)
    matched_user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id"),
        nullable=True,
    )

    top_similarity_score: Mapped[Optional[float]] = mapped_column(Numeric(8, 6), nullable=True)
    second_best_score: Mapped[Optional[float]] = mapped_column(Numeric(8, 6), nullable=True)
    threshold_used: Mapped[Optional[float]] = mapped_column(Numeric(8, 6), nullable=True)

    result_status: Mapped[RecognitionResultStatus] = mapped_column(
        Enum(RecognitionResultStatus, name="recognition_result_status_enum"),
        nullable=False,
    )

    liveness_score: Mapped[Optional[float]] = mapped_column(Numeric(8, 6), nullable=True)
    liveness_method: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    liveness_status: Mapped[LivenessStatus] = mapped_column(
        Enum(LivenessStatus, name="recognition_liveness_status_enum"),
        default=LivenessStatus.NOT_RUN,
        nullable=False,
    )

    detector_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    embedding_model_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    embedding_model_version: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    device_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("devices.id"),
        nullable=True,
    )
    image_retained: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    matched_user: Mapped[Optional["User"]] = relationship(back_populates="recognition_logs")
    device: Mapped[Optional["Device"]] = relationship(back_populates="recognition_logs")
    attendance_events: Mapped[list["AttendanceEvent"]] = relationship(back_populates="recognition_log")


class AttendanceEvent(Base):
    __tablename__ = "attendance_events"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False)
    recognition_log_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("recognition_logs.id"),
        nullable=True,
    )
    device_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("devices.id"),
        nullable=True,
    )

    event_type: Mapped[AttendanceEventType] = mapped_column(
        Enum(AttendanceEventType, name="attendance_event_type_enum"),
        default=AttendanceEventType.CHECK_IN,
        nullable=False,
    )
    attendance_date: Mapped[date] = mapped_column(Date, nullable=False)
    timestamp_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    decision_source: Mapped[AttendanceDecisionSource] = mapped_column(
        Enum(AttendanceDecisionSource, name="attendance_decision_source_enum"),
        default=AttendanceDecisionSource.FACE_AUTO,
        nullable=False,
    )
    status: Mapped[AttendanceEventStatus] = mapped_column(
        Enum(AttendanceEventStatus, name="attendance_event_status_enum"),
        default=AttendanceEventStatus.ACCEPTED,
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    user: Mapped["User"] = relationship(back_populates="attendance_events")
    recognition_log: Mapped[Optional["RecognitionLog"]] = relationship(back_populates="attendance_events")
    device: Mapped[Optional["Device"]] = relationship(back_populates="attendance_events")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    actor_type: Mapped[AuditActorType] = mapped_column(
        Enum(AuditActorType, name="audit_actor_type_enum"),
        nullable=False,
    )
    actor_identifier: Mapped[str] = mapped_column(String(255), nullable=False)
    action: Mapped[str] = mapped_column(String(255), nullable=False)
    target_type: Mapped[str] = mapped_column(String(100), nullable=False)
    target_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    metadata_json: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


Index("ix_face_profiles_user_active", FaceProfile.user_id, FaceProfile.is_active)
Index("ix_recognition_logs_created_at", RecognitionLog.created_at)
Index("ix_recognition_logs_user_created_at", RecognitionLog.matched_user_id, RecognitionLog.created_at)
Index("ix_attendance_events_user_date", AttendanceEvent.user_id, AttendanceEvent.attendance_date)
Index("ix_attendance_events_timestamp", AttendanceEvent.timestamp_utc)
Index("ix_attendance_events_device_date", AttendanceEvent.device_id, AttendanceEvent.attendance_date)
Index("ix_audit_logs_created_at", AuditLog.created_at)
Index("ix_audit_logs_target", AuditLog.target_type, AuditLog.target_id)