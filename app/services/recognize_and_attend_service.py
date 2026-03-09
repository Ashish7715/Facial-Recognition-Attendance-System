from __future__ import annotations

from time import perf_counter
from uuid import UUID

from sqlalchemy.orm import Session

from app.models.entities import LivenessStatus
from app.repositories.recognition_log_repository import RecognitionLogRepository
from app.schemas.recognition_api import (
    RecognizeAndAttendAttendancePayload,
    RecognizeAndAttendLivenessPayload,
    RecognizeAndAttendQualityPayload,
    RecognizeAndAttendRecognitionPayload,
    RecognizeAndAttendResponse,
    RecognizeAndAttendTelemetryPayload,
)
from app.services.attendance_service import AttendanceService
from app.services.face_quality_service import FaceQualityService
from app.services.face_recognition_service import FaceRecognitionService
from app.services.liveness_service import LivenessService


class RecognizeAndAttendService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.recognition_service = FaceRecognitionService(db)
        self.attendance_service = AttendanceService(db)
        self.liveness_service = LivenessService()
        self.quality_service = FaceQualityService()
        self.recognition_log_repository = RecognitionLogRepository(db)

    def execute(
        self,
        image_bytes: bytes,
        device_id: UUID | None = None,
    ) -> RecognizeAndAttendResponse:
        started = perf_counter()

        liveness_latency_ms: int | None = None
        quality_latency_ms: int | None = None
        attendance_latency_ms: int | None = None

        recognition_result = self.recognition_service.recognize_from_bytes(
            image_bytes=image_bytes,
            device_id=device_id,
        )

        recognition_payload = RecognizeAndAttendRecognitionPayload(
            matched=recognition_result.matched,
            user_id=str(recognition_result.user_id) if recognition_result.user_id else None,
            similarity=recognition_result.similarity,
            threshold=recognition_result.threshold,
            result_status=recognition_result.result_status,
            recognition_log_id=str(recognition_result.recognition_log_id),
            message=recognition_result.message,
        )

        def build_telemetry(liveness_method: str | None = None) -> RecognizeAndAttendTelemetryPayload:
            total_latency_ms = int((perf_counter() - started) * 1000)

            self.recognition_log_repository.update_latency_ms(
                recognition_log_id=recognition_result.recognition_log_id,
                latency_ms=total_latency_ms,
            )

            return RecognizeAndAttendTelemetryPayload(
                latency_ms=total_latency_ms,
                device_id=str(device_id) if device_id else None,
                detector_name="InsightFaceDetector",
                embedding_model_name="ArcFace",
                embedding_model_version="v1",
                liveness_method=liveness_method,
                detection_latency_ms=recognition_result.detection_latency_ms,
                alignment_latency_ms=recognition_result.alignment_latency_ms,
                embedding_latency_ms=recognition_result.embedding_latency_ms,
                retrieval_latency_ms=recognition_result.retrieval_latency_ms,
                matching_latency_ms=recognition_result.matching_latency_ms,
                recognition_latency_ms=recognition_result.recognition_latency_ms,
                liveness_latency_ms=liveness_latency_ms,
                quality_latency_ms=quality_latency_ms,
                attendance_latency_ms=attendance_latency_ms,
            )

        if not recognition_result.matched or not recognition_result.user_id:
            self.recognition_log_repository.update_liveness_fields(
                recognition_log_id=recognition_result.recognition_log_id,
                liveness_status=LivenessStatus.NOT_RUN,
                liveness_score=None,
                liveness_method=None,
            )

            liveness_payload = RecognizeAndAttendLivenessPayload(
                checked=False,
                passed=None,
                status=LivenessStatus.NOT_RUN.value,
                score=None,
                method=None,
                message="Liveness check not run because no matched user was identified.",
            )

            quality_payload = RecognizeAndAttendQualityPayload(
                checked=False,
                passed=False,
                status="not_run",
                blur_score=None,
                brightness_score=None,
                message="Quality check not run because no matched user was identified.",
            )

            attendance_payload = RecognizeAndAttendAttendancePayload(
                attempted=False,
                attendance_event_id=None,
                user_id=None,
                accepted=None,
                status="not_attempted",
                event_type=None,
                attendance_date=None,
                timestamp_utc=None,
                cooldown_minutes=None,
                message="Attendance not attempted because face was not recognized.",
            )

            telemetry_payload = build_telemetry()

            return RecognizeAndAttendResponse(
                success=True,
                recognition=recognition_payload,
                liveness=liveness_payload,
                quality=quality_payload,
                attendance=attendance_payload,
                telemetry=telemetry_payload,
                message="Face not recognized. Attendance not recorded.",
            )

        liveness_started = perf_counter()
        liveness_result = self.liveness_service.evaluate_from_bytes(image_bytes)
        liveness_latency_ms = int((perf_counter() - liveness_started) * 1000)

        self.recognition_log_repository.update_liveness_fields(
            recognition_log_id=recognition_result.recognition_log_id,
            liveness_status=LivenessStatus(liveness_result.status),
            liveness_score=liveness_result.score,
            liveness_method=liveness_result.method,
        )

        liveness_payload = RecognizeAndAttendLivenessPayload(
            checked=liveness_result.checked,
            passed=liveness_result.passed,
            status=liveness_result.status,
            score=liveness_result.score,
            method=liveness_result.method,
            message=liveness_result.message,
        )

        if liveness_result.status != LivenessStatus.PASSED.value:
            quality_payload = RecognizeAndAttendQualityPayload(
                checked=False,
                passed=False,
                status="not_run",
                blur_score=None,
                brightness_score=None,
                message="Quality check not run because liveness verification did not pass.",
            )

            attendance_payload = RecognizeAndAttendAttendancePayload(
                attempted=False,
                attendance_event_id=None,
                user_id=str(recognition_result.user_id),
                accepted=None,
                status="blocked_by_liveness",
                event_type=None,
                attendance_date=None,
                timestamp_utc=None,
                cooldown_minutes=None,
                message="Attendance blocked because liveness verification did not pass.",
            )

            telemetry_payload = build_telemetry(liveness_method=liveness_result.method)

            return RecognizeAndAttendResponse(
                success=True,
                recognition=recognition_payload,
                liveness=liveness_payload,
                quality=quality_payload,
                attendance=attendance_payload,
                telemetry=telemetry_payload,
                message="Recognition matched, but attendance was blocked by liveness policy.",
            )

        quality_started = perf_counter()
        quality_result = self.quality_service.evaluate_from_bytes(image_bytes)
        quality_latency_ms = int((perf_counter() - quality_started) * 1000)

        quality_payload = RecognizeAndAttendQualityPayload(
            checked=quality_result.checked,
            passed=quality_result.passed,
            status=quality_result.status,
            blur_score=quality_result.blur_score,
            brightness_score=quality_result.brightness_score,
            message=quality_result.message,
        )

        if not quality_result.passed:
            attendance_payload = RecognizeAndAttendAttendancePayload(
                attempted=False,
                attendance_event_id=None,
                user_id=str(recognition_result.user_id),
                accepted=None,
                status="blocked_by_quality",
                event_type=None,
                attendance_date=None,
                timestamp_utc=None,
                cooldown_minutes=None,
                message="Attendance blocked because image quality validation failed.",
            )

            telemetry_payload = build_telemetry(liveness_method=liveness_result.method)

            return RecognizeAndAttendResponse(
                success=True,
                recognition=recognition_payload,
                liveness=liveness_payload,
                quality=quality_payload,
                attendance=attendance_payload,
                telemetry=telemetry_payload,
                message="Recognition matched, but attendance was blocked by image quality policy.",
            )

        attendance_started = perf_counter()
        attendance_result = self.attendance_service.mark_attendance(
            user_id=recognition_result.user_id,
            recognition_log_id=recognition_result.recognition_log_id,
            device_id=device_id,
        )
        attendance_latency_ms = int((perf_counter() - attendance_started) * 1000)

        attendance_payload = RecognizeAndAttendAttendancePayload(
            attempted=True,
            attendance_event_id=str(attendance_result.attendance_event_id),
            user_id=str(attendance_result.user_id),
            accepted=attendance_result.accepted,
            status=attendance_result.status,
            event_type=attendance_result.event_type,
            attendance_date=attendance_result.attendance_date,
            timestamp_utc=attendance_result.timestamp_utc,
            cooldown_minutes=attendance_result.cooldown_minutes,
            message=attendance_result.message,
        )

        telemetry_payload = build_telemetry(liveness_method=liveness_result.method)

        if attendance_result.accepted:
            final_message = "Recognition matched, liveness cleared, image quality passed, and attendance recorded."
        else:
            final_message = "Recognition matched, liveness cleared, image quality passed, but attendance was blocked by cooldown policy."

        return RecognizeAndAttendResponse(
            success=True,
            recognition=recognition_payload,
            liveness=liveness_payload,
            quality=quality_payload,
            attendance=attendance_payload,
            telemetry=telemetry_payload,
            message=final_message,
        )