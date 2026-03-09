from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.models.entities import LivenessStatus, RecognitionLog


class RecognitionLogRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, recognition_log: RecognitionLog) -> RecognitionLog:
        self.db.add(recognition_log)
        self.db.flush()
        self.db.refresh(recognition_log)
        return recognition_log

    def update_liveness_fields(
        self,
        recognition_log_id: UUID,
        liveness_status: LivenessStatus,
        liveness_score: float | None,
        liveness_method: str | None,
    ) -> RecognitionLog:
        recognition_log = self.db.get(RecognitionLog, recognition_log_id)
        if recognition_log is None:
            raise ValueError(f"RecognitionLog not found: {recognition_log_id}")

        recognition_log.liveness_status = liveness_status
        recognition_log.liveness_score = liveness_score
        recognition_log.liveness_method = liveness_method

        self.db.add(recognition_log)
        self.db.commit()
        self.db.refresh(recognition_log)
        return recognition_log

    def update_latency_ms(
        self,
        recognition_log_id: UUID,
        latency_ms: int,
    ) -> RecognitionLog:
        recognition_log = self.db.get(RecognitionLog, recognition_log_id)
        if recognition_log is None:
            raise ValueError(f"RecognitionLog not found: {recognition_log_id}")

        recognition_log.latency_ms = latency_ms

        self.db.add(recognition_log)
        self.db.commit()
        self.db.refresh(recognition_log)
        return recognition_log