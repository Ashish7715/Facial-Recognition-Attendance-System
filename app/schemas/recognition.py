from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel

from app.models.entities import LivenessStatus, RecognitionResultStatus


class RecognitionResultRead(BaseModel):
    id: UUID
    request_id: UUID
    matched_user_id: Optional[UUID] = None
    top_similarity_score: Optional[float] = None
    second_best_score: Optional[float] = None
    threshold_used: Optional[float] = None
    result_status: RecognitionResultStatus
    liveness_status: LivenessStatus
    latency_ms: Optional[int] = None
    created_at: datetime