from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class EnrolledEmbedding:
    user_id: str
    embedding: np.ndarray
    source_label: str | None = None


@dataclass(frozen=True, slots=True)
class RecognitionCandidate:
    user_id: str
    similarity: float
    source_label: str | None = None


@dataclass(frozen=True, slots=True)
class UserRecognitionCandidate:
    user_id: str
    best_similarity: float
    matched_embedding_label: str | None = None


@dataclass(frozen=True, slots=True)
class RecognitionDecision:
    matched: bool
    user_id: str | None
    similarity: float | None
    threshold: float
    top_candidate: UserRecognitionCandidate | None
    ranked_candidates: list[UserRecognitionCandidate]