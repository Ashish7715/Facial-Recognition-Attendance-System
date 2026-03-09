from __future__ import annotations

import numpy as np

from app.core.config import get_settings
from app.services.vision.embedding.schemas import FaceEmbedding
from app.services.vision.recognition.schemas import (
    EnrolledEmbedding,
    RecognitionDecision,
    UserRecognitionCandidate,
)
from app.services.vision.recognition.similarity import rank_candidates


class RecognitionService:
    def __init__(self, threshold: float | None = None) -> None:
        settings = get_settings()
        self._threshold = (
            settings.recognition_cosine_threshold
            if threshold is None
            else threshold
        )

    @property
    def threshold(self) -> float:
        return self._threshold

    def recognize(
        self,
        query_embedding: FaceEmbedding | np.ndarray,
        enrolled_embeddings: list[EnrolledEmbedding],
        top_k: int = 5,
    ) -> RecognitionDecision:
        if len(enrolled_embeddings) == 0:
            return RecognitionDecision(
                matched=False,
                user_id=None,
                similarity=None,
                threshold=self._threshold,
                top_candidate=None,
                ranked_candidates=[],
            )

        query_vector = self._extract_vector(query_embedding)
        embedding_ranked = rank_candidates(query_vector, enrolled_embeddings)
        user_ranked = self._aggregate_by_user(embedding_ranked)
        user_ranked = user_ranked[:top_k]

        top_candidate = user_ranked[0] if user_ranked else None

        if top_candidate is None:
            return RecognitionDecision(
                matched=False,
                user_id=None,
                similarity=None,
                threshold=self._threshold,
                top_candidate=None,
                ranked_candidates=[],
            )

        matched = top_candidate.best_similarity >= self._threshold

        return RecognitionDecision(
            matched=matched,
            user_id=top_candidate.user_id if matched else None,
            similarity=top_candidate.best_similarity,
            threshold=self._threshold,
            top_candidate=top_candidate,
            ranked_candidates=user_ranked,
        )

    def _aggregate_by_user(
        self,
        ranked_embedding_candidates,
    ) -> list[UserRecognitionCandidate]:
        best_by_user: dict[str, UserRecognitionCandidate] = {}

        for candidate in ranked_embedding_candidates:
            existing = best_by_user.get(candidate.user_id)
            if existing is None or candidate.similarity > existing.best_similarity:
                best_by_user[candidate.user_id] = UserRecognitionCandidate(
                    user_id=candidate.user_id,
                    best_similarity=candidate.similarity,
                    matched_embedding_label=candidate.source_label,
                )

        return sorted(
            best_by_user.values(),
            key=lambda c: c.best_similarity,
            reverse=True,
        )

    def _extract_vector(self, query_embedding: FaceEmbedding | np.ndarray) -> np.ndarray:
        vector = query_embedding.vector if isinstance(query_embedding, FaceEmbedding) else query_embedding

        if not isinstance(vector, np.ndarray):
            raise TypeError("Query embedding must be a numpy.ndarray.")
        if vector.ndim != 1:
            raise ValueError("Query embedding must be a 1D vector.")
        if vector.size == 0:
            raise ValueError("Query embedding is empty.")

        return vector.astype(np.float32)