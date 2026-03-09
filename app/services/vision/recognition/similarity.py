from __future__ import annotations

import numpy as np

from app.services.vision.recognition.schemas import (
    EnrolledEmbedding,
    RecognitionCandidate,
)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Cosine similarity requires 1D vectors.")
    if a.shape[0] != b.shape[0]:
        raise ValueError("Embedding vectors must have the same dimension.")

    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)

    if a_norm == 0.0 or b_norm == 0.0:
        raise ValueError("Cannot compute cosine similarity for zero vectors.")

    return float(np.dot(a, b) / (a_norm * b_norm))


def rank_candidates(
    query_embedding: np.ndarray,
    enrolled_embeddings: list[EnrolledEmbedding],
) -> list[RecognitionCandidate]:
    candidates: list[RecognitionCandidate] = []

    for enrolled in enrolled_embeddings:
        similarity = cosine_similarity(query_embedding, enrolled.embedding)
        candidates.append(
            RecognitionCandidate(
                user_id=enrolled.user_id,
                similarity=similarity,
                source_label=enrolled.source_label,
            )
        )

    return sorted(candidates, key=lambda x: x.similarity, reverse=True)