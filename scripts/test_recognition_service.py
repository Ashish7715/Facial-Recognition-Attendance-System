from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.services.vision.recognition.schemas import EnrolledEmbedding
from app.services.vision.recognition.service import RecognitionService


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError("Cannot normalize zero vector.")
    return (vector / norm).astype(np.float32)


def main(query_embedding_path: str) -> None:
    embedding_file = Path(query_embedding_path)
    if not embedding_file.exists():
        raise FileNotFoundError(f"Embedding file does not exist: {embedding_file}")

    query_embedding = np.load(embedding_file).astype(np.float32)

    # Simulate multiple enrollment samples per user
    user_001_variant = l2_normalize(query_embedding + np.random.normal(0, 0.01, query_embedding.shape).astype(np.float32))
    user_002_variant_a = l2_normalize(np.random.normal(size=query_embedding.shape).astype(np.float32))
    user_002_variant_b = l2_normalize(np.random.normal(size=query_embedding.shape).astype(np.float32))
    user_003_variant = l2_normalize(np.random.normal(size=query_embedding.shape).astype(np.float32))

    enrolled_embeddings = [
        EnrolledEmbedding(
            user_id="user_001",
            embedding=query_embedding.copy(),
            source_label="user_001_sample_01",
        ),
        EnrolledEmbedding(
            user_id="user_001",
            embedding=user_001_variant,
            source_label="user_001_sample_02",
        ),
        EnrolledEmbedding(
            user_id="user_002",
            embedding=user_002_variant_a,
            source_label="user_002_sample_01",
        ),
        EnrolledEmbedding(
            user_id="user_002",
            embedding=user_002_variant_b,
            source_label="user_002_sample_02",
        ),
        EnrolledEmbedding(
            user_id="user_003",
            embedding=user_003_variant,
            source_label="user_003_sample_01",
        ),
    ]

    service = RecognitionService(threshold=0.65)
    decision = service.recognize(query_embedding, enrolled_embeddings, top_k=3)

    print("\nRecognition result")
    print(f"Matched: {decision.matched}")
    print(f"User ID: {decision.user_id}")
    print(f"Similarity: {decision.similarity}")
    print(f"Threshold: {decision.threshold}")

    print("\nRanked user candidates:")
    for idx, candidate in enumerate(decision.ranked_candidates, start=1):
        print(
            f"{idx}. user_id={candidate.user_id}, "
            f"best_similarity={candidate.best_similarity:.6f}, "
            f"matched_embedding_label={candidate.matched_embedding_label}"
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/test_recognition_service.py <query_embedding.npy>")

    main(sys.argv[1])