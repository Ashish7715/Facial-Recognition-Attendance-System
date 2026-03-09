from __future__ import annotations

import numpy as np

from app.services.vision.embedding.schemas import FaceEmbedding
from app.services.vision.recognition.schemas import EnrolledEmbedding
from app.services.vision.recognition.service import RecognitionService
from app.services.vision.recognition.faiss_index_service import FaissIndexService


def make_unit(vec):
    arr = np.array(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm == 0:
        raise ValueError("Zero vector not allowed.")
    return arr / norm


def main() -> None:
    enrolled = [
        EnrolledEmbedding(
            user_id="u1",
            embedding=make_unit([1.0, 0.0, 0.0]),
            source_label="p1",
        ),
        EnrolledEmbedding(
            user_id="u2",
            embedding=make_unit([0.0, 1.0, 0.0]),
            source_label="p2",
        ),
        EnrolledEmbedding(
            user_id="u3",
            embedding=make_unit([0.0, 0.0, 1.0]),
            source_label="p3",
        ),
    ]

    query_vector = make_unit([0.98, 0.02, 0.0])

    # IMPORTANT: match your existing FaceEmbedding schema
    query = FaceEmbedding(
        vector=query_vector,
        dimension=len(query_vector),
        model_name="test-model",
        source_aligned_face=None,   # safe placeholder for test
    )

    faiss_service = FaissIndexService(enabled=True, min_profiles=1)

    faiss_result = faiss_service.search(
        query.vector,
        enrolled,
        top_k=2,
    )

    matcher = RecognitionService(threshold=0.5)

    decision_with_faiss = matcher.recognize(
        query,
        faiss_result.candidates,
        top_k=5,
    )

    decision_without_faiss = matcher.recognize(
        query,
        enrolled,
        top_k=5,
    )

    print("with_faiss:", decision_with_faiss)
    print("without_faiss:", decision_without_faiss)

    assert decision_with_faiss.matched == decision_without_faiss.matched
    assert decision_with_faiss.user_id == decision_without_faiss.user_id
    assert decision_with_faiss.similarity is not None
    assert decision_without_faiss.similarity is not None
    assert abs(decision_with_faiss.similarity - decision_without_faiss.similarity) < 1e-6

    print("FAISS fallback compatibility test passed.")


if __name__ == "__main__":
    main()