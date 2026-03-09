from __future__ import annotations

import numpy as np

from app.services.vision.recognition.faiss_index_service import FaissIndexService
from app.services.vision.recognition.schemas import EnrolledEmbedding


def make_unit(vec):
    arr = np.array(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm == 0:
        raise ValueError("Zero vector not allowed.")
    return arr / norm


def main() -> None:
    enrolled = [
        EnrolledEmbedding(
            user_id="user-a",
            embedding=make_unit([1.0, 0.0, 0.0]),
            source_label="profile-a",
        ),
        EnrolledEmbedding(
            user_id="user-b",
            embedding=make_unit([0.0, 1.0, 0.0]),
            source_label="profile-b",
        ),
        EnrolledEmbedding(
            user_id="user-c",
            embedding=make_unit([0.0, 0.0, 1.0]),
            source_label="profile-c",
        ),
    ]

    query = make_unit([0.99, 0.01, 0.0])

    service = FaissIndexService(enabled=True, min_profiles=1)
    result = service.search(query, enrolled, top_k=2)

    print("used_faiss:", result.used_faiss)
    print("index_size:", result.index_size)
    print("top_candidates:", [c.user_id for c in result.candidates])

    assert len(result.candidates) >= 1
    assert result.candidates[0].user_id == "user-a"

    print("FAISS index service test passed.")


if __name__ == "__main__":
    main()