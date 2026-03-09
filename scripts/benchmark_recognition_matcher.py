from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.services.vision.embedding.schemas import FaceEmbedding
from app.services.vision.recognition.faiss_index_service import FaissIndexService
from app.services.vision.recognition.schemas import EnrolledEmbedding
from app.services.vision.recognition.service import RecognitionService


def make_unit_vector(dim: int, rng: np.random.Generator) -> np.ndarray:
    vec = rng.normal(size=dim).astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm == 0:
        raise ValueError("Generated zero vector.")
    return vec / norm


def build_enrolled_embeddings(
    num_profiles: int,
    dim: int,
    seed: int = 42,
) -> list[EnrolledEmbedding]:
    rng = np.random.default_rng(seed)
    enrolled: list[EnrolledEmbedding] = []

    for i in range(num_profiles):
        enrolled.append(
            EnrolledEmbedding(
                user_id=f"user-{i}",
                embedding=make_unit_vector(dim, rng),
                source_label=f"profile-{i}",
            )
        )

    return enrolled


def build_query_from_profile(
    enrolled: list[EnrolledEmbedding],
    profile_index: int = 0,
) -> FaceEmbedding:
    vector = enrolled[profile_index].embedding.copy()
    return FaceEmbedding(
        vector=vector,
        dimension=len(vector),
        model_name="benchmark-model",
        source_aligned_face=None,
    )


def time_full_scan(
    matcher: RecognitionService,
    query: FaceEmbedding,
    enrolled: list[EnrolledEmbedding],
    runs: int,
) -> tuple[float, str | None]:
    total_ms = 0.0
    last_user_id: str | None = None

    for _ in range(runs):
        started = perf_counter()
        decision = matcher.recognize(query, enrolled, top_k=5)
        total_ms += (perf_counter() - started) * 1000.0
        last_user_id = decision.user_id

    return total_ms / runs, last_user_id


def time_faiss_plus_match(
    faiss_service: FaissIndexService,
    matcher: RecognitionService,
    query: FaceEmbedding,
    enrolled: list[EnrolledEmbedding],
    faiss_top_k: int,
    runs: int,
) -> tuple[float, float, str | None, bool]:
    retrieval_total_ms = 0.0
    matching_total_ms = 0.0
    last_user_id: str | None = None
    last_used_faiss = False

    faiss_service.search(query.vector, enrolled, top_k=faiss_top_k)

    for _ in range(runs):
        retrieval_started = perf_counter()
        faiss_result = faiss_service.search(query.vector, enrolled, top_k=faiss_top_k)
        retrieval_total_ms += (perf_counter() - retrieval_started) * 1000.0

        matching_started = perf_counter()
        decision = matcher.recognize(query, faiss_result.candidates, top_k=5)
        matching_total_ms += (perf_counter() - matching_started) * 1000.0

        last_user_id = decision.user_id
        last_used_faiss = faiss_result.used_faiss

    return (
        retrieval_total_ms / runs,
        matching_total_ms / runs,
        last_user_id,
        last_used_faiss,
    )


def main() -> None:
    dim = 512
    matcher_runs = 100
    faiss_top_k = 50
    profile_sizes = [10, 32, 100, 1000, 5000]

    matcher = RecognitionService(threshold=0.65)

    print("=" * 130)
    print("MATCHER BENCHMARK: FULL SCAN VS FAISS SHORTLIST")
    print("=" * 130)
    print(
        f"{'profiles':>10} | {'faiss_used':>10} | {'full_scan_ms':>14} | "
        f"{'faiss_retr_ms':>14} | {'faiss_match_ms':>14} | {'same_user':>10}"
    )
    print("-" * 130)

    for num_profiles in profile_sizes:
        enrolled = build_enrolled_embeddings(num_profiles=num_profiles, dim=dim, seed=100 + num_profiles)
        query = build_query_from_profile(enrolled, profile_index=0)

        full_scan_ms, full_user_id = time_full_scan(
            matcher=matcher,
            query=query,
            enrolled=enrolled,
            runs=matcher_runs,
        )

        faiss_service = FaissIndexService(enabled=True, min_profiles=32)
        faiss_retr_ms, faiss_match_ms, faiss_user_id, used_faiss = time_faiss_plus_match(
            faiss_service=faiss_service,
            matcher=matcher,
            query=query,
            enrolled=enrolled,
            faiss_top_k=faiss_top_k,
            runs=matcher_runs,
        )

        same_user = full_user_id == faiss_user_id

        print(
            f"{num_profiles:>10} | "
            f"{str(used_faiss):>10} | "
            f"{full_scan_ms:>14.3f} | "
            f"{faiss_retr_ms:>14.3f} | "
            f"{faiss_match_ms:>14.3f} | "
            f"{str(same_user):>10}"
        )

    print("-" * 130)
    print("Notes:")
    print(" - full_scan_ms is matcher cost over the entire enrolled list")
    print(" - faiss_retr_ms is shortlist retrieval cost only")
    print(" - faiss_match_ms is matcher cost over the shortlist only")
    print(" - same_user=True confirms retrieval did not change the winning identity")


if __name__ == "__main__":
    main()