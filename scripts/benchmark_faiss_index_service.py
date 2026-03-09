from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.services.vision.recognition.faiss_index_service import FaissIndexService
from app.services.vision.recognition.schemas import EnrolledEmbedding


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


def time_search(
    service: FaissIndexService,
    query: np.ndarray,
    enrolled: list[EnrolledEmbedding],
    top_k: int,
    runs: int,
) -> tuple[float, float, bool, int]:
    cold_started = perf_counter()
    cold_result = service.search(query, enrolled, top_k=top_k)
    cold_ms = (perf_counter() - cold_started) * 1000.0

    warm_total = 0.0
    last_result = cold_result

    for _ in range(runs):
        started = perf_counter()
        last_result = service.search(query, enrolled, top_k=top_k)
        warm_total += (perf_counter() - started) * 1000.0

    avg_warm_ms = warm_total / runs if runs > 0 else 0.0

    return cold_ms, avg_warm_ms, last_result.used_faiss, last_result.index_size


def main() -> None:
    dim = 512
    top_k = 50
    warm_runs = 50
    profile_sizes = [10, 32, 100, 1000, 5000]

    rng = np.random.default_rng(123)
    query = make_unit_vector(dim, rng)

    print("=" * 100)
    print("FAISS INDEX SERVICE BENCHMARK")
    print("=" * 100)
    print(f"{'profiles':>10} | {'faiss_used':>10} | {'index_size':>10} | {'cold_ms':>12} | {'avg_warm_ms':>12}")
    print("-" * 100)

    for num_profiles in profile_sizes:
        enrolled = build_enrolled_embeddings(num_profiles=num_profiles, dim=dim, seed=100 + num_profiles)

        service = FaissIndexService(enabled=True, min_profiles=32)
        cold_ms, avg_warm_ms, used_faiss, index_size = time_search(
            service=service,
            query=query,
            enrolled=enrolled,
            top_k=top_k,
            runs=warm_runs,
        )

        print(
            f"{num_profiles:>10} | "
            f"{str(used_faiss):>10} | "
            f"{index_size:>10} | "
            f"{cold_ms:>12.3f} | "
            f"{avg_warm_ms:>12.3f}"
        )

    print("-" * 100)
    print("Notes:")
    print(" - cold_ms includes index build if cache is empty")
    print(" - avg_warm_ms measures repeated steady-state searches")
    print(" - profiles below min_profiles should show faiss_used=False")


if __name__ == "__main__":
    main()