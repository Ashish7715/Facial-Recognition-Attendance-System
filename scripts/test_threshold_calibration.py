from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.services.vision.recognition.similarity import cosine_similarity


def load_embeddings_from_dir(base_dir: Path) -> dict[str, list[np.ndarray]]:
    if not base_dir.exists():
        raise FileNotFoundError(f"Directory not found: {base_dir}")

    data: dict[str, list[np.ndarray]] = {}

    for user_dir in base_dir.iterdir():
        if not user_dir.is_dir():
            continue

        vectors: list[np.ndarray] = []
        for file in user_dir.glob("*.npy"):
            vec = np.load(file).astype(np.float32)
            vectors.append(vec)

        if vectors:
            data[user_dir.name] = vectors

    return data


def summarize(scores: list[float], label: str) -> None:
    if not scores:
        print(f"{label}: no scores")
        return

    arr = np.array(scores, dtype=np.float32)
    print(f"\n{label}")
    print(f"count:  {len(arr)}")
    print(f"min:    {arr.min():.6f}")
    print(f"mean:   {arr.mean():.6f}")
    print(f"max:    {arr.max():.6f}")
    print(f"p05:    {np.percentile(arr, 5):.6f}")
    print(f"p50:    {np.percentile(arr, 50):.6f}")
    print(f"p95:    {np.percentile(arr, 95):.6f}")


def compute_rates(
    genuine_scores: list[float],
    impostor_scores: list[float],
    threshold: float,
) -> tuple[float, float, float]:
    genuine = np.array(genuine_scores, dtype=np.float32)
    impostor = np.array(impostor_scores, dtype=np.float32)

    tar = float(np.mean(genuine >= threshold)) if genuine.size else 0.0
    frr = float(np.mean(genuine < threshold)) if genuine.size else 0.0
    far = float(np.mean(impostor >= threshold)) if impostor.size else 0.0

    return tar, frr, far


def choose_best_balance_threshold(
    genuine_scores: list[float],
    impostor_scores: list[float],
) -> tuple[float, float, float, float]:
    best_threshold = 0.65
    best_tar = 0.0
    best_frr = 1.0
    best_far = 1.0
    best_gap = float("inf")

    for threshold in np.arange(0.30, 0.96, 0.01):
        tar, frr, far = compute_rates(genuine_scores, impostor_scores, float(threshold))
        gap = abs(frr - far)

        if gap < best_gap:
            best_gap = gap
            best_threshold = float(threshold)
            best_tar = tar
            best_frr = frr
            best_far = far

    return best_threshold, best_tar, best_frr, best_far


def choose_low_far_threshold(
    genuine_scores: list[float],
    impostor_scores: list[float],
    max_far: float = 0.01,
) -> tuple[float | None, float | None, float | None, float | None]:
    best_threshold = None
    best_tar = None
    best_frr = None
    best_far = None

    for threshold in np.arange(0.30, 0.96, 0.01):
        tar, frr, far = compute_rates(genuine_scores, impostor_scores, float(threshold))
        if far <= max_far:
            best_threshold = float(threshold)
            best_tar = tar
            best_frr = frr
            best_far = far

    return best_threshold, best_tar, best_frr, best_far


def main(base_dir: str) -> None:
    data = load_embeddings_from_dir(Path(base_dir))

    if len(data) < 2:
        raise ValueError("At least two user folders are required for impostor comparisons.")

    genuine_scores: list[float] = []
    impostor_scores: list[float] = []

    users_with_single_embedding = [user_id for user_id, vecs in data.items() if len(vecs) < 2]
    if users_with_single_embedding:
        print("Warning: the following users have fewer than 2 embeddings and will not contribute to genuine pairs:")
        print(", ".join(users_with_single_embedding))

    # same-user comparisons
    for _, embeddings in data.items():
        for a, b in combinations(embeddings, 2):
            genuine_scores.append(cosine_similarity(a, b))

    # cross-user comparisons
    user_ids = list(data.keys())
    for i in range(len(user_ids)):
        for j in range(i + 1, len(user_ids)):
            for a in data[user_ids[i]]:
                for b in data[user_ids[j]]:
                    impostor_scores.append(cosine_similarity(a, b))

    summarize(genuine_scores, "Genuine scores")
    summarize(impostor_scores, "Impostor scores")

    if not genuine_scores or not impostor_scores:
        print("\nNot enough data to estimate thresholds.")
        return

    min_genuine = min(genuine_scores)
    max_impostor = max(impostor_scores)
    naive_threshold = (min_genuine + max_impostor) / 2.0

    print(f"\nMin genuine score: {min_genuine:.6f}")
    print(f"Max impostor score: {max_impostor:.6f}")
    print(f"Naive suggested threshold: {naive_threshold:.6f}")

    if max_impostor >= min_genuine:
        print("Distribution overlap detected: threshold selection requires caution.")
    else:
        print("No direct overlap between min genuine and max impostor in this sample.")

    current_threshold = 0.65
    current_tar, current_frr, current_far = compute_rates(
        genuine_scores=genuine_scores,
        impostor_scores=impostor_scores,
        threshold=current_threshold,
    )

    print("\nCurrent production threshold evaluation")
    print(f"threshold: {current_threshold:.2f}")
    print(f"TAR:       {current_tar:.6f}")
    print(f"FRR:       {current_frr:.6f}")
    print(f"FAR:       {current_far:.6f}")

    best_threshold, best_tar, best_frr, best_far = choose_best_balance_threshold(
        genuine_scores=genuine_scores,
        impostor_scores=impostor_scores,
    )

    print("\nBest balance threshold (closest FRR/FAR)")
    print(f"threshold: {best_threshold:.2f}")
    print(f"TAR:       {best_tar:.6f}")
    print(f"FRR:       {best_frr:.6f}")
    print(f"FAR:       {best_far:.6f}")

    low_far_threshold, low_far_tar, low_far_frr, low_far_far = choose_low_far_threshold(
        genuine_scores=genuine_scores,
        impostor_scores=impostor_scores,
        max_far=0.01,
    )

    print("\nLow-FAR operating point (FAR <= 0.01)")
    if low_far_threshold is None:
        print("No threshold in sweep satisfied FAR <= 0.01")
    else:
        print(f"threshold: {low_far_threshold:.2f}")
        print(f"TAR:       {low_far_tar:.6f}")
        print(f"FRR:       {low_far_frr:.6f}")
        print(f"FAR:       {low_far_far:.6f}")

    print("\nThreshold sweep")
    print("threshold | TAR      | FRR      | FAR")
    print("------------------------------------------")

    for threshold in np.arange(0.30, 0.96, 0.05):
        tar, frr, far = compute_rates(genuine_scores, impostor_scores, float(threshold))
        print(f"{threshold:0.2f}      | {tar:0.6f} | {frr:0.6f} | {far:0.6f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/test_threshold_calibration.py <enrollment_samples_dir>")

    main(sys.argv[1])