from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys

import matplotlib.pyplot as plt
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
        for file in sorted(user_dir.glob("*.npy")):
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


def build_score_sets(data: dict[str, list[np.ndarray]]) -> tuple[list[float], list[float]]:
    genuine_scores: list[float] = []
    impostor_scores: list[float] = []

    for _, embeddings in data.items():
        for a, b in combinations(embeddings, 2):
            genuine_scores.append(float(cosine_similarity(a, b)))

    user_ids = list(data.keys())
    for i in range(len(user_ids)):
        for j in range(i + 1, len(user_ids)):
            for a in data[user_ids[i]]:
                for b in data[user_ids[j]]:
                    impostor_scores.append(float(cosine_similarity(a, b)))

    return genuine_scores, impostor_scores


def compute_rates(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    threshold: float,
) -> tuple[float, float, float, float]:
    tar = float(np.mean(genuine_scores >= threshold)) if genuine_scores.size else 0.0
    frr = float(np.mean(genuine_scores < threshold)) if genuine_scores.size else 0.0
    far = float(np.mean(impostor_scores >= threshold)) if impostor_scores.size else 0.0

    total = genuine_scores.size + impostor_scores.size
    correct = float(np.sum(genuine_scores >= threshold) + np.sum(impostor_scores < threshold))
    accuracy = correct / total if total > 0 else 0.0

    return tar, frr, far, accuracy


def trapezoidal_auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    order = np.argsort(fpr)
    x = fpr[order]
    y = tpr[order]

    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))

    return float(np.trapz(y, x))


def find_best_balance_threshold(
    thresholds: np.ndarray,
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
) -> tuple[float, float, float, float]:
    best_threshold = float(thresholds[0])
    best_tar = 0.0
    best_frr = 1.0
    best_far = 1.0
    best_gap = float("inf")

    for threshold in thresholds:
        tar, frr, far, _ = compute_rates(genuine_scores, impostor_scores, float(threshold))
        gap = abs(frr - far)

        if gap < best_gap:
            best_gap = gap
            best_threshold = float(threshold)
            best_tar = tar
            best_frr = frr
            best_far = far

    return best_threshold, best_tar, best_frr, best_far


def find_low_far_threshold(
    thresholds: np.ndarray,
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    max_far: float = 0.01,
) -> tuple[float | None, float | None, float | None, float | None]:
    best_threshold = None
    best_tar = -1.0
    best_frr = None
    best_far = None

    for threshold in thresholds:
        tar, frr, far, _ = compute_rates(genuine_scores, impostor_scores, float(threshold))
        if far <= max_far and tar > best_tar:
            best_threshold = float(threshold)
            best_tar = tar
            best_frr = frr
            best_far = far

    if best_threshold is None:
        return None, None, None, None

    return best_threshold, best_tar, best_frr, best_far


def find_eer(
    thresholds: np.ndarray,
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
) -> tuple[float, float]:
    best_threshold = float(thresholds[0])
    best_eer = 1.0
    best_gap = float("inf")

    for threshold in thresholds:
        _, frr, far, _ = compute_rates(genuine_scores, impostor_scores, float(threshold))
        gap = abs(frr - far)
        eer = (frr + far) / 2.0

        if gap < best_gap:
            best_gap = gap
            best_threshold = float(threshold)
            best_eer = eer

    return best_threshold, best_eer


def save_distribution_plot(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    output_dir: Path,
) -> None:
    plt.figure(figsize=(10, 6))
    plt.hist(impostor_scores, bins=20, alpha=0.7, label="Impostor scores")
    plt.hist(genuine_scores, bins=20, alpha=0.7, label="Genuine scores")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Frequency")
    plt.title("Genuine vs Impostor Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "score_distribution.png", dpi=200)
    plt.close()


def save_roc_plot(
    thresholds: np.ndarray,
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    output_dir: Path,
) -> tuple[np.ndarray, np.ndarray, float]:
    fpr_list: list[float] = []
    tpr_list: list[float] = []

    for threshold in thresholds:
        tar, _, far, _ = compute_rates(genuine_scores, impostor_scores, float(threshold))
        fpr_list.append(far)
        tpr_list.append(tar)

    fpr = np.array(fpr_list, dtype=np.float32)
    tpr = np.array(tpr_list, dtype=np.float32)
    auc = trapezoidal_auc(fpr, tpr)

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, label=f"ROC (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    plt.xlabel("False Positive Rate (FAR)")
    plt.ylabel("True Positive Rate (TAR)")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=200)
    plt.close()

    return fpr, tpr, auc


def main(base_dir: str) -> None:
    base_path = Path(base_dir)
    output_dir = PROJECT_ROOT / "artifacts" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_embeddings_from_dir(base_path)

    if len(data) < 2:
        raise ValueError("At least two user folders are required.")

    users_with_single_embedding = [user_id for user_id, vecs in data.items() if len(vecs) < 2]
    if users_with_single_embedding:
        print("Warning: these users have fewer than 2 embeddings and will not contribute to genuine pairs:")
        print(", ".join(users_with_single_embedding))

    genuine_scores_list, impostor_scores_list = build_score_sets(data)

    if not genuine_scores_list or not impostor_scores_list:
        raise ValueError("Not enough genuine or impostor pairs to evaluate recognition.")

    summarize(genuine_scores_list, "Genuine scores")
    summarize(impostor_scores_list, "Impostor scores")

    genuine_scores = np.array(genuine_scores_list, dtype=np.float32)
    impostor_scores = np.array(impostor_scores_list, dtype=np.float32)

    min_genuine = float(np.min(genuine_scores))
    max_impostor = float(np.max(impostor_scores))
    naive_threshold = (min_genuine + max_impostor) / 2.0

    print(f"\nMin genuine score: {min_genuine:.6f}")
    print(f"Max impostor score: {max_impostor:.6f}")
    print(f"Naive suggested threshold: {naive_threshold:.6f}")

    if max_impostor >= min_genuine:
        print("Distribution overlap detected: threshold selection requires caution.")
    else:
        print("No direct overlap between min genuine and max impostor in this sample.")

    thresholds = np.arange(-0.20, 1.001, 0.005, dtype=np.float32)

    current_threshold = 0.65
    current_tar, current_frr, current_far, current_accuracy = compute_rates(
        genuine_scores,
        impostor_scores,
        current_threshold,
    )

    print("\nCurrent production threshold evaluation")
    print(f"threshold: {current_threshold:.3f}")
    print(f"TAR:       {current_tar:.6f}")
    print(f"FRR:       {current_frr:.6f}")
    print(f"FAR:       {current_far:.6f}")
    print(f"Accuracy:  {current_accuracy:.6f}")

    best_threshold, best_tar, best_frr, best_far = find_best_balance_threshold(
        thresholds,
        genuine_scores,
        impostor_scores,
    )
    _, _, _, best_accuracy = compute_rates(genuine_scores, impostor_scores, best_threshold)

    print("\nBest balance threshold (closest FRR/FAR)")
    print(f"threshold: {best_threshold:.3f}")
    print(f"TAR:       {best_tar:.6f}")
    print(f"FRR:       {best_frr:.6f}")
    print(f"FAR:       {best_far:.6f}")
    print(f"Accuracy:  {best_accuracy:.6f}")

    low_far_threshold, low_far_tar, low_far_frr, low_far_far = find_low_far_threshold(
        thresholds,
        genuine_scores,
        impostor_scores,
        max_far=0.01,
    )

    print("\nLow-FAR operating point (FAR <= 0.01)")
    if low_far_threshold is None:
        print("No threshold in sweep satisfied FAR <= 0.01")
    else:
        _, _, _, low_far_accuracy = compute_rates(genuine_scores, impostor_scores, low_far_threshold)
        print(f"threshold: {low_far_threshold:.3f}")
        print(f"TAR:       {low_far_tar:.6f}")
        print(f"FRR:       {low_far_frr:.6f}")
        print(f"FAR:       {low_far_far:.6f}")
        print(f"Accuracy:  {low_far_accuracy:.6f}")

    eer_threshold, eer = find_eer(thresholds, genuine_scores, impostor_scores)
    print("\nApproximate Equal Error Rate (EER)")
    print(f"threshold: {eer_threshold:.3f}")
    print(f"EER:       {eer:.6f}")

    _, _, auc = save_roc_plot(thresholds, genuine_scores, impostor_scores, output_dir)
    print(f"\nROC AUC:   {auc:.6f}")

    save_distribution_plot(genuine_scores, impostor_scores, output_dir)

    print("\nArtifacts saved")
    print(output_dir / "roc_curve.png")
    print(output_dir / "score_distribution.png")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/evaluate_face_recognition.py <enrollment_samples_dir>")

    main(sys.argv[1])