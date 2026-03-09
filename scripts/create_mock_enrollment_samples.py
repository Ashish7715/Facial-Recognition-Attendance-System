from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError("Cannot normalize zero vector.")
    return (vector / norm).astype(np.float32)


def make_user_variants(
    base_vector: np.ndarray,
    num_samples: int,
    noise_std: float,
) -> list[np.ndarray]:
    samples: list[np.ndarray] = []
    for _ in range(num_samples):
        noise = np.random.normal(0, noise_std, base_vector.shape).astype(np.float32)
        vec = l2_normalize(base_vector + noise)
        samples.append(vec)
    return samples


def main(source_embedding_path: str) -> None:
    source_file = Path(source_embedding_path)
    if not source_file.exists():
        raise FileNotFoundError(f"Source embedding not found: {source_file}")

    seed_embedding = np.load(source_file).astype(np.float32)
    seed_embedding = l2_normalize(seed_embedding)

    out_dir = PROJECT_ROOT / "enrollment_samples"

    # Clean target structure
    for user_dir in out_dir.glob("*"):
        if user_dir.is_dir():
            for file in user_dir.glob("*.npy"):
                file.unlink()

    # Create user prototype vectors
    # user_001 uses your real embedding as prototype
    user_prototypes = {
        "user_001": seed_embedding,
        "user_002": l2_normalize(np.random.normal(size=seed_embedding.shape).astype(np.float32)),
        "user_003": l2_normalize(np.random.normal(size=seed_embedding.shape).astype(np.float32)),
    }

    for user_id, prototype in user_prototypes.items():
        user_dir = out_dir / user_id
        user_dir.mkdir(parents=True, exist_ok=True)

        samples = make_user_variants(
            base_vector=prototype,
            num_samples=3,
            noise_std=0.01,
        )

        for idx, vec in enumerate(samples, start=1):
            np.save(user_dir / f"emb_{idx:02d}.npy", vec)

    print(f"Corrected mock enrollment samples created at: {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/create_mock_enrollment_samples.py <source_embedding.npy>")

    main(sys.argv[1])