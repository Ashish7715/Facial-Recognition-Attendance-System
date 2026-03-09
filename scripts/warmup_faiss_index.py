from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.repositories.face_profile_repository import FaceProfileRepository
from app.services.vision.recognition.faiss_index_service import FaissIndexService
from app.services.vision.recognition.schemas import EnrolledEmbedding


def get_profile_embedding_vector(profile) -> np.ndarray:
    if profile.embedding_vector_pgvector is not None:
        return np.array(profile.embedding_vector_pgvector, dtype=np.float32)
    return np.array(profile.embedding_vector, dtype=np.float32)


def main() -> None:
    settings = get_settings()
    db = SessionLocal()

    try:
        repository = FaceProfileRepository(db)
        faiss_service = FaissIndexService(
            enabled=settings.recognition_faiss_enabled,
            min_profiles=settings.recognition_faiss_min_profiles,
        )

        profiles = repository.list_all_active()
        enrolled_embeddings = [
            EnrolledEmbedding(
                user_id=str(profile.user_id),
                embedding=get_profile_embedding_vector(profile),
                source_label=str(profile.id),
            )
            for profile in profiles
        ]

        built = faiss_service.build_index(enrolled_embeddings)
        status = faiss_service.get_cache_status()

        print("FAISS warmup complete")
        print("built:", built)
        print("enabled:", status.enabled)
        print("available:", status.available)
        print("cached:", status.cached)
        print("index_size:", status.index_size)
        print("dimension:", status.dimension)
        print("signature_size:", status.signature_size)

    finally:
        db.close()


if __name__ == "__main__":
    main()