from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

import numpy as np

from app.services.vision.recognition.schemas import EnrolledEmbedding

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


@dataclass(frozen=True, slots=True)
class FaissSearchResult:
    candidates: list[EnrolledEmbedding]
    used_faiss: bool
    index_size: int


@dataclass(frozen=True, slots=True)
class FaissCacheStatus:
    enabled: bool
    available: bool
    cached: bool
    index_size: int
    dimension: int | None
    signature_size: int


class FaissIndexService:
    """
    Safe FAISS-based candidate retrieval service.

    Responsibilities:
    - Build/search an in-memory FAISS index over enrolled embeddings
    - Keep a lightweight process-local cache
    - Fall back safely when FAISS is unavailable or unsuitable

    Non-responsibilities:
    - Final thresholding
    - User-level aggregation policy
    - Persistence
    """

    _lock = RLock()
    _cached_signature: tuple[str, ...] | None = None
    _cached_index = None
    _cached_embeddings: list[EnrolledEmbedding] = []
    _cached_dim: int | None = None

    def __init__(self, enabled: bool = True, min_profiles: int = 32) -> None:
        self.enabled = enabled
        self.min_profiles = min_profiles

    @property
    def is_available(self) -> bool:
        return self.enabled and faiss is not None

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cached_index = None
            self._cached_embeddings = []
            self._cached_signature = None
            self._cached_dim = None

    def build_index(self, enrolled_embeddings: list[EnrolledEmbedding]) -> bool:
        """
        Proactively builds the FAISS index if the service is enabled and
        the enrolled set is large enough. Returns True if an index is built.
        """
        if not self.is_available:
            self.invalidate_cache()
            return False

        if len(enrolled_embeddings) < self.min_profiles:
            self.invalidate_cache()
            return False

        with self._lock:
            self._rebuild_index(enrolled_embeddings)
            return self._cached_index is not None and len(self._cached_embeddings) > 0

    def get_cache_status(self) -> FaissCacheStatus:
        with self._lock:
            return FaissCacheStatus(
                enabled=self.enabled,
                available=self.is_available,
                cached=self._cached_index is not None,
                index_size=len(self._cached_embeddings),
                dimension=self._cached_dim,
                signature_size=len(self._cached_signature) if self._cached_signature is not None else 0,
            )

    def search(
        self,
        query_vector: np.ndarray,
        enrolled_embeddings: list[EnrolledEmbedding],
        top_k: int,
    ) -> FaissSearchResult:
        """
        Returns a shortlist of EnrolledEmbedding objects.
        Falls back to original list when FAISS should not be used.
        """
        if not self.is_available:
            return FaissSearchResult(
                candidates=enrolled_embeddings,
                used_faiss=False,
                index_size=0,
            )

        if len(enrolled_embeddings) < self.min_profiles:
            return FaissSearchResult(
                candidates=enrolled_embeddings,
                used_faiss=False,
                index_size=len(enrolled_embeddings),
            )

        if len(enrolled_embeddings) == 0:
            return FaissSearchResult(
                candidates=[],
                used_faiss=False,
                index_size=0,
            )

        try:
            query = self._validate_vector(query_vector)
            signature = self._build_signature(enrolled_embeddings)

            with self._lock:
                if (
                    self._cached_index is None
                    or self._cached_signature != signature
                    or self._cached_dim != query.shape[0]
                ):
                    self._rebuild_index(enrolled_embeddings)

                if self._cached_index is None or len(self._cached_embeddings) == 0:
                    return FaissSearchResult(
                        candidates=enrolled_embeddings,
                        used_faiss=False,
                        index_size=0,
                    )

                query_batch = query.reshape(1, -1).astype(np.float32, copy=True)
                faiss.normalize_L2(query_batch)

                search_k = min(top_k, len(self._cached_embeddings))
                _, indices = self._cached_index.search(query_batch, search_k)

                shortlisted: list[EnrolledEmbedding] = []
                seen: set[int] = set()

                for raw_idx in indices[0]:
                    idx = int(raw_idx)
                    if idx < 0:
                        continue
                    if idx in seen:
                        continue
                    if idx >= len(self._cached_embeddings):
                        continue
                    seen.add(idx)
                    shortlisted.append(self._cached_embeddings[idx])

                if not shortlisted:
                    return FaissSearchResult(
                        candidates=enrolled_embeddings,
                        used_faiss=False,
                        index_size=len(self._cached_embeddings),
                    )

                return FaissSearchResult(
                    candidates=shortlisted,
                    used_faiss=True,
                    index_size=len(self._cached_embeddings),
                )

        except Exception:
            return FaissSearchResult(
                candidates=enrolled_embeddings,
                used_faiss=False,
                index_size=len(enrolled_embeddings),
            )

    def _rebuild_index(self, enrolled_embeddings: list[EnrolledEmbedding]) -> None:
        if faiss is None:
            self._cached_index = None
            self._cached_embeddings = []
            self._cached_signature = None
            self._cached_dim = None
            return

        matrix = self._stack_embeddings(enrolled_embeddings)
        if matrix.size == 0:
            self._cached_index = None
            self._cached_embeddings = []
            self._cached_signature = None
            self._cached_dim = None
            return

        dim = matrix.shape[1]
        ids = np.arange(matrix.shape[0], dtype=np.int64)

        faiss.normalize_L2(matrix)

        base_index = faiss.IndexFlatIP(dim)
        index = faiss.IndexIDMap(base_index)
        index.add_with_ids(matrix, ids)

        self._cached_index = index
        self._cached_embeddings = enrolled_embeddings
        self._cached_signature = self._build_signature(enrolled_embeddings)
        self._cached_dim = dim

    def _stack_embeddings(
        self,
        enrolled_embeddings: list[EnrolledEmbedding],
    ) -> np.ndarray:
        rows: list[np.ndarray] = []

        for item in enrolled_embeddings:
            vector = self._validate_vector(item.embedding)
            rows.append(vector)

        if not rows:
            return np.empty((0, 0), dtype=np.float32)

        return np.vstack(rows).astype(np.float32, copy=True)

    def _validate_vector(self, vector: np.ndarray) -> np.ndarray:
        if not isinstance(vector, np.ndarray):
            raise TypeError("Embedding must be a numpy.ndarray.")
        if vector.ndim != 1:
            raise ValueError("Embedding must be a 1D vector.")
        if vector.size == 0:
            raise ValueError("Embedding vector is empty.")
        return vector.astype(np.float32, copy=False)

    def _build_signature(
        self,
        enrolled_embeddings: list[EnrolledEmbedding],
    ) -> tuple[str, ...]:
        """
        Stable-enough cache key without changing repository contracts.
        Uses source labels when present, otherwise user_id.
        """
        keys = [
            item.source_label if item.source_label is not None else item.user_id
            for item in enrolled_embeddings
        ]
        return tuple(sorted(keys))