from __future__ import annotations

from app.db.session import SessionLocal
from app.models.entities import FaceProfile


def main() -> None:
    db = SessionLocal()
    try:
        profiles = (
            db.query(FaceProfile)
            .filter(FaceProfile.embedding_vector_pgvector.is_(None))
            .all()
        )

        print(f"Found {len(profiles)} face profiles to backfill.")

        updated = 0
        for profile in profiles:
            if profile.embedding_vector:
                profile.embedding_vector_pgvector = list(profile.embedding_vector)
                db.add(profile)
                updated += 1

        db.commit()
        print(f"Backfilled {updated} face profiles.")
    finally:
        db.close()


if __name__ == "__main__":
    main()