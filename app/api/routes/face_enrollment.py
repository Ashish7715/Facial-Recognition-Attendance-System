# from fastapi import APIRouter, File, HTTPException, UploadFile, status

# from app.schemas.face_enrollment import FaceEnrollmentResponse
# from app.services.vision.enrollment.service import FaceEnrollmentPipeline

# router = APIRouter(prefix="/users/{user_id}/face-enrollments", tags=["face-enrollment"])

# pipeline = FaceEnrollmentPipeline()


# @router.post("", response_model=FaceEnrollmentResponse, status_code=status.HTTP_201_CREATED)
# async def enroll_user_face(user_id: str, file: UploadFile = File(...)) -> FaceEnrollmentResponse:
#     try:
#         image_bytes = await file.read()
#         artifact = pipeline.enroll_from_bytes(image_bytes)

#         return FaceEnrollmentResponse(
#             user_id=user_id,
#             success=True,
#             detection_confidence=artifact.detection.confidence,
#             embedding_dimension=artifact.embedding.dimension,
#             message="Face enrollment pipeline completed successfully.",
#         )
#     except ValueError as exc:
#         raise HTTPException(
#             status_code=status.HTTP_400_BAD_REQUEST,
#             detail=str(exc),
#         ) from exc
#     except Exception as exc:
#         raise HTTPException(
#             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
#             detail=f"Enrollment failed: {str(exc)}",
#         ) from exc

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.db.session import get_db_session
from app.schemas.face_enrollment import FaceEnrollmentResponse
from app.services.face_enrollment_service import FaceEnrollmentService

router = APIRouter(prefix="/users/{user_id}/face-enrollments", tags=["face-enrollment"])


@router.post("", response_model=FaceEnrollmentResponse, status_code=status.HTTP_201_CREATED)
async def enroll_user_face(
    user_id: uuid.UUID,
    file: UploadFile = File(...),
    db: Session = Depends(get_db_session),
) -> FaceEnrollmentResponse:
    try:
        image_bytes = await file.read()
        service = FaceEnrollmentService(db)
        result = service.enroll_user_face_from_bytes(user_id=user_id, image_bytes=image_bytes)

        return FaceEnrollmentResponse(
            user_id=str(result.user_id),
            face_profile_id=str(result.face_profile_id),
            success=True,
            detection_confidence=result.detection_confidence,
            embedding_dimension=result.embedding_dimension,
            active_face_profile_count=result.active_face_profile_count,
            message="Face enrollment persisted successfully.",
        )
    except ValueError as exc:
        message = str(exc)

        if "User not found" in message:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=message,
            ) from exc

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=message,
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Enrollment failed: {str(exc)}",
        ) from exc