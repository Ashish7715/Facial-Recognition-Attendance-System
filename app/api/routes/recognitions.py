from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.db.session import get_db_session
from app.schemas.recognition_api import (
    RecognitionResponse,
    RecognizeAndAttendResponse,
)
from app.services.face_recognition_service import FaceRecognitionService
from app.services.recognize_and_attend_service import RecognizeAndAttendService

router = APIRouter(prefix="/recognitions", tags=["recognitions"])


@router.post("", response_model=RecognitionResponse, status_code=status.HTTP_200_OK)
async def recognize_face(
    file: UploadFile = File(...),
    db: Session = Depends(get_db_session),
) -> RecognitionResponse:
    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise ValueError("Uploaded file is empty.")

        service = FaceRecognitionService(db)
        result = service.recognize_from_bytes(image_bytes)

        return RecognitionResponse(
            success=True,
            matched=result.matched,
            user_id=str(result.user_id) if result.user_id else None,
            similarity=result.similarity,
            threshold=result.threshold,
            result_status=result.result_status,
            recognition_log_id=str(result.recognition_log_id),
            message=result.message,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Recognition failed: {str(exc)}",
        ) from exc


@router.post(
    "/recognize-and-attend",
    response_model=RecognizeAndAttendResponse,
    status_code=status.HTTP_200_OK,
)
async def recognize_and_attend(
    file: UploadFile = File(...),
    device_id: UUID | None = Form(default=None),
    db: Session = Depends(get_db_session),
) -> RecognizeAndAttendResponse:
    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise ValueError("Uploaded file is empty.")

        service = RecognizeAndAttendService(db)
        return service.execute(
            image_bytes=image_bytes,
            device_id=device_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Recognition + attendance failed: {str(exc)}",
        ) from exc