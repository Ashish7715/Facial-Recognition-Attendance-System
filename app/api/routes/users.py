from __future__ import annotations

from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db.session import get_db_session
from app.models.entities import ConsentStatus, UserStatus
from app.schemas.user import UserCreate, UserListResponse, UserRead
from app.services.user_service import UserConflictError, UserNotFoundError, UserService

router = APIRouter(prefix="/users", tags=["users"])


@router.post("", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserCreate,
    db: Session = Depends(get_db_session),
) -> UserRead:
    service = UserService(db)

    try:
        user = service.create_user(payload)
        return UserRead.model_validate(user)
    except UserConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("", response_model=UserListResponse)
def list_users(
    status_filter: Optional[UserStatus] = Query(default=None, alias="status"),
    consent_status_filter: Optional[ConsentStatus] = Query(default=None, alias="consent_status"),
    external_user_code: Optional[str] = Query(default=None),
    db: Session = Depends(get_db_session),
) -> UserListResponse:
    service = UserService(db)

    users = service.list_users(
        status=status_filter.value if status_filter else None,
        consent_status=consent_status_filter.value if consent_status_filter else None,
        external_user_code=external_user_code,
    )

    items = [UserRead.model_validate(user) for user in users]
    return UserListResponse(items=items, count=len(items))


@router.get("/{user_id}", response_model=UserRead)
def get_user(
    user_id: UUID,
    db: Session = Depends(get_db_session),
) -> UserRead:
    service = UserService(db)

    try:
        user = service.get_user(user_id)
        return UserRead.model_validate(user)
    except UserNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc