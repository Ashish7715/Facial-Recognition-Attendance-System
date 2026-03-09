from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.models.entities import ConsentStatus, UserStatus


class UserCreate(BaseModel):
    full_name: str = Field(min_length=2, max_length=255)
    external_user_code: Optional[str] = Field(default=None, max_length=100)
    email: Optional[EmailStr] = None
    consent_status: ConsentStatus = ConsentStatus.PENDING
    consent_timestamp: Optional[datetime] = None


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    full_name: str
    external_user_code: Optional[str]
    email: Optional[str]
    status: UserStatus
    consent_status: ConsentStatus
    consent_timestamp: Optional[datetime]
    created_at: datetime
    updated_at: datetime


class UserListResponse(BaseModel):
    items: list[UserRead]
    count: int