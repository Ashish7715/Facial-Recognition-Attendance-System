from pydantic import BaseModel, Field


# class FaceEnrollmentResponse(BaseModel):
#     user_id: str = Field(..., description="User ID for whom enrollment was requested.")
#     success: bool = Field(..., description="Whether the enrollment pipeline completed successfully.")
#     detection_confidence: float = Field(..., description="Face detector confidence for the enrolled sample.")
#     embedding_dimension: int = Field(..., description="Dimension of the generated face embedding.")
#     message: str = Field(..., description="Enrollment result message.")

class FaceEnrollmentResponse(BaseModel):
    user_id: str = Field(..., description="User ID for whom enrollment was requested.")
    face_profile_id: str = Field(..., description="Persisted face profile ID.")
    success: bool = Field(..., description="Whether the enrollment pipeline completed successfully.")
    detection_confidence: float = Field(..., description="Face detector confidence for the enrolled sample.")
    embedding_dimension: int = Field(..., description="Dimension of the generated face embedding.")
    active_face_profile_count: int = Field(..., description="Number of active enrolled face profiles for the user.")
    message: str = Field(..., description="Enrollment result message.")