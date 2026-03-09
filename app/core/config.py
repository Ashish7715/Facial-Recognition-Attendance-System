from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = Field(default="Facial Recognition Smart Attendance System", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    app_debug: bool = Field(default=True, alias="APP_DEBUG")
    app_host: str = Field(default="127.0.0.1", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    database_url: str = Field(
        default="postgresql+psycopg://attendance_user:attendance_password@localhost:5433/attendance_db",
        alias="DATABASE_URL",
    )

    attendance_cooldown_minutes: int = Field(default=10, alias="ATTENDANCE_COOLDOWN_MINUTES")
    recognition_cosine_threshold: float = Field(default=0.65, alias="RECOGNITION_COSINE_THRESHOLD")

    # Stage 7: FAISS retrieval optimization
    # Keeps existing recognition policy unchanged and only controls shortlist retrieval.
    recognition_faiss_enabled: bool = Field(default=True, alias="RECOGNITION_FAISS_ENABLED")
    recognition_faiss_top_k: int = Field(default=50, alias="RECOGNITION_FAISS_TOP_K")
    recognition_faiss_min_profiles: int = Field(default=32, alias="RECOGNITION_FAISS_MIN_PROFILES")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    face_detector_backend: str = Field(default="retinaface", alias="FACE_DETECTOR_BACKEND")
    face_detector_model_path: str = Field(
        default="models/retinaface/retinaface_r50_v1.onnx",
        alias="FACE_DETECTOR_MODEL_PATH",
    )
    face_detector_use_gpu: bool = Field(default=True, alias="FACE_DETECTOR_USE_GPU")
    face_detector_input_width: int = Field(default=640, alias="FACE_DETECTOR_INPUT_WIDTH")
    face_detector_input_height: int = Field(default=640, alias="FACE_DETECTOR_INPUT_HEIGHT")
    face_detector_confidence_threshold: float = Field(
        default=0.60,
        alias="FACE_DETECTOR_CONFIDENCE_THRESHOLD",
    )
    face_detector_nms_threshold: float = Field(
        default=0.40,
        alias="FACE_DETECTOR_NMS_THRESHOLD",
    )
    face_detector_max_faces: int = Field(default=10, alias="FACE_DETECTOR_MAX_FACES")
    face_detector_min_face_size: int = Field(default=80, alias="FACE_DETECTOR_MIN_FACE_SIZE")


@lru_cache
def get_settings() -> Settings:
    return Settings()