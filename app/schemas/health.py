from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str


class ReadinessResponse(BaseModel):
    status: str
    database: str
    detector: str
    embedder: str
    faiss_enabled: bool
    faiss_available: bool
    faiss_cached: bool
    faiss_index_size: int