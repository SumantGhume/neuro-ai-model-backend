from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

class Settings(BaseSettings):
    # Service Information
    PROJECT_NAME: str = "NeuroAI Inference Microservices"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    ENVIRONMENT: str = Field(default="development", validation_alias="ENVIRONMENT")
    DEBUG: bool = Field(default=False, validation_alias="DEBUG")

    # Network / Binding
    HOST: str = Field(default="0.0.0.0", validation_alias="FASTAPI_HOST")
    PORT: int = Field(default=8000, validation_alias="FASTAPI_PORT")
    WORKERS: int = Field(default=4, validation_alias="FASTAPI_WORKERS")

    # Security: Internal Token for MERN Gateway -> FastAPI Communication
    INTERNAL_API_KEY: str = Field(
        default="neuroai_internal_microservice_secret_2026",
        validation_alias="FASTAPI_INTERNAL_SECRET"
    )
    REQUIRE_INTERNAL_AUTH: bool = Field(default=True, validation_alias="REQUIRE_INTERNAL_AUTH")

    # Allowed CORS Origins
    CORS_ORIGINS: List[str] = [
        "http://localhost:5000",
        "http://127.0.0.1:5000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "*"
    ]

    # Concurrency & Load Handling Limits
    MAX_CONCURRENT_INFERENCES: int = Field(default=16, validation_alias="MAX_CONCURRENT_INFERENCES")
    HTTP_CLIENT_TIMEOUT: float = Field(default=180.0, validation_alias="HTTP_CLIENT_TIMEOUT")
    HTTP_POOL_MAX_CONNECTIONS: int = Field(default=150, validation_alias="HTTP_POOL_MAX_CONNECTIONS")
    HTTP_POOL_MAX_KEEPALIVE: int = Field(default=30, validation_alias="HTTP_POOL_MAX_KEEPALIVE")
    MAX_UPLOAD_SIZE_MB: int = Field(default=30, validation_alias="MAX_UPLOAD_SIZE_MB")

    # AI Model Providers & Endpoints
    # 1. LLM Engine (Ollama / Local OpenAI compatible server)
    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_BASE_URL")
    DEFAULT_LLM_MODEL: str = Field(default="qwen2.5:7b", validation_alias="DEFAULT_LLM_MODEL")
    LLM_FALLBACK_SIMULATION: bool = Field(default=True, validation_alias="LLM_FALLBACK_SIMULATION")

    # 1b. Hugging Face Hub (Model Storage, Private Repos & Inference Router)
    HF_TOKEN: Optional[str] = Field(default=None, validation_alias="HF_TOKEN")
    HF_HUB_REPO_ID: Optional[str] = Field(default=None, validation_alias="HF_HUB_REPO_ID")
    HF_HUB_REVISION: str = Field(default="main", validation_alias="HF_HUB_REVISION")
    HF_INFERENCE_BASE_URL: str = Field(
        default="https://router.huggingface.co/v1",
        validation_alias="HF_INFERENCE_BASE_URL"
    )
    DEFAULT_HF_LLM_MODEL: str = Field(
        default="Qwen/Qwen2.5-7B-Instruct",
        validation_alias="DEFAULT_HF_LLM_MODEL"
    )

    # 2. Vision Models
    REMBG_MODEL: str = Field(default="isnet-general-use", validation_alias="REMBG_MODEL")
    FACE_DETECTION_CONFIDENCE: float = Field(default=0.85, validation_alias="FACE_DETECTION_CONFIDENCE")

    # 3. Audio Models (Faster-Whisper)
    WHISPER_MODEL_SIZE: str = Field(default="base", validation_alias="WHISPER_MODEL_SIZE")
    WHISPER_DEVICE: str = Field(default="cpu", validation_alias="WHISPER_DEVICE") # 'cpu' or 'cuda'
    WHISPER_COMPUTE_TYPE: str = Field(default="int8", validation_alias="WHISPER_COMPUTE_TYPE")

    # 4. OCR Models
    OCR_ENGINE: str = Field(default="paddleocr", validation_alias="OCR_ENGINE") # 'paddleocr' or 'easyocr'
    OCR_LANGUAGES: List[str] = ["en"]

    # 5. Embeddings
    EMBEDDING_MODEL_NAME: str = Field(default="BAAI/bge-small-en-v1.5", validation_alias="EMBEDDING_MODEL_NAME")
    EMBEDDING_DIMENSION: int = 384

    # File & Cache Storage
    MODELS_CACHE_DIR: Path = BASE_DIR / "models_cache"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )

settings = Settings()
