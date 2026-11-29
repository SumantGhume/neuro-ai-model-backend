"""
Pydantic Schemas Package
"""
from app.schemas.common import StandardResponse, ErrorResponse, HealthResponse
from app.schemas.llm import ChatMessage, ChatCompletionRequest, ChatCompletionResponse
from app.schemas.vision import (
    BackgroundRemovalRequest,
    BackgroundRemovalResponse,
    FaceDetectionResponse
)
from app.schemas.audio import TranscriptionResponse, TTSRequest, TTSResponse
from app.schemas.ocr import OCRExtractRequest, OCRExtractResponse
from app.schemas.nlp import EmbeddingRequest, EmbeddingResponse

__all__ = [
    "StandardResponse",
    "ErrorResponse",
    "HealthResponse",
    "ChatMessage",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "BackgroundRemovalRequest",
    "BackgroundRemovalResponse",
    "FaceDetectionResponse",
    "TranscriptionResponse",
    "TTSRequest",
    "TTSResponse",
    "OCRExtractRequest",
    "OCRExtractResponse",
    "EmbeddingRequest",
    "EmbeddingResponse"
]
