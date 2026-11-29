from typing import List, Optional
from pydantic import BaseModel, Field

class TranscriptionSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    confidence: Optional[float] = None

class TranscriptionResponse(BaseModel):
    id: str
    service: str = "audio-transcription"
    text: str
    language: str = "en"
    duration_seconds: float
    segments: List[TranscriptionSegment] = []
    execution_time_ms: float

class TTSRequest(BaseModel):
    text: str = Field(..., max_length=5000)
    voice: Optional[str] = "en_US-lessac-medium"
    speed: Optional[float] = 1.0

class TTSResponse(BaseModel):
    id: str
    service: str = "text-to-speech"
    audio_base64: str
    format: str = "wav"
    duration_seconds: float
    execution_time_ms: float
