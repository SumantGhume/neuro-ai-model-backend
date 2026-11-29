from typing import Optional
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status
from pydantic import BaseModel
from app.core.security import verify_internal_token
from app.schemas.audio import (
    TranscriptionResponse,
    TTSRequest,
    TTSResponse
)
from app.services.audio_service import audio_service
from app.utils.audio_utils import decode_audio_base64
from app.core.logger import logger

router = APIRouter()

class AudioBase64Payload(BaseModel):
    audio_base64: str
    language: Optional[str] = "en"

@router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    status_code=status.HTTP_200_OK,
    summary="Transcribe Audio via Faster-Whisper"
)
async def transcribe_audio(
    payload: Optional[AudioBase64Payload] = None,
    file: Optional[UploadFile] = File(None),
    language: Optional[str] = Form("en"),
    is_authenticated: bool = Depends(verify_internal_token)
):
    """
    Transcribes spoken audio into text with segment timestamps.
    Accepts raw audio file upload or base64 audio payload.
    """
    audio_bytes: Optional[bytes] = None
    lang = language

    if file and file.filename:
        audio_bytes = await file.read()
    elif payload and payload.audio_base64:
        audio_bytes = decode_audio_base64(payload.audio_base64)
        lang = payload.language or lang

    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must provide an audio file or base64 audio payload."
        )

    logger.info(f"[API/Audio] Transcribing audio buffer ({len(audio_bytes)} bytes, lang={lang})")
    return await audio_service.transcribe(audio_bytes, language=lang)

@router.post(
    "/tts",
    response_model=TTSResponse,
    status_code=status.HTTP_200_OK,
    summary="Text-to-Speech Synthesis"
)
async def text_to_speech(
    request: TTSRequest,
    is_authenticated: bool = Depends(verify_internal_token)
):
    """
    Synthesizes spoken speech from text input, returning WAV audio in base64.
    """
    logger.info(f"[API/Audio] Synthesizing speech for text ({len(request.text)} chars, voice='{request.voice}')")
    return await audio_service.text_to_speech(request)
