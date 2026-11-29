import base64
import io
from fastapi import HTTPException, status
from app.core.logger import logger

def decode_audio_base64(base64_str: str) -> bytes:
    """
    Decodes Base64 encoded audio string into raw bytes.
    """
    try:
        if "base64," in base64_str:
            base64_str = base64_str.split("base64,")[1]
        raw_bytes = base64.b64decode(base64_str)
        if len(raw_bytes) < 4:
            raise ValueError("Audio buffer is too small to be valid")
        return raw_bytes
    except Exception as e:
        logger.error(f"[AudioUtils] Failed to decode audio base64: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupted base64 audio data: {str(e)}"
        )

def encode_audio_base64(raw_bytes: bytes) -> str:
    """
    Encodes raw audio bytes into Base64 string for JSON transfer.
    """
    return base64.b64encode(raw_bytes).decode("utf-8")

def validate_audio_format(file_bytes: bytes) -> str:
    """
    Inspects audio file header magic bytes to identify format (WAV, MP3, OGG, FLAC, M4A).
    """
    if file_bytes.startswith(b"RIFF") and b"WAVE" in file_bytes[:16]:
        return "wav"
    if file_bytes.startswith(b"ID3") or file_bytes.startswith(b"\xff\xfb"):
        return "mp3"
    if file_bytes.startswith(b"OggS"):
        return "ogg"
    if file_bytes.startswith(b"fLaC"):
        return "flac"
    if b"ftyp" in file_bytes[:16]:
        return "m4a"

    # Default fallback
    return "unknown"
