import pytest
import httpx
import base64

@pytest.mark.asyncio
async def test_text_to_speech(async_client: httpx.AsyncClient, auth_headers: dict):
    payload = {
        "text": "Hello, welcome to NeuroAI text to speech system.",
        "voice": "en_US-lessac-medium",
        "speed": 1.0
    }
    response = await async_client.post("/api/v1/audio/tts", json=payload, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "text-to-speech"
    assert "audio_base64" in data
    assert data["format"] == "wav"
    assert data["duration_seconds"] > 0

@pytest.mark.asyncio
async def test_transcribe_audio_base64(async_client: httpx.AsyncClient, auth_headers: dict):
    # Minimal dummy wav payload
    dummy_wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88\x58\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    b64_audio = base64.b64encode(dummy_wav_bytes).decode("utf-8")
    payload = {
        "audio_base64": b64_audio,
        "language": "en"
    }
    response = await async_client.post("/api/v1/audio/transcribe", json=payload, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "audio-transcription"
    assert "text" in data
    assert "segments" in data
