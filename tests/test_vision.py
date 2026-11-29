import pytest
import httpx
import base64
import io
from PIL import Image

def generate_sample_base64_image() -> str:
    img = Image.new("RGB", (100, 100), color="white")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

@pytest.mark.asyncio
async def test_bg_remove_base64(async_client: httpx.AsyncClient, auth_headers: dict):
    sample_b64 = generate_sample_base64_image()
    payload = {
        "image_base64": sample_b64,
        "alpha_matting": False,
        "output_format": "png"
    }
    response = await async_client.post("/api/v1/vision/bg-remove", json=payload, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "background-removal"
    assert "image_base64" in data
    assert data["status"] == "completed"

@pytest.mark.asyncio
async def test_face_detection(async_client: httpx.AsyncClient, auth_headers: dict):
    sample_b64 = generate_sample_base64_image()
    payload = {"image_base64": sample_b64}
    response = await async_client.post("/api/v1/vision/face-detect", json=payload, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "face-detection"
    assert "faces" in data
    assert data["faces_detected"] >= 1
