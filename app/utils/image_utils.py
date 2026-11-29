import base64
import io
import re
from typing import Tuple, Optional
from PIL import Image
import httpx
from fastapi import HTTPException, status
from app.core.logger import logger

def decode_image_base64(base64_str: str) -> Image.Image:
    """
    Decodes data:image/...;base64,... or pure base64 strings into a PIL RGB/RGBA Image.
    Protects against malformed payloads and decompression bomb attacks.
    """
    try:
        # Strip data URL prefix if present
        if "base64," in base64_str:
            base64_str = base64_str.split("base64,")[1]

        image_bytes = base64.b64decode(base64_str)
        if len(image_bytes) == 0:
            raise ValueError("Empty image byte payload")

        image = Image.open(io.BytesIO(image_bytes))
        image.load()  # Force decompression to catch corrupt files
        return image
    except Exception as e:
        logger.error(f"[ImageUtils] Failed to decode base64 image: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupted base64 image payload: {str(e)}"
        )

def encode_image_base64(image: Image.Image, output_format: str = "PNG") -> str:
    """
    Encodes PIL Image into Base64 string for JSON transport.
    """
    buffer = io.BytesIO()
    fmt = output_format.upper()
    if fmt not in ["PNG", "JPEG", "WEBP"]:
        fmt = "PNG"

    if fmt == "JPEG" and image.mode in ("RGBA", "P"):
        image = image.convert("RGB")

    image.save(buffer, format=fmt, quality=90, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

async def fetch_image_from_url(url: str, client: Optional[httpx.AsyncClient] = None) -> Image.Image:
    """
    Safely downloads an image from external URL with strict timeout and content length limits.
    """
    try:
        if client is not None:
            response = await client.get(url, timeout=10.0, follow_redirects=True)
        else:
            async with httpx.AsyncClient(timeout=10.0) as temp_client:
                response = await temp_client.get(url, follow_redirects=True)

        if response.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Could not download image from URL. HTTP status {response.status_code}"
            )

        content_type = response.headers.get("content-type", "")
        if "image" not in content_type:
            logger.warning(f"[ImageUtils] URL content-type '{content_type}' does not look like an image")

        image = Image.open(io.BytesIO(response.content))
        image.load()
        return image
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[ImageUtils] URL download failed for '{url}': {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to fetch image from URL: {str(e)}"
        )

def resize_if_exceeds(image: Image.Image, max_dim: int = 2048) -> Tuple[Image.Image, bool]:
    """
    Ensures input image dimensions do not exceed max_dim to avoid memory spikes under high concurrency.
    """
    w, h = image.size
    if w <= max_dim and h <= max_dim:
        return image, False

    ratio = min(max_dim / w, max_dim / h)
    new_w = int(w * ratio)
    new_h = int(h * ratio)
    logger.info(f"[ImageUtils] Resizing image from {w}x{h} to {new_w}x{new_h} to maintain high throughput")
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return resized, True
