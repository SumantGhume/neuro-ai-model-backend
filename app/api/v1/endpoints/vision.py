from typing import Optional
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status
from PIL import Image
import io
from app.core.security import verify_internal_token
from app.schemas.vision import (
    BackgroundRemovalRequest,
    BackgroundRemovalResponse,
    FaceDetectionResponse
)
from app.services.vision_service import vision_service
from app.utils.image_utils import decode_image_base64, fetch_image_from_url
from app.core.lifespan import app_state
from app.core.logger import logger

router = APIRouter()

@router.post(
    "/bg-remove",
    response_model=BackgroundRemovalResponse,
    status_code=status.HTTP_200_OK,
    summary="Remove Image Background (rembg / IS-Net)"
)
async def remove_background(
    # Option A: JSON Body with Base64 or Image URL
    payload: Optional[BackgroundRemovalRequest] = None,
    # Option B: Multipart File Upload
    file: Optional[UploadFile] = File(None),
    alpha_matting: bool = Form(False),
    is_authenticated: bool = Depends(verify_internal_token)
):
    """
    Strips the background from an uploaded image or base64 payload,
    returning a transparent PNG with alpha channel.
    """
    img: Optional[Image.Image] = None

    if file and file.filename:
        file_bytes = await file.read()
        try:
            img = Image.open(io.BytesIO(file_bytes))
            img.load()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Corrupted image upload: {str(e)}")
    elif payload:
        if payload.image_base64:
            img = decode_image_base64(payload.image_base64)
        elif payload.image_url:
            img = await fetch_image_from_url(payload.image_url, app_state.get_client())
        alpha_matting = payload.alpha_matting or alpha_matting

    if not img:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must provide either 'file' in multipart/form-data or 'image_base64'/'image_url' in JSON body."
        )

    logger.info(f"[API/Vision] Processing background removal (Size: {img.size}, AlphaMatting: {alpha_matting})")
    return await vision_service.remove_background(img, alpha_matting=alpha_matting)

@router.post(
    "/face-detect",
    response_model=FaceDetectionResponse,
    status_code=status.HTTP_200_OK,
    summary="Detect Faces and Facial Landmarks"
)
async def detect_faces(
    payload: Optional[BackgroundRemovalRequest] = None,
    file: Optional[UploadFile] = File(None),
    is_authenticated: bool = Depends(verify_internal_token)
):
    """
    Scans image for human faces, calculating bounding boxes, confidence score,
    and eye/nose/mouth coordinates.
    """
    img: Optional[Image.Image] = None
    if file and file.filename:
        file_bytes = await file.read()
        try:
            img = Image.open(io.BytesIO(file_bytes))
            img.load()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
    elif payload:
        if payload.image_base64:
            img = decode_image_base64(payload.image_base64)
        elif payload.image_url:
            img = await fetch_image_from_url(payload.image_url, app_state.get_client())

    if not img:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must provide an image file or base64 image data."
        )

    logger.info(f"[API/Vision] Processing face detection (Image Size: {img.size})")
    return await vision_service.detect_faces(img)
