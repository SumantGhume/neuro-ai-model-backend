from typing import Optional, List
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status
from PIL import Image
import io
from app.core.security import verify_internal_token
from app.schemas.ocr import OCRExtractRequest, OCRExtractResponse
from app.services.ocr_service import ocr_service
from app.utils.image_utils import decode_image_base64, fetch_image_from_url
from app.core.lifespan import app_state
from app.core.logger import logger

router = APIRouter()

@router.post(
    "/extract",
    response_model=OCRExtractResponse,
    status_code=status.HTTP_200_OK,
    summary="Extract Text from Document or Image"
)
async def extract_ocr(
    payload: Optional[OCRExtractRequest] = None,
    file: Optional[UploadFile] = File(None),
    languages: Optional[str] = Form(None),
    is_authenticated: bool = Depends(verify_internal_token)
):
    """
    Scans document images, receipts, and invoices to extract structured text
    with bounding boxes and confidence metrics.
    """
    img: Optional[Image.Image] = None
    langs: List[str] = ["en"]
    if languages:
        langs = [l.strip() for l in languages.split(",") if l.strip()]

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
        if payload.languages:
            langs = payload.languages

    if not img:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Must provide an image file or base64 image data."
        )

    logger.info(f"[API/OCR] Processing document OCR (Size: {img.size}, Languages: {langs})")
    return await ocr_service.extract_text(img, languages=langs)
