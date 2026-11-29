from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class OCRBlock(BaseModel):
    text: str
    confidence: float
    bbox: List[int] = Field(..., description="[x, y, width, height] or polygon coordinates")

class OCRExtractRequest(BaseModel):
    image_base64: Optional[str] = None
    image_url: Optional[str] = None
    languages: Optional[List[str]] = ["en"]
    detect_orientation: Optional[bool] = True

class OCRExtractResponse(BaseModel):
    id: str
    service: str = "ocr"
    pages: int = 1
    extracted_text: str
    blocks: List[OCRBlock] = []
    execution_time_ms: float
