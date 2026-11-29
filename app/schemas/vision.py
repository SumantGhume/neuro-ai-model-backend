from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class BackgroundRemovalRequest(BaseModel):
    image_base64: Optional[str] = Field(default=None, description="Base64 encoded input image (JPEG, PNG, WebP)")
    image_url: Optional[str] = Field(default=None, description="Direct accessible image URL")
    alpha_matting: Optional[bool] = Field(default=False, description="Fine-grained edge feathering")
    output_format: Optional[str] = Field(default="png", description="Output format: 'png' or 'webp'")

class BackgroundRemovalResponse(BaseModel):
    id: str
    service: str = "background-removal"
    status: str = "completed"
    model: str = "isnet-general-use"
    image_base64: str = Field(..., description="Processed PNG with transparent background in base64")
    original_size: Dict[str, int]
    processed_size: Dict[str, int]
    execution_time_ms: float

class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int

class FaceLandmarks(BaseModel):
    left_eye: List[int]
    right_eye: List[int]
    nose: Optional[List[int]] = None
    mouth_left: Optional[List[int]] = None
    mouth_right: Optional[List[int]] = None

class FaceDetail(BaseModel):
    face_id: int
    box: BoundingBox
    confidence: float
    landmarks: Optional[FaceLandmarks] = None

class FaceDetectionResponse(BaseModel):
    id: str
    service: str = "face-detection"
    faces_detected: int
    faces: List[FaceDetail]
    execution_time_ms: float
