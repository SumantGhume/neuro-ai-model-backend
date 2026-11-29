from typing import Optional, Any, Dict, List
from pydantic import BaseModel, Field
from datetime import datetime

class StandardResponse(BaseModel):
    success: bool = True
    message: Optional[str] = None
    data: Optional[Any] = None
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    message: str
    detail: Optional[Any] = None
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

class HardwareMetrics(BaseModel):
    cpu_percent: float
    memory_percent: float
    memory_available_gb: float
    gpu_available: bool
    gpu_name: Optional[str] = None
    gpu_memory_used_mb: Optional[float] = None

class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "NeuroAI Inference Microservices"
    version: str = "1.0.0"
    environment: str
    models_ready: Dict[str, bool]
    hardware: HardwareMetrics
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
