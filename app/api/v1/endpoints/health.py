import os
import psutil
from fastapi import APIRouter
from app.core.config import settings
from app.core.lifespan import app_state
from app.schemas.common import HealthResponse, HardwareMetrics

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Public health check endpoint.
    Reports real-time system metrics, memory pressure, and AI model readiness.
    """
    # System RAM & CPU metrics via psutil
    cpu_percent = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory()
    memory_percent = mem.percent
    memory_avail_gb = round(mem.available / (1024 ** 3), 2)

    # GPU telemetry check (NVIDIA NVML / Torch CUDA if available)
    gpu_available = False
    gpu_name = None
    gpu_mem_mb = None
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            gpu_available = True
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
    except Exception:
        pass

    hardware = HardwareMetrics(
        cpu_percent=cpu_percent,
        memory_percent=memory_percent,
        memory_available_gb=memory_avail_gb,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_memory_used_mb=gpu_mem_mb
    )

    models_ready = {
        "llm": app_state.model_status.get("llm_ready", False),
        "vision": app_state.model_status.get("vision_ready", False),
        "audio": app_state.model_status.get("audio_ready", False),
        "ocr": app_state.model_status.get("ocr_ready", False),
        "nlp": app_state.model_status.get("nlp_ready", False)
    }

    return HealthResponse(
        status="ok",
        service=settings.PROJECT_NAME,
        version=settings.VERSION,
        environment=settings.ENVIRONMENT,
        models_ready=models_ready,
        hardware=hardware
    )
