
# pyrefly: ignore[missing-import]
from fastapi import APIRouter
from app.api.v1.endpoints import (
    health,
    llm,
    vision,
    audio,
    ocr,
    nlp
)

api_router = APIRouter()

# Register v1 sub-routers
api_router.include_router(health.router, tags=["Health & Diagnostics"])
api_router.include_router(llm.router, prefix="/llm", tags=["LLM & Text Inference"])
api_router.include_router(vision.router, prefix="/vision", tags=["Vision & Image AI"])
api_router.include_router(audio.router, prefix="/audio", tags=["Audio & Speech AI"])
api_router.include_router(ocr.router, prefix="/ocr", tags=["Document & OCR AI"])
api_router.include_router(nlp.router, prefix="/nlp", tags=["NLP & Vector Embeddings"])
