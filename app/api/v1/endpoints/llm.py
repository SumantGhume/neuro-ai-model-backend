import httpx
from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse
from app.core.config import settings
from app.core.security import verify_internal_token
from app.schemas.llm import ChatCompletionRequest, ChatCompletionResponse
from app.services.llm_service import llm_service
from app.core.logger import logger

router = APIRouter()

@router.get(
    "/models",
    status_code=status.HTTP_200_OK,
    summary="Discover installed local LLM models behind FastAPI"
)
async def list_models(is_authenticated: bool = Depends(verify_internal_token)):
    """
    Dynamically queries the underlying Ollama daemon for installed models and metadata.
    """
    try:
        async with httpx.AsyncClient() as client:
            res = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags", timeout=3.0)
            if res.status_code == 200:
                raw_models = res.json().get("models", [])
                return {
                    "object": "list",
                    "data": [
                        {
                            "id": m.get("name") or m.get("model"),
                            "details": m.get("details", {}),
                            "capabilities": m.get("capabilities", [])
                        }
                        for m in raw_models
                        if m.get("name") or m.get("model")
                    ]
                }
    except Exception as exc:
        logger.warning(f"[API/LLM] Could not probe Ollama tags: {exc}")
    return {"object": "list", "data": []}

@router.post(
    "/chat",
    response_model=ChatCompletionResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute OpenAI-compatible Chat Completion"
)
async def chat_completion(
    request: ChatCompletionRequest,
    is_authenticated: bool = Depends(verify_internal_token)
):
    """
    Executes high-throughput text generation via Ollama (Qwen2.5/Llama-3).
    Supports Server-Sent Events (SSE) streaming when 'stream: true' is passed.
    """
    if request.stream:
        logger.info(f"[API/LLM] Initiating streaming chat completion with model='{request.model}'")
        return StreamingResponse(
            llm_service.stream_chat(request),
            media_type="text/event-stream"
        )

    logger.info(f"[API/LLM] Executing batch chat completion with model='{request.model}'")
    return await llm_service.execute_chat(request)
