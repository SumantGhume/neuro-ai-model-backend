from fastapi import APIRouter, Depends, status
from app.core.security import verify_internal_token
from app.schemas.nlp import EmbeddingRequest, EmbeddingResponse
from app.services.embedding_service import embedding_service
from app.core.logger import logger

router = APIRouter()

@router.post(
    "/embed",
    response_model=EmbeddingResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Vector Embeddings for Text"
)
async def generate_embeddings(
    request: EmbeddingRequest,
    is_authenticated: bool = Depends(verify_internal_token)
):
    """
    Generates 384-dimensional dense vector embeddings for single sentences
    or batches of text chunks for semantic search.
    """
    texts = [request.input] if isinstance(request.input, str) else request.input
    logger.info(f"[API/NLP] Generating embeddings for {len(texts)} text items with model='{request.model}'")
    return await embedding_service.generate_embeddings(
        texts=texts,
        model_name=request.model,
        normalize=request.normalize
    )
