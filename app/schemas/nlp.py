from typing import List, Union
from pydantic import BaseModel, Field

class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]] = Field(..., description="Single text or batch of texts to vectorize")
    model: str = Field(default="BAAI/bge-small-en-v1.5", description="Vector embedding model name")
    normalize: bool = Field(default=True, description="L2-normalize output vectors for cosine similarity")

class EmbeddingData(BaseModel):
    index: int
    embedding: List[float]
    object: str = "embedding"

class EmbeddingResponse(BaseModel):
    id: str
    object: str = "list"
    data: List[EmbeddingData]
    model: str
    dimension: int
    total_tokens: int
    execution_time_ms: float
