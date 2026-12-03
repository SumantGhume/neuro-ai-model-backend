from typing import List, Optional, Literal, Union
from pydantic import BaseModel, Field
import time

class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "function"]
    content: str
    name: Optional[str] = None

class ChatCompletionRequest(BaseModel):
    model: str = Field(default="qwen2.5:3b", description="AI Model identifier (e.g. qwen2.5:3b, gpt-4o, llama3.2)")
    messages: List[ChatMessage] = Field(..., min_length=1, description="Sequential dialogue context")
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=0.9, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=2048, ge=1, le=2000000)
    stream: Optional[bool] = Field(default=False, description="Server-Sent Events streaming")
    stop: Optional[Union[str, List[str]]] = None
    bypass_guidelines: Optional[bool] = Field(default=False, description="Skip gateway prompt augmentation for raw benchmark runs")

class ChatChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str

class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: str = "stop"

class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"neuro_chat_{int(time.time()*1000)}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    actual_model: Optional[str] = None
    provider: str = "ollama"
    effective_max_tokens: Optional[int] = None
    choices: List[ChatChoice]
    usage: UsageInfo
    execution_time_ms: Optional[float] = None
    generation_ms: Optional[float] = None
    tokens_per_sec: Optional[float] = None
