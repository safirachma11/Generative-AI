# src/models/requests.py
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=100_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1, max_length=100)
    model: str = Field(default="nvidia/nemotron-3.5-lightning:free")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    system_prompt: Optional[str] = Field(default=None, max_length=10_000)
    stream: bool = False
    session_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        allowed = {
            "nvidia/nemotron-3.5-lightning:free",
            "openrouter/free",
            "claude-sonnet-4-5",
            "claude-haiku-4-5",
            "claude-opus-4-5",
            "gpt-4o",
            "gpt-4o-mini",
        }
        if v not in allowed:
            raise ValueError(f"Model must be one of {allowed}")
        return v


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    collection_name: str = Field(default="default")
    k: int = Field(default=5, ge=1, le=20)
    use_reranking: bool = False
    metadata_filter: Optional[dict] = None
    model: str = Field(default="nvidia/nemotron-3.5-lightning:free")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)
    model: str = Field(default="nvidia/nemotron-3.5-embed-1b:free")
