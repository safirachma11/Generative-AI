# 19.4 Request and Response Models
# Diterapkan di proyek modular pada: src/models/requests.py & src/models/responses.py
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator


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


class ChatResponse(BaseModel):
    response: str
    session_id: Optional[str] = None
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str


if __name__ == "__main__":
    valid = ChatRequest(messages=[Message(role="user", content="What is FastAPI?")])
    print("Valid request:", valid.model_dump())

    try:
        ChatRequest(
            messages=[Message(role="user", content="hi")],
            model="gpt-9000",
        )
    except ValidationError as exc:
        print("Rejected invalid model:", exc.errors()[0]["msg"])
