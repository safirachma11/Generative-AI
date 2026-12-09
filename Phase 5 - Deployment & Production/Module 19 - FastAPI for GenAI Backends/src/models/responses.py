# src/models/responses.py
from typing import Optional

from pydantic import BaseModel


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
    checks: dict[str, str] = {}
