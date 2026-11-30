"""Request and response models: the API's contract with the frontend."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    sources: list[str] | None = None


class SourceChunk(BaseModel):
    source: str
    chunk_index: int | str
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
