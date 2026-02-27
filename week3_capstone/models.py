from pydantic import BaseModel, Field
from typing import List, Optional


# ── Request Models ──────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    filter_source: Optional[str] = None
    use_reranking: bool = True
    use_query_rewriting: bool = True
    top_k: int = Field(default=4, ge=1, le=10)


class IngestTextRequest(BaseModel):
    documents: List[dict] = Field(
        ...,
        description="List of {id, text, source, category} dicts"
    )


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"
    filter_source: Optional[str] = None


# ── Response Models ──────────────────────────

class Source(BaseModel):
    source: str
    category: Optional[str] = None
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    top_sources: List[Source]
    chunks_used: int
    query_variants: List[str]
    processing_time_ms: float


class IngestResponse(BaseModel):
    success: bool
    documents_ingested: int
    total_vectors: int
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    session_id: str
    turn_number: int


class HealthResponse(BaseModel):
    status: str
    vectorstore_count: int
    models_loaded: bool
    version: str = "1.0.0"