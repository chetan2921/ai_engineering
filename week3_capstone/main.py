import time
import uuid
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage, AIMessage

import rag_engine
from models import (
    QueryRequest, QueryResponse,
    IngestTextRequest, IngestResponse,
    ChatRequest, ChatResponse,
    HealthResponse, Source
)

app = FastAPI(
    title="Production RAG API",
    description="AI-powered knowledge base with advanced RAG pipeline",
    version="1.0.0"
)

# CORS — allows your Flutter app to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store for chat history
# In production: replace with Redis
sessions: dict = {}


# ── Health Check ─────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    stats = rag_engine.get_index_stats()
    return HealthResponse(
        status="healthy",
        vectorstore_count=stats["total_vectors"],
        models_loaded=True
    )


# ── Ingest Endpoints ─────────────────────────

@app.post("/ingest/documents", response_model=IngestResponse)
async def ingest_documents(request: IngestTextRequest):
    """Ingest structured documents directly"""
    try:
        result = rag_engine.ingest_documents(request.documents)
        return IngestResponse(
            success=True,
            documents_ingested=result["ingested"],
            total_vectors=result["total"],
            message=f"Successfully ingested {result['ingested']} documents"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """Upload and ingest a text file"""
    if not file.filename.endswith((".txt", ".md")):
        raise HTTPException(
            status_code=400,
            detail="Only .txt and .md files supported"
        )

    try:
        content = await file.read()
        text = content.decode("utf-8")
        source = file.filename.replace(" ", "_").lower()
        result = rag_engine.ingest_text_file(text, source)

        return IngestResponse(
            success=True,
            documents_ingested=result["ingested"],
            total_vectors=result["total"],
            message=f"Ingested {file.filename} as {result['ingested']} chunks"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Query Endpoints ──────────────────────────

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Main RAG query endpoint.
    Runs full pipeline: rewrite → retrieve → rerank → generate
    """
    if not rag_engine.get_index_stats()["total_vectors"]:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Ingest documents first."
        )

    try:
        result = rag_engine.run_rag_pipeline(
            question=request.question,
            filter_source=request.filter_source,
            use_reranking=request.use_reranking,
            use_query_rewriting=request.use_query_rewriting,
            top_k=request.top_k
        )

        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            top_sources=[Source(**s) for s in result["top_sources"]],
            chunks_used=result["chunks_used"],
            query_variants=result["query_variants"],
            processing_time_ms=result["processing_time_ms"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Stateful chat endpoint with memory per session.
    Pass same session_id to maintain conversation history.
    """
    session_id = request.session_id

    # Get or create session
    if session_id not in sessions:
        sessions[session_id] = {
            "history": [],
            "turn": 0,
            "created_at": time.time()
        }

    session = sessions[session_id]
    history = session["history"]

    try:
        result = rag_engine.run_rag_pipeline(
            question=request.question,
            filter_source=request.filter_source,
            history=history
        )

        # Update history
        history.append(HumanMessage(content=request.question))
        history.append(AIMessage(content=result["answer"]))

        # Keep last 10 messages only
        if len(history) > 10:
            sessions[session_id]["history"] = history[-10:]

        session["turn"] += 1

        return ChatResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=session_id,
            turn_number=session["turn"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/chat/{session_id}")
async def clear_session(session_id: str):
    """Clear chat history for a session"""
    if session_id in sessions:
        del sessions[session_id]
    return {"message": f"Session {session_id} cleared"}


# ── Utility Endpoints ────────────────────────

@app.get("/stats")
async def get_stats():
    stats = rag_engine.get_index_stats()
    return {
        "total_vectors": stats["total_vectors"],
        "active_sessions": len(sessions),
        "api_version": "1.0.0"
    }


@app.post("/session/new")
async def new_session():
    """Generate a new unique session ID"""
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "history": [],
        "turn": 0,
        "created_at": time.time()
    }
    return {"session_id": session_id}