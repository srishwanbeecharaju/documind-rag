"""
main.py — FastAPI application for DocuMind RAG system.

Endpoints:
    GET  /health       → health check, confirms pipeline is loaded
    POST /query        → submit a question, get a grounded answer + sources
    GET  /docs         → auto-generated Swagger UI (FastAPI built-in)

Run:
    uvicorn app.main:app --reload --port 8000
"""

import sys
import os

# Allow imports from project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.models import QueryRequest, QueryResponse, HealthResponse
from app.rag_pipeline import RAGPipeline
import config

# ── Pipeline (loaded once at startup) ─────────────────────────────────────────

pipeline: RAGPipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the RAG pipeline when the server starts."""
    global pipeline
    try:
        pipeline = RAGPipeline(index_path=config.FAISS_INDEX_PATH)
    except RuntimeError as e:
        print(f"\n⚠️  Warning: {e}")
        print("   Run `python ingest.py` to build the index, then restart the server.\n")
        pipeline = None
    yield
    # Cleanup on shutdown (nothing needed for FAISS in-memory)


# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="DocuMind — RAG Q&A API",
    description=(
        "Ask natural language questions about your documents. "
        "Answers are grounded in retrieved document context using "
        "Retrieval-Augmented Generation (RAG)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins for local dev (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """
    Check if the API is running and the RAG pipeline is loaded.
    """
    return HealthResponse(
        status="ok" if pipeline else "degraded — index not loaded",
        model=config.LLM_MODEL,
        index_loaded=pipeline is not None,
    )


@app.post("/query", response_model=QueryResponse, tags=["Q&A"])
def query_documents(request: QueryRequest):
    """
    Submit a natural language question.

    The pipeline will:
    1. Embed your question
    2. Retrieve the top-5 most relevant document chunks
    3. Feed them into GPT-4 with a grounded prompt
    4. Return the answer + source citations + latency

    **Example:**
    ```json
    { "question": "What are the key findings in the document?" }
    ```
    """
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "RAG pipeline not loaded. "
                "Run `python ingest.py --docs_path ./documents/` first, then restart the server."
            ),
        )

    try:
        result = pipeline.query(request.question)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
