from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.analysis import (
    router as analysis_router,
)
from app.api.routes.health import (
    router as health_router,
)
from app.api.routes.papers import (
    router as papers_router,
)
from app.api.routes.query import (
    router as query_router,
)


app = FastAPI(
    title="AI Research Paper Analyzer",
    description=(
        "Research-paper analysis and paper-specific "
        "question answering using NVIDIA models and RAG."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8005",
        "http://127.0.0.1:8005",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    health_router,
    prefix="/api/v1",
)

app.include_router(
    papers_router,
    prefix="/api/v1",
)

app.include_router(
    query_router,
    prefix="/api/v1",
)

app.include_router(
    analysis_router,
    prefix="/api/v1",
)


@app.get(
    "/",
    tags=["Root"],
)
def root() -> dict:
    return {
        "service": "AI Research Paper Analyzer",
        "version": "1.0.0",
        "documentation": "/docs",
    }