import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_rag_pipeline
from app.api.schemas import PaperQueryRequest
from src.rag.pipeline import ResearchPaperRAGPipeline


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/query",
    tags=["Question Answering"],
)


@router.post("")
def query_paper(
    request: PaperQueryRequest,
    pipeline: ResearchPaperRAGPipeline = Depends(
        get_rag_pipeline
    ),
) -> dict[str, Any]:
    try:
        response = pipeline.query(
            question=request.question,
            paper_id=request.paper_id,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception(
            "Paper query failed for paper_id=%s",
            request.paper_id,
        )

        raise HTTPException(
            status_code=500,
            detail="The RAG pipeline failed.",
        ) from error

    return response