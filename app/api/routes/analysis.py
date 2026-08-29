import json
import logging
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_paper_analyzer
from src.analysis.paper_analyzer import (
    ResearchPaperAnalyzer,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/analysis",
    tags=["Paper Analysis"],
)


def validate_paper_id(paper_id: str) -> str:
    paper_id = paper_id.strip()

    if not re.fullmatch(
        r"[A-Za-z0-9._-]+",
        paper_id,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid paper ID",
        )

    return paper_id


def get_analysis_path(
    paper_id: str,
) -> Path:
    return (
        Path("data/processed/analysis")
        / f"{paper_id}_analysis.json"
    )


@router.post("/{paper_id}")
def analyze_paper(
    paper_id: str,
    analyzer: ResearchPaperAnalyzer = Depends(
        get_paper_analyzer
    ),
) -> dict[str, Any]:
    paper_id = validate_paper_id(
        paper_id
    )

    try:
        analysis = analyzer.analyze(
            paper_id
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception(
            "Analysis failed for paper_id=%s",
            paper_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Paper analysis failed.",
        ) from error

    analysis_data = analysis.model_dump(
        mode="json"
    )

    output_path = get_analysis_path(
        paper_id
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            analysis_data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "status": "completed",
        "paper_id": paper_id,
        "output_path": str(output_path),
        "analysis": analysis_data,
    }


@router.get("/{paper_id}")
def get_saved_analysis(
    paper_id: str,
) -> dict[str, Any]:
    paper_id = validate_paper_id(
        paper_id
    )

    analysis_path = get_analysis_path(
        paper_id
    )

    if not analysis_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "No saved analysis was found for "
                f"paper '{paper_id}'."
            ),
        )

    try:
        analysis_data = json.loads(
            analysis_path.read_text(
                encoding="utf-8"
            )
        )

    except json.JSONDecodeError as error:
        raise HTTPException(
            status_code=500,
            detail="Saved analysis contains invalid JSON.",
        ) from error

    return {
        "paper_id": paper_id,
        "analysis": analysis_data,
    }