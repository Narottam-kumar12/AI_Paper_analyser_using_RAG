from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_parent_store
from app.api.schemas import (
    PaperInformation,
    PaperListResponse,
)
from src.indexing.parent_store import ParentDocumentStore


router = APIRouter(
    prefix="/papers",
    tags=["Papers"],
)


@router.get(
    "",
    response_model=PaperListResponse,
)
def list_papers(
    parent_store: ParentDocumentStore = Depends(
        get_parent_store
    ),
) -> PaperListResponse:
    try:
        parent_documents = parent_store.load()

    except FileNotFoundError:
        return PaperListResponse(
            total_papers=0,
            papers=[],
        )

    papers: dict[str, dict] = defaultdict(
        lambda: {
            "file_name": "Unknown",
            "pages": set(),
            "parent_chunks": 0,
        }
    )

    for document in parent_documents.values():
        metadata = document.metadata

        paper_id = metadata.get("paper_id")

        if not paper_id:
            continue

        paper_data = papers[paper_id]

        paper_data["file_name"] = metadata.get(
            "file_name",
            metadata.get(
                "source",
                "Unknown",
            ),
        )

        page_number = metadata.get(
            "page_number"
        )

        if page_number is not None:
            paper_data["pages"].add(
                page_number
            )

        paper_data["parent_chunks"] += 1

    paper_list = [
        PaperInformation(
            paper_id=paper_id,
            file_name=data["file_name"],
            pages=sorted(data["pages"]),
            parent_chunks=data["parent_chunks"],
        )
        for paper_id, data in sorted(
            papers.items()
        )
    ]

    return PaperListResponse(
        total_papers=len(paper_list),
        papers=paper_list,
    )


@router.get("/{paper_id}")
def get_paper(
    paper_id: str,
    parent_store: ParentDocumentStore = Depends(
        get_parent_store
    ),
) -> dict:
    paper_id = paper_id.strip()

    parent_documents = parent_store.load()

    matching_documents = [
        document
        for document in parent_documents.values()
        if document.metadata.get("paper_id")
        == paper_id
    ]

    if not matching_documents:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Paper '{paper_id}' was not found"
            ),
        )

    pages = sorted(
        {
            document.metadata.get("page_number")
            for document in matching_documents
            if document.metadata.get("page_number")
            is not None
        }
    )

    first_metadata = (
        matching_documents[0].metadata
    )

    return {
        "paper_id": paper_id,
        "file_name": first_metadata.get(
            "file_name",
            first_metadata.get(
                "source",
                "Unknown",
            ),
        ),
        "pages": pages,
        "total_pages": len(pages),
        "parent_chunks": len(
            matching_documents
        ),
    }