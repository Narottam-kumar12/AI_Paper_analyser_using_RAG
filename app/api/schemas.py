from typing import Any

from pydantic import BaseModel, Field, field_validator


class PaperQueryRequest(BaseModel):
    paper_id: str = Field(
        min_length=1,
        max_length=200,
    )

    question: str = Field(
        min_length=2,
        max_length=2000,
    )

    @field_validator(
        "paper_id",
        "question",
        mode="before",
    )
    @classmethod
    def clean_text(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Value must be a string")

        cleaned = " ".join(
            value.split()
        ).strip()

        if not cleaned:
            raise ValueError("Value cannot be empty")

        return cleaned


class PaperInformation(BaseModel):
    paper_id: str
    file_name: str
    pages: list[int]
    parent_chunks: int


class PaperListResponse(BaseModel):
    total_papers: int
    papers: list[PaperInformation]