from functools import lru_cache
from pathlib import Path

from src.analysis.paper_analyzer import (
    ResearchPaperAnalyzer,
)
from src.indexing.parent_store import (
    ParentDocumentStore,
)
from src.rag.pipeline import (
    ResearchPaperRAGPipeline,
)
from src.utils.config_loader import load_config


@lru_cache(maxsize=1)
def get_rag_pipeline() -> ResearchPaperRAGPipeline:
    return ResearchPaperRAGPipeline()


@lru_cache(maxsize=1)
def get_paper_analyzer() -> ResearchPaperAnalyzer:
    return ResearchPaperAnalyzer()


@lru_cache(maxsize=1)
def get_parent_store() -> ParentDocumentStore:
    config = load_config()

    storage_path = (
        Path(config["paths"]["metadata"])
        / "parent_documents.json"
    )

    return ParentDocumentStore(storage_path)