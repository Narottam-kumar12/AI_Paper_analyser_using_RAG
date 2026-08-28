import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_nvidia_ai_endpoints import NVIDIARerank

from src.utils.config_loader import load_config


load_dotenv()


class NVIDIAPaperReranker:
    def __init__(self) -> None:
        config = load_config()
        reranker_config = config["models"]["reranker"]

        api_key = os.getenv("NVIDIA_API_KEY")

        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY is missing from .env"
            )

        self.model_name = reranker_config["model"]
        self.top_n = reranker_config["top_n"]

        self.reranker = NVIDIARerank(
            base_url="https://ai.api.nvidia.com/v1/retrieval/nvidia/reranking",
            model=self.model_name,
            api_key=api_key,
            top_n=self.top_n,
        )

    def rerank(
        self,
        query: str,
        documents: list[Document],
    ) -> list[Document]:
        if not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        if not documents:
            return []

        reranked_documents = (
            self.reranker.compress_documents(
                query=query,
                documents=documents,
            )
        )

        return list(reranked_documents)