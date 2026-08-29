from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class ChildVectorStore:
    def __init__(
        self,
        embeddings: Embeddings,
        index_path: str | Path,
    ) -> None:
        self.embeddings = embeddings
        self.index_path = Path(index_path)
        self.vector_store: FAISS | None = None

    def create(
        self,
        documents: list[Document],
    ) -> None:
        if not documents:
            raise ValueError(
                "Cannot create FAISS index without documents"
            )

        self.vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings,
        )

    def save(self) -> None:
        if self.vector_store is None:
            raise ValueError(
                "FAISS index has not been created"
            )

        self.index_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.vector_store.save_local(
            str(self.index_path)
        )

    def load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {self.index_path}"
            )

        self.vector_store = FAISS.load_local(
            folder_path=str(self.index_path),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def search(
        self,
        query: str,
        top_k: int = 25,
        fetch_k: int = 60,
        lambda_mult: float = 0.65,
        paper_id: str | None = None,
    ) -> list[Document]:
        if self.vector_store is None:
            self.load()

        query = " ".join(query.split())

        if not query:
            return []

        metadata_filter = None

        if paper_id:
            metadata_filter = {
                "paper_id": paper_id,
            }

        documents = (
            self.vector_store
            .max_marginal_relevance_search(
                query=query,
                k=top_k,
                fetch_k=max(fetch_k, top_k),
                lambda_mult=lambda_mult,
                filter=metadata_filter,
            )
        )

        # Additional protection against mixed-paper retrieval.
        if paper_id:
            documents = [
                document
                for document in documents
                if document.metadata.get("paper_id")
                == paper_id
            ]

        return documents