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

    def build(
        self,
        child_documents: list[Document],
    ) -> FAISS:
        if not child_documents:
            raise ValueError(
                "Cannot create FAISS index without child chunks"
            )

        self._validate_children(child_documents)

        print(
            f"Creating embeddings for "
            f"{len(child_documents)} child chunks..."
        )

        self.vector_store = FAISS.from_documents(
            documents=child_documents,
            embedding=self.embeddings,
        )

        return self.vector_store

    def save(self) -> None:
        if self.vector_store is None:
            raise ValueError(
                "FAISS index has not been built or loaded"
            )

        self.index_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.vector_store.save_local(
            str(self.index_path)
        )

    def load(self) -> FAISS:
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {self.index_path}"
            )

        self.vector_store = FAISS.load_local(
            folder_path=str(self.index_path),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True,
        )

        return self.vector_store

    def search(
      self,
      query: str,
      top_k: int = 25,
      fetch_k: int = 60,
      lambda_mult: float = 0.65,
      ) -> list[Document]:
      if self.vector_store is None:
          self.load()

      if self.vector_store is None:
          raise RuntimeError("Unable to load FAISS index")

      return self.vector_store.max_marginal_relevance_search(
          query=query,
          k=top_k,
          fetch_k=fetch_k,
          lambda_mult=lambda_mult,
       )
    @staticmethod
    def _validate_children(
        documents: list[Document],
    ) -> None:
        for index, document in enumerate(documents):
            metadata = document.metadata

            if metadata.get("chunk_type") != "child":
                raise ValueError(
                    f"Document {index} is not a child chunk"
                )

            if not metadata.get("child_id"):
                raise ValueError(
                    f"Document {index} has no child_id"
                )

            if not metadata.get("parent_id"):
                raise ValueError(
                    f"Document {index} has no parent_id"
                )