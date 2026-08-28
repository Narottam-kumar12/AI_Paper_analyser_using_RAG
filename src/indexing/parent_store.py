import json
from pathlib import Path

from langchain_core.documents import Document


class ParentDocumentStore:
    def __init__(
        self,
        storage_path: str | Path,
    ) -> None:
        self.storage_path = Path(storage_path)
        self._parents: dict[str, Document] | None = None

    def save(
        self,
        parents: dict[str, Document],
    ) -> None:
        self.storage_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        serialized_parents = {
            parent_id: {
                "page_content": document.page_content,
                "metadata": document.metadata,
            }
            for parent_id, document in parents.items()
        }

        with self.storage_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                serialized_parents,
                file,
                indent=2,
                ensure_ascii=False,
            )

        self._parents = parents

    def load(self) -> dict[str, Document]:
        if self._parents is not None:
            return self._parents

        if not self.storage_path.exists():
            raise FileNotFoundError(
                f"Parent store not found: {self.storage_path}"
            )

        with self.storage_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            serialized_parents = json.load(file)

        self._parents = {
            parent_id: Document(
                page_content=data["page_content"],
                metadata=data["metadata"],
            )
            for parent_id, data in serialized_parents.items()
        }

        return self._parents

    def get(
        self,
        parent_id: str,
    ) -> Document | None:
        parents = self.load()
        return parents.get(parent_id)

    def get_many(
        self,
        parent_ids: list[str],
    ) -> list[Document]:
        parents = self.load()

        return [
            parents[parent_id]
            for parent_id in parent_ids
            if parent_id in parents
        ]