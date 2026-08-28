import hashlib
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class ChunkingResult:
    parents: dict[str, Document]
    children: list[Document]


class ParentChildChunker:
    def __init__(
        self,
        parent_chunk_size: int = 2000,
        parent_chunk_overlap: int = 200,
        child_chunk_size: int = 500,
        child_chunk_overlap: int = 75,
        separators: list[str] | None = None,
    ) -> None:
        separators = separators or [
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ]

        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
            separators=separators,
            length_function=len,
            keep_separator=True,
        )

        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
            separators=separators,
            length_function=len,
            keep_separator=True,
        )

    def split_documents(
        self,
        documents: list[Document],
    ) -> ChunkingResult:
        """
        Split source documents into parent and child chunks.

        Parent chunks are stored separately and supplied to the LLM.
        Child chunks are embedded and searched in FAISS.
        """
        parent_store: dict[str, Document] = {}
        child_documents: list[Document] = []

        for source_index, source_document in enumerate(documents):
            parent_documents = self.parent_splitter.split_documents(
                [source_document]
            )

            for parent_index, parent_document in enumerate(
                parent_documents
            ):
                parent_id = self._create_chunk_id(
                    chunk_type="parent",
                    content=parent_document.page_content,
                    source_index=source_index,
                    chunk_index=parent_index,
                    metadata=parent_document.metadata,
                )

                parent_metadata = {
                    **parent_document.metadata,
                    "parent_id": parent_id,
                    "chunk_type": "parent",
                    "parent_index": parent_index,
                }

                stored_parent = Document(
                    page_content=parent_document.page_content,
                    metadata=parent_metadata,
                )

                parent_store[parent_id] = stored_parent

                children = self.child_splitter.split_documents(
                    [stored_parent]
                )

                for child_index, child in enumerate(children):
                    child_id = self._create_chunk_id(
                        chunk_type="child",
                        content=child.page_content,
                        source_index=source_index,
                        chunk_index=child_index,
                        metadata={
                            **child.metadata,
                            "parent_id": parent_id,
                        },
                    )

                    child_metadata = {
                        **child.metadata,
                        "child_id": child_id,
                        "parent_id": parent_id,
                        "chunk_type": "child",
                        "child_index": child_index,
                    }

                    child_documents.append(
                        Document(
                            page_content=child.page_content,
                            metadata=child_metadata,
                        )
                    )

        return ChunkingResult(
            parents=parent_store,
            children=child_documents,
        )

    @staticmethod
    def _create_chunk_id(
        chunk_type: str,
        content: str,
        source_index: int,
        chunk_index: int,
        metadata: dict,
    ) -> str:
        source = str(
            metadata.get("source")
            or metadata.get("file_name")
            or "unknown"
        )

        page = str(
            metadata.get("page")
            or metadata.get("page_number")
            or 0
        )

        raw_identifier = (
            f"{source}|{page}|{source_index}|"
            f"{chunk_index}|{content}"
        )

        digest = hashlib.sha256(
            raw_identifier.encode("utf-8")
        ).hexdigest()[:16]

        return f"{chunk_type}_{digest}"