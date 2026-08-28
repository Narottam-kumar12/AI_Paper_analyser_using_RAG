from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

from src.indexing.chunker import ParentChildChunker
from src.indexing.parent_store import ParentDocumentStore


PDF_PATH = Path("data/raw/SentimentProjec45.pdf")
PARENT_STORE_PATH = Path(
    "storage/metadata/parent_documents.json"
)


def main() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Place a PDF at: {PDF_PATH}"
        )

    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    for document in documents:
       source = document.metadata.get("source", "unknown")

       zero_based_page = document.metadata.get("page", 0)

       document.metadata = {
           "source": source,
           "paper_id": Path(source).stem,
           "page": zero_based_page,
          "page_number": zero_based_page + 1,
           "page_label": document.metadata.get(
               "page_label",
               str(zero_based_page + 1),
            ),
            "total_pages": document.metadata.get("total_pages"),
        }

    print(f"PDF pages loaded: {len(documents)}")

    chunker = ParentChildChunker(
        parent_chunk_size=2000,
        parent_chunk_overlap=200,
        child_chunk_size=500,
        child_chunk_overlap=75,
    )

    result = chunker.split_documents(documents)

    parent_store = ParentDocumentStore(
        PARENT_STORE_PATH
    )
    parent_store.save(result.parents)

    print(f"Parent chunks: {len(result.parents)}")
    print(f"Child chunks: {len(result.children)}")
    print(f"Parent store: {PARENT_STORE_PATH}")

    if result.children:
        first_child = result.children[0]

        print("\nFirst child metadata:")
        print(first_child.metadata)

        parent_id = first_child.metadata["parent_id"]
        matched_parent = result.parents[parent_id]

        print("\nChild content:")
        print(first_child.page_content[:300])

        print("\nCorresponding parent content:")
        print(matched_parent.page_content[:600])


if __name__ == "__main__":
    main()