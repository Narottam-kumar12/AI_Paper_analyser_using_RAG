from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader

from src.indexing.chunker import ParentChildChunker
from src.indexing.embeddings import NVIDIAEmbeddingProvider
from src.indexing.parent_store import ParentDocumentStore
from src.indexing.vector_store import ChildVectorStore
from src.utils.config_loader import load_config


def load_research_papers(
    raw_directory: Path,
) -> list:
    pdf_paths = sorted(raw_directory.glob("*.pdf"))

    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDF files found in: {raw_directory}"
        )

    documents = []

    for pdf_path in pdf_paths:
        print(f"Loading: {pdf_path.name}")

        loader = PyPDFLoader(str(pdf_path))
        paper_pages = loader.load()

        for page_document in paper_pages:
            zero_based_page = page_document.metadata.get(
                "page",
                0,
            )

            page_document.metadata = {
                "source": str(pdf_path),
                "file_name": pdf_path.name,
                "paper_id": pdf_path.stem,
                "page": zero_based_page,
                "page_number": zero_based_page + 1,
                "page_label": page_document.metadata.get(
                    "page_label",
                    str(zero_based_page + 1),
                ),
                "total_pages": page_document.metadata.get(
                    "total_pages",
                    len(paper_pages),
                ),
            }

        documents.extend(paper_pages)

    return documents


def main() -> None:
    config = load_config()

    raw_directory = Path(
        config["paths"]["raw_documents"]
    )

    faiss_path = Path(
        config["paths"]["faiss_index"]
    )

    metadata_directory = Path(
        config["paths"]["metadata"]
    )

    parent_store_path = (
        metadata_directory / "parent_documents.json"
    )

    parent_config = config["chunking"]["parent"]
    child_config = config["chunking"]["child"]

    documents = load_research_papers(raw_directory)

    print(f"\nTotal PDF pages: {len(documents)}")

    chunker = ParentChildChunker(
        parent_chunk_size=parent_config["chunk_size"],
        parent_chunk_overlap=parent_config["chunk_overlap"],
        child_chunk_size=child_config["chunk_size"],
        child_chunk_overlap=child_config["chunk_overlap"],
        separators=config["chunking"]["separators"],
    )

    chunking_result = chunker.split_documents(documents)

    print(
        f"Parent chunks: {len(chunking_result.parents)}"
    )
    print(
        f"Child chunks: {len(chunking_result.children)}"
    )

    parent_store = ParentDocumentStore(
        parent_store_path
    )
    parent_store.save(chunking_result.parents)

    print(f"Parents saved: {parent_store_path}")

    embedding_provider = NVIDIAEmbeddingProvider()

    embedding_dimension = (
        embedding_provider.test_connection()
    )

    expected_dimension = config["models"][
        "embeddings"
    ]["dimensions"]

    if embedding_dimension != expected_dimension:
        raise ValueError(
            f"Expected embedding dimension "
            f"{expected_dimension}, received "
            f"{embedding_dimension}"
        )

    print(
        f"NVIDIA embedding dimension: "
        f"{embedding_dimension}"
    )

    vector_store = ChildVectorStore(
        embeddings=embedding_provider.get_embeddings(),
        index_path=faiss_path,
    )

    vector_store.build(chunking_result.children)
    vector_store.save()

    print(f"FAISS index saved: {faiss_path}")
    print("\nIngestion completed successfully")


if __name__ == "__main__":
    main()