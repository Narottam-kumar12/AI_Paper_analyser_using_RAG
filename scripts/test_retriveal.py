from pathlib import Path

from src.indexing.embeddings import NVIDIAEmbeddingProvider
from src.indexing.parent_store import ParentDocumentStore
from src.indexing.vector_store import ChildVectorStore
from src.utils.config_loader import load_config


def main() -> None:
    config = load_config()

    embedding_provider = NVIDIAEmbeddingProvider()

    vector_store = ChildVectorStore(
        embeddings=embedding_provider.get_embeddings(),
        index_path=config["paths"]["faiss_index"],
    )

    parent_store = ParentDocumentStore(
        Path(config["paths"]["metadata"])
        / "parent_documents.json"
    )

    query = (
        "What machine learning algorithms are used "
        "for Twitter sentiment analysis?"
    )

    child_top_k = config["retrieval"]["child_top_k"]

    matching_children = vector_store.search(
        query=query,
        top_k=child_top_k,
    )

    print(f"Retrieved children: {len(matching_children)}")

    unique_parent_ids = list(
        dict.fromkeys(
            child.metadata["parent_id"]
            for child in matching_children
        )
    )

    parent_top_k = config["retrieval"]["parent_top_k"]
    selected_parent_ids = unique_parent_ids[:parent_top_k]

    parents = parent_store.get_many(
        selected_parent_ids
    )

    print(f"Unique parents: {len(parents)}")

    for index, parent in enumerate(parents, start=1):
        metadata = parent.metadata

        print(f"\n--- Parent {index} ---")
        print(f"Paper: {metadata.get('file_name')}")
        print(f"Page: {metadata.get('page_number')}")
        print(parent.page_content[:500])


if __name__ == "__main__":
    main()