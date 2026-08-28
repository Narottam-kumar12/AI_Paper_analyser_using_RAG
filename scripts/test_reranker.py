from pathlib import Path

from src.indexing.embeddings import NVIDIAEmbeddingProvider
from src.indexing.parent_store import ParentDocumentStore
from src.indexing.vector_store import ChildVectorStore
from src.rag.reranker import NVIDIAPaperReranker
from src.rag.retriever import ParentChildRetriever
from src.utils.config_loader import load_config


def main() -> None:
    config = load_config()

    embedding_provider = NVIDIAEmbeddingProvider()

    vector_store = ChildVectorStore(
        embeddings=embedding_provider.get_embeddings(),
        index_path=config["paths"]["faiss_index"],
    )

    parent_store_path = (
        Path(config["paths"]["metadata"])
        / "parent_documents.json"
    )

    parent_store = ParentDocumentStore(
        parent_store_path
    )

    retriever = ParentChildRetriever(
        vector_store=vector_store,
        parent_store=parent_store,
        child_top_k=config["retrieval"]["child_top_k"],
        parent_top_k=config["retrieval"]["parent_top_k"],
    )

    reranker = NVIDIAPaperReranker()

    query = (
        "Which machine learning algorithms are used "
        "for Twitter sentiment analysis?"
    )

    print(f"Query: {query}\n")

    parent_documents = retriever.retrieve(query)

    print(
        f"Parent candidates before reranking: "
        f"{len(parent_documents)}"
    )

    reranked_documents = reranker.rerank(
        query=query,
        documents=parent_documents,
    )

    print(
        f"Parents after reranking: "
        f"{len(reranked_documents)}"
    )

    for rank, document in enumerate(
        reranked_documents,
        start=1,
    ):
        metadata = document.metadata

        print(f"\n{'=' * 60}")
        print(f"Rank: {rank}")
        print(
            f"Score: "
            f"{metadata.get('relevance_score', 'N/A')}"
        )
        print(
            f"Paper: "
            f"{metadata.get('file_name', 'Unknown')}"
        )
        print(
            f"Page: "
            f"{metadata.get('page_number', 'Unknown')}"
        )
        print(
            f"Parent ID: "
            f"{metadata.get('parent_id')}"
        )
        print(
            f"Matched children: "
            f"{metadata.get('matched_child_count', 0)}"
        )
        print("\nContent:")
        print(document.page_content[:700])


if __name__ == "__main__":
    main()