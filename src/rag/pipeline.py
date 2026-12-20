from pathlib import Path
from typing import Any

from src.indexing.embeddings import NVIDIAEmbeddingProvider
from src.indexing.parent_store import ParentDocumentStore
from src.indexing.vector_store import ChildVectorStore
from src.rag.answer_generator import NVIDIAAnswerGenerator
from src.rag.query_rewriter import NVIDIAQueryRewriter
from src.rag.reranker import NVIDIAPaperReranker
from src.rag.retriever import ParentChildRetriever
from src.utils.config_loader import load_config


class ResearchPaperRAGPipeline:
    def __init__(self) -> None:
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

        retrieval_config = config["retrieval"]

        self.retriever = ParentChildRetriever(
            vector_store=vector_store,
            parent_store=parent_store,
            child_top_k=retrieval_config.get(
                "child_top_k",
                25,
            ),
            fetch_k=retrieval_config.get(
                "fetch_k",
                60,
            ),
            lambda_mult=retrieval_config.get(
                "lambda_mult",
                0.65,
            ),
            parent_top_k=retrieval_config.get(
                "parent_top_k",
                8,
            ),
        )

        self.final_top_k = retrieval_config.get("final_top_k", 5)
        self.reranker = (
            NVIDIAPaperReranker()
            if retrieval_config.get("use_reranker", False)
            else None
        )
        self.answer_generator = NVIDIAAnswerGenerator()
        self.query_rewriter = NVIDIAQueryRewriter()

    def query(
        self,
        question: str,
        paper_id: str,
    ) -> dict[str, Any]:
        question = " ".join(
            question.split()
        ).strip()

        paper_id = paper_id.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        if not paper_id:
            raise ValueError("Paper ID cannot be empty")

        rewritten_queries = (
            self.query_rewriter.rewrite(
                question
            )
        )

        # Protect against a query rewriter returning one string
        # instead of a list of strings.
        if isinstance(rewritten_queries, str):
            rewritten_queries = [
                rewritten_queries
            ]

        if rewritten_queries is None:
            rewritten_queries = []

        rewritten_queries = [
            rewritten_query.strip()
            for rewritten_query in rewritten_queries
            if (
                isinstance(rewritten_query, str)
                and rewritten_query.strip()
            )
        ]

        search_queries = [
            question,
            *rewritten_queries,
        ]

        parent_documents = (
            self.retriever.retrieve_multiple(
                queries=search_queries,
                paper_id=paper_id,
            )
        )

        # Additional protection against cross-paper retrieval.
        parent_documents = [
            document
            for document in parent_documents
            if document.metadata.get("paper_id")
            == paper_id
        ]

        if not parent_documents:
            return {
                "paper_id": paper_id,
                "answer": (
                    "No relevant information was found "
                    f"in paper '{paper_id}'."
                ),
                "citations": [],
                "retrieval": {
                    "paper_id": paper_id,
                    "original_query": question,
                    "expanded_queries": rewritten_queries,
                    "queries_executed": len(
                        search_queries
                    ),
                    "parent_candidates": 0,
                    "reranked_parents": 0,
                },
            }

        # Use the optional NVIDIA reranker only when enabled.
        # The default configuration keeps the RAG pipeline working
        # without the deprecated hosted reranker endpoint.
        if self.reranker is not None:
            selected_documents = self.reranker.rerank(
                query=question,
                documents=parent_documents,
            )
        else:
            # ParentChildRetriever already returns parents in RRF rank order.
            selected_documents = parent_documents[:self.final_top_k]

        # Keep evidence scoped to the requested paper.
        reranked_documents = [
            document
            for document in selected_documents
            if document.metadata.get("paper_id") == paper_id
        ]

        if not reranked_documents:
            return {
                "paper_id": paper_id,
                "answer": (
                    "No relevant information was found "
                    f"in paper '{paper_id}'."
                ),
                "citations": [],
                "retrieval": {
                    "paper_id": paper_id,
                    "original_query": question,
                    "expanded_queries": rewritten_queries,
                    "queries_executed": len(
                        search_queries
                    ),
                    "parent_candidates": len(
                        parent_documents
                    ),
                    "reranked_parents": 0,
                },
            }

        response = self.answer_generator.generate(
            question=question,
            documents=reranked_documents,
        )

        if not isinstance(response, dict):
            response = {
                "answer": str(response),
                "citations": [],
            }

        response.setdefault("citations", [])

        response["paper_id"] = paper_id

        response["retrieval"] = {
            "paper_id": paper_id,
            "original_query": question,
            "expanded_queries": rewritten_queries,
            "queries_executed": len(search_queries),
            "parent_candidates": len(
                parent_documents
            ),
            "reranked_parents": len(
                reranked_documents
            ),
        }

        return response