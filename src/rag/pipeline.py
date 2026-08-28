from pathlib import Path
from typing import Any

from src.indexing.embeddings import NVIDIAEmbeddingProvider
from src.indexing.parent_store import ParentDocumentStore
from src.indexing.vector_store import ChildVectorStore
from src.rag.answer_generator import NVIDIAAnswerGenerator
from src.rag.reranker import NVIDIAPaperReranker
from src.rag.retriever import ParentChildRetriever
from src.utils.config_loader import load_config
from src.rag.query_rewriter import NVIDIAQueryRewriter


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

        self.retriever = ParentChildRetriever(
            vector_store=vector_store,
            parent_store=parent_store,
            child_top_k=config["retrieval"]["child_top_k"],
            parent_top_k=config["retrieval"]["parent_top_k"],
            fetch_k=config["retrieval"]["fetch_k"],
            lambda_mult=config["retrieval"]["lambda_mult"],

        )

        self.reranker = NVIDIAPaperReranker()
        self.answer_generator = NVIDIAAnswerGenerator()
        self.query_rewriter = NVIDIAQueryRewriter()
    
    def query(self, question: str) -> dict[str, Any]:
       question = question.strip()

       if not question:
          raise ValueError("Question cannot be empty")

       rewritten_queries = self.query_rewriter.rewrite(
           question
       )

       search_queries = [
           question,
           *rewritten_queries,
        ]

       parent_documents = (
           self.retriever.retrieve_multiple(
              search_queries
            )
        )

       # Always rerank against the user's original question.
       reranked_documents = self.reranker.rerank(
           query=question,
           documents=parent_documents,
        )

       response = self.answer_generator.generate(
          question=question,
          documents=reranked_documents,
       )

       response["retrieval"] = {
           "original_query": question,
           "expanded_queries": rewritten_queries,
           "queries_executed": len(search_queries),
           "parent_candidates": len(parent_documents),
           "reranked_parents": len(reranked_documents),
       }

       return response

    