from collections import defaultdict

from langchain_core.documents import Document

from src.indexing.parent_store import ParentDocumentStore
from src.indexing.vector_store import ChildVectorStore


class ParentChildRetriever:
    RRF_CONSTANT = 60

    def __init__(
        self,
        vector_store: ChildVectorStore,
        parent_store: ParentDocumentStore,
        child_top_k: int = 25,
        fetch_k: int = 60,
        lambda_mult: float = 0.65,
        parent_top_k: int = 8,
    ) -> None:
        self.vector_store = vector_store
        self.parent_store = parent_store
        self.child_top_k = child_top_k
        self.fetch_k = fetch_k
        self.lambda_mult = lambda_mult
        self.parent_top_k = parent_top_k

    def retrieve(
        self,
        query: str,
        paper_id: str,
    ) -> list[Document]:
        return self.retrieve_multiple(
            queries=[query],
            paper_id=paper_id,
        )

    def retrieve_multiple(
        self,
        queries: list[str],
        paper_id: str,
    ) -> list[Document]:
        paper_id = paper_id.strip()
        cleaned_queries = self._clean_queries(queries)

        if not paper_id:
            raise ValueError("Paper ID cannot be empty")

        if not cleaned_queries:
            return []

        child_documents: dict[str, Document] = {}

        child_scores: dict[str, float] = defaultdict(
            float
        )

        child_query_matches: dict[
            str,
            set[str],
        ] = defaultdict(set)

        for query in cleaned_queries:
            results = self.vector_store.search(
                query=query,
                top_k=self.child_top_k,
                fetch_k=self.fetch_k,
                lambda_mult=self.lambda_mult,
                paper_id=paper_id,
            )

            for rank, child in enumerate(
                results,
                start=1,
            ):
                # Defensive check.
                if (
                    child.metadata.get("paper_id")
                    != paper_id
                ):
                    continue

                child_id = child.metadata.get(
                    "child_id"
                )

                if not child_id:
                    continue

                child_documents[child_id] = child

                # Reciprocal Rank Fusion score.
                child_scores[child_id] += (
                    1.0
                    / (self.RRF_CONSTANT + rank)
                )

                child_query_matches[child_id].add(
                    query
                )

        ranked_child_ids = sorted(
            child_scores,
            key=child_scores.get,
            reverse=True,
        )

        parent_scores: dict[str, float] = defaultdict(
            float
        )

        parent_children: dict[
            str,
            list[str],
        ] = defaultdict(list)

        parent_queries: dict[
            str,
            set[str],
        ] = defaultdict(set)

        for child_id in ranked_child_ids:
            child = child_documents[child_id]

            parent_id = child.metadata.get(
                "parent_id"
            )

            if not parent_id:
                continue

            parent_scores[parent_id] += (
                child_scores[child_id]
            )

            parent_children[parent_id].append(
                child_id
            )

            parent_queries[parent_id].update(
                child_query_matches[child_id]
            )

        ranked_parent_ids = sorted(
            parent_scores,
            key=parent_scores.get,
            reverse=True,
        )[:self.parent_top_k]

        parent_documents = (
            self.parent_store.get_many(
                ranked_parent_ids
            )
        )

        filtered_parents: list[Document] = []

        for parent in parent_documents:
            if (
                parent.metadata.get("paper_id")
                != paper_id
            ):
                continue

            parent_id = parent.metadata.get(
                "parent_id"
            )

            if not parent_id:
                continue

            parent.metadata["retrieval_score"] = (
                parent_scores[parent_id]
            )

            parent.metadata["matched_child_ids"] = (
                parent_children[parent_id]
            )

            parent.metadata["matched_child_count"] = len(
                parent_children[parent_id]
            )

            parent.metadata["matched_query_count"] = len(
                parent_queries[parent_id]
            )

            parent.metadata["retrieved_for_paper_id"] = (
                paper_id
            )

            filtered_parents.append(parent)

        return filtered_parents

    @staticmethod
    def _clean_queries(
        queries: list[str],
    ) -> list[str]:
        cleaned_queries: list[str] = []
        seen: set[str] = set()

        for query in queries:
            cleaned = " ".join(
                query.split()
            ).strip()

            if not cleaned:
                continue

            normalized = cleaned.casefold()

            if normalized in seen:
                continue

            seen.add(normalized)
            cleaned_queries.append(cleaned)

        return cleaned_queries