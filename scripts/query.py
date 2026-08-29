from src.rag.pipeline import ResearchPaperRAGPipeline


def main() -> None:
    pipeline = ResearchPaperRAGPipeline()

    paper_id = input(
        "Enter paper ID: "
    ).strip()

    if not paper_id:
        print("Paper ID cannot be empty.")
        return

    question = input(
        "Ask a question about the research paper: "
    ).strip()

    if not question:
        print("Question cannot be empty.")
        return

    try:
        response = pipeline.query(
            question=question,
            paper_id=paper_id,
        )

    except Exception as error:
        print(f"\nPipeline failed: {error}")
        return

    print("\nANSWER\n")
    print(
        response.get(
            "answer",
            "No answer was generated.",
        )
    )

    print("\nCITATIONS\n")

    citations = response.get(
        "citations",
        [],
    )

    if not citations:
        print("No citations were used.")

    else:
        for citation in citations:
            source_id = citation.get(
                "source_id",
                "Unknown",
            )

            file_name = citation.get(
                "file_name",
                "Unknown paper",
            )

            page_number = citation.get(
                "page_number",
                "Unknown",
            )

            print(
                f"[{source_id}] "
                f"{file_name}, "
                f"page {page_number}"
            )

    print("\nRETRIEVAL DETAILS\n")

    retrieval = response.get(
        "retrieval",
        {},
    )

    retrieved_paper_id = retrieval.get(
        "paper_id",
        paper_id,
    )

    original_query = retrieval.get(
        "original_query",
        question,
    )

    expanded_queries = retrieval.get(
        "expanded_queries",
        [],
    )

    queries_executed = retrieval.get(
        "queries_executed",
        1,
    )

    parent_candidates = retrieval.get(
        "parent_candidates",
        0,
    )

    reranked_parents = retrieval.get(
        "reranked_parents",
        0,
    )

    print(
        f"Paper ID: {retrieved_paper_id}"
    )

    print(
        f"Original query: {original_query}"
    )

    print("\nExpanded queries:")

    if not expanded_queries:
        print("No expanded queries generated.")

    else:
        for index, expanded_query in enumerate(
            expanded_queries,
            start=1,
        ):
            print(
                f"{index}. {expanded_query}"
            )

    print(
        f"\nQueries executed: "
        f"{queries_executed}"
    )

    print(
        f"Parent candidates: "
        f"{parent_candidates}"
    )

    print(
        f"Reranked parents: "
        f"{reranked_parents}"
    )


if __name__ == "__main__":
    main()