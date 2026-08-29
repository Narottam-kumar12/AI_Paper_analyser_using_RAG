import json
from pathlib import Path

from src.analysis.paper_analyzer import ResearchPaperAnalyzer


OUTPUT_DIRECTORY = Path("data/processed/analysis")


def main() -> None:
    paper_id = input(
        "Enter paper ID: "
    ).strip()

    if not paper_id:
        print("Paper ID cannot be empty.")
        return

    analyzer = ResearchPaperAnalyzer()

    try:
        analysis = analyzer.analyze(paper_id)

    except Exception as error:
        print(f"Analysis failed: {error}")
        return

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIRECTORY / f"{paper_id}_analysis.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            analysis.model_dump(mode="json"),
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\nPAPER ANALYSIS\n")
    print(f"Title: {analysis.title}")
    print(f"Authors: {', '.join(analysis.authors)}")
    print(f"\nSummary:\n{analysis.executive_summary}")

    print("\nTopics:")

    for topic in analysis.topics:
        print(f"- {topic}")

    print("\nKey findings:")

    for finding in analysis.key_findings:
        pages = ", ".join(map(str, finding.pages))
        print(f"- {finding.statement} [pages {pages}]")

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()