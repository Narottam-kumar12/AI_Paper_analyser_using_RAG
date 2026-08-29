from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st


DEFAULT_API_URL = "http://127.0.0.1:8000/api/v1"


class APIError(RuntimeError):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code


def call_api(
    method: str,
    api_url: str,
    endpoint: str,
    *,
    json_body: dict[str, Any] | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    url = f"{api_url.rstrip('/')}/{endpoint.lstrip('/')}"

    try:
        response = requests.request(
            method=method,
            url=url,
            json=json_body,
            timeout=timeout,
        )
    except requests.RequestException as error:
        raise APIError(
            "Could not connect to the FastAPI server. "
            "Confirm that Uvicorn is running."
        ) from error

    try:
        payload = response.json()
    except ValueError:
        payload = {}

    if not response.ok:
        detail = payload.get(
            "detail",
            response.text or "API request failed",
        )
        raise APIError(
            str(detail),
            status_code=response.status_code,
        )

    if not isinstance(payload, dict):
        raise APIError("The API returned an unexpected response.")

    return payload


@st.cache_data(ttl=30, show_spinner=False)
def load_papers(
    api_url: str,
) -> dict[str, Any]:
    return call_api(
        method="GET",
        api_url=api_url,
        endpoint="papers",
        timeout=30,
    )


def render_evidence_items(
    title: str,
    items: list[Any] | None,
) -> None:
    if not items:
        return

    st.subheader(title)

    for item in items:
        if isinstance(item, str):
            st.markdown(f"- {item}")
            continue

        if not isinstance(item, dict):
            continue

        statement = item.get("statement", "")
        pages = item.get("pages", [])

        page_text = ""
        if pages:
            page_text = " — pages " + ", ".join(
                str(page) for page in pages
            )

        st.markdown(f"- {statement}{page_text}")


def render_analysis(
    analysis: dict[str, Any],
) -> None:
    title = analysis.get("title") or "Untitled paper"
    authors = analysis.get("authors", [])

    st.header(title)

    if authors:
        st.caption("Authors: " + ", ".join(authors))

    summary = analysis.get("executive_summary")
    if summary:
        st.subheader("Executive summary")
        st.write(summary)

    research_problem = analysis.get("research_problem")
    if research_problem:
        st.subheader("Research problem")
        st.write(research_problem)

    topics = analysis.get("topics", [])
    if topics:
        st.subheader("Topics")
        st.write(" · ".join(topics))

    render_evidence_items(
        "Objectives",
        analysis.get("objectives"),
    )

    methodology = analysis.get("methodology", {})
    if methodology:
        st.subheader("Methodology")

        research_design = methodology.get(
            "research_design"
        )
        if research_design:
            st.write(research_design)

        render_evidence_items(
            "Datasets or data sources",
            methodology.get("datasets"),
        )
        render_evidence_items(
            "Preprocessing",
            methodology.get("preprocessing_steps"),
        )
        render_evidence_items(
            "Models or methods",
            methodology.get("models_or_methods"),
        )
        render_evidence_items(
            "Evaluation metrics",
            methodology.get("evaluation_metrics"),
        )

    render_evidence_items(
        "Key findings",
        analysis.get("key_findings"),
    )
    render_evidence_items(
        "Contributions",
        analysis.get("contributions"),
    )
    render_evidence_items(
        "Limitations",
        analysis.get("limitations"),
    )
    render_evidence_items(
        "Future work",
        analysis.get("future_work"),
    )


def render_query_result(
    result: dict[str, Any],
) -> None:
    st.subheader("Answer")
    st.markdown(
        result.get("answer", "No answer was generated.")
    )

    citations = result.get("citations", [])

    st.subheader("Citations")
    if not citations:
        st.info("No citations were used.")
    else:
        citation_rows = []

        for citation in citations:
            score = citation.get("relevance_score")
            if isinstance(score, (int, float)):
                score = round(score, 4)

            citation_rows.append(
                {
                    "Source": citation.get("source_id"),
                    "Paper": citation.get("file_name"),
                    "Page": citation.get("page_number"),
                    "Score": score,
                }
            )

        st.dataframe(
            citation_rows,
            use_container_width=True,
            hide_index=True,
        )

    retrieval = result.get("retrieval", {})

    with st.expander("Retrieval details"):
        first, second, third = st.columns(3)

        first.metric(
            "Queries",
            retrieval.get("queries_executed", 0),
        )
        second.metric(
            "Parent candidates",
            retrieval.get("parent_candidates", 0),
        )
        third.metric(
            "Reranked parents",
            retrieval.get("reranked_parents", 0),
        )

        expanded_queries = retrieval.get(
            "expanded_queries",
            [],
        )

        if expanded_queries:
            st.markdown("**Expanded queries**")
            for query in expanded_queries:
                st.markdown(f"- {query}")


def initialize_state() -> None:
    defaults = {
        "query_result": None,
        "analysis_result": None,
        "selected_paper_id": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    st.set_page_config(
        page_title="AI Research Paper Analyzer",
        page_icon="📚",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        [data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 0.75rem;
            padding: 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    initialize_state()

    st.title("AI Research Paper Analyzer")
    st.caption(
        "Paper-specific question answering and structured analysis "
        "powered by NVIDIA models and parent-child RAG."
    )

    configured_api_url = os.getenv(
        "API_BASE_URL",
        DEFAULT_API_URL,
    )

    with st.sidebar:
        st.header("Connection")

        api_url = st.text_input(
            "FastAPI URL",
            value=configured_api_url,
        ).strip().rstrip("/")

        try:
            health = call_api(
                method="GET",
                api_url=api_url,
                endpoint="health",
                timeout=10,
            )
            st.success(
                f"API: {health.get('status', 'connected')}"
            )
        except APIError as error:
            st.error(str(error))
            st.stop()

        if st.button(
            "Refresh papers",
            use_container_width=True,
        ):
            load_papers.clear()
            st.rerun()

    try:
        papers_response = load_papers(api_url)
    except APIError as error:
        st.error(str(error))
        st.stop()

    papers = papers_response.get("papers", [])

    if not papers:
        st.warning(
            "No indexed papers were found. Run the ingestion "
            "script and then refresh this page."
        )
        st.stop()

    paper_lookup = {
        (
            f"{paper['paper_id']} — "
            f"{Path(paper.get('file_name', 'Unknown')).name}"
        ): paper
        for paper in papers
    }

    selected_label = st.selectbox(
        "Select a research paper",
        options=list(paper_lookup),
    )

    selected_paper = paper_lookup[selected_label]
    paper_id = selected_paper["paper_id"]

    if st.session_state.selected_paper_id != paper_id:
        st.session_state.selected_paper_id = paper_id
        st.session_state.query_result = None
        st.session_state.analysis_result = None

    ask_tab, analysis_tab, details_tab = st.tabs(
        [
            "Ask the paper",
            "Complete analysis",
            "Paper details",
        ]
    )

    with ask_tab:
        with st.form("paper_query_form"):
            question = st.text_area(
                "Question",
                placeholder=(
                    "What is the main objective of this research?"
                ),
                height=100,
            )

            submitted = st.form_submit_button(
                "Ask question",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            question = " ".join(question.split()).strip()

            if not question:
                st.warning("Enter a question first.")
            else:
                with st.spinner(
                    "Retrieving evidence and generating answer..."
                ):
                    try:
                        st.session_state.query_result = call_api(
                            method="POST",
                            api_url=api_url,
                            endpoint="query",
                            json_body={
                                "paper_id": paper_id,
                                "question": question,
                            },
                            timeout=240,
                        )
                    except APIError as error:
                        st.error(str(error))

        query_result = st.session_state.query_result
        if query_result:
            render_query_result(query_result)

    with analysis_tab:
        st.write(
            "Load an existing analysis or generate a new "
            "paper-level analysis."
        )

        load_column, generate_column = st.columns(2)

        with load_column:
            load_clicked = st.button(
                "Load saved analysis",
                use_container_width=True,
            )

        with generate_column:
            generate_clicked = st.button(
                "Generate new analysis",
                type="primary",
                use_container_width=True,
            )

        if load_clicked:
            try:
                payload = call_api(
                    method="GET",
                    api_url=api_url,
                    endpoint=f"analysis/{paper_id}",
                    timeout=30,
                )
                st.session_state.analysis_result = payload.get(
                    "analysis"
                )
            except APIError as error:
                if error.status_code == 404:
                    st.info(
                        "No saved analysis exists for this paper."
                    )
                else:
                    st.error(str(error))

        if generate_clicked:
            with st.spinner(
                "Analyzing the complete paper. This may take "
                "several minutes..."
            ):
                try:
                    payload = call_api(
                        method="POST",
                        api_url=api_url,
                        endpoint=f"analysis/{paper_id}",
                        timeout=1800,
                    )
                    st.session_state.analysis_result = payload.get(
                        "analysis"
                    )
                    st.success("Analysis completed and saved.")
                except APIError as error:
                    st.error(str(error))

        analysis_result = st.session_state.analysis_result
        if analysis_result:
            st.divider()
            render_analysis(analysis_result)

    with details_tab:
        st.subheader("Indexed-paper information")

        try:
            paper_details = call_api(
                method="GET",
                api_url=api_url,
                endpoint=f"papers/{paper_id}",
                timeout=30,
            )
            st.json(paper_details)
        except APIError as error:
            st.error(str(error))


if __name__ == "__main__":
    main()
