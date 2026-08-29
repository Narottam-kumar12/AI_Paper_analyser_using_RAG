import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.rate_limiters import InMemoryRateLimiter
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.analysis.prompts import (
    CHUNK_ANALYSIS_PROMPT,
    FINAL_ANALYSIS_PROMPT,
)
from src.indexing.parent_store import ParentDocumentStore
from src.models.schemas import ChunkAnalysis, PaperAnalysis
from src.utils.config_loader import load_config


load_dotenv()


# Applied only to Gemini calls.
gemini_rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.07,
    check_every_n_seconds=0.5,
    max_bucket_size=1,
)


class ResearchPaperAnalyzer:
    def __init__(self) -> None:
        config = load_config()
        analysis_config = config["models"]["analysis"]

        nvidia_api_key = os.getenv("NVIDIA_API_KEY")
        google_api_key = os.getenv("GOOGLE_API_KEY")

        if not nvidia_api_key:
            raise ValueError(
                "NVIDIA_API_KEY is missing from the .env file"
            )

        if not google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing from the .env file"
            )

        parent_store_path = (
            Path(config["paths"]["metadata"])
            / "parent_documents.json"
        )

        self.parent_store = ParentDocumentStore(
            parent_store_path
        )

        self.chunk_parser = PydanticOutputParser(
            pydantic_object=ChunkAnalysis
        )

        self.paper_parser = PydanticOutputParser(
            pydantic_object=PaperAnalysis
        )

        # ---------------------------------------------------------
        # MAP MODEL: NVIDIA
        # Used for analyzing every parent section.
        # ---------------------------------------------------------
        nvidia_map_model = ChatNVIDIA(
            model=analysis_config["map_model"],
            api_key=nvidia_api_key,
            temperature=analysis_config.get(
                "temperature",
                0.1,
            ),
            max_completion_tokens=analysis_config.get(
                "map_max_tokens",
                1000,
            ),
        )

        # Prevent Nemotron Nano from returning long reasoning traces.
        self.map_llm = (
            nvidia_map_model.with_thinking_mode(
                enabled=False
            )
        )

        # ---------------------------------------------------------
        # REDUCE MODEL: GEMINI
        # Used for fallback and final paper aggregation.
        # ---------------------------------------------------------
        nvidia_reduce_model = ChatNVIDIA(
            model=analysis_config["reduce_model"],
            api_key=nvidia_api_key,
            temperature=analysis_config.get(
               "temperature",
                 0.1,
             ),
           max_completion_tokens=analysis_config.get(
            "reduce_max_tokens",
             4096,
          ),
         )

        self.reduce_llm = (
           nvidia_reduce_model.with_thinking_mode(
            enabled=False
        )
        )

        self.chunk_prompt = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        CHUNK_ANALYSIS_PROMPT,
                    ),
                    (
                        "human",
                        """
Paper ID: {paper_id}
Page number: {page_number}

<research_paper_excerpt>
{content}
</research_paper_excerpt>

Return the JSON object immediately.
Do not provide explanations or Markdown code blocks.

{format_instructions}
""",
                    ),
                ]
            )
        )

        self.final_prompt = (
            ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        FINAL_ANALYSIS_PROMPT,
                    ),
                    (
                        "human",
                        """
Paper ID: {paper_id}

The following JSON objects contain analyses of individual
research-paper sections. Each object includes the page number
that supports its information.

<section_analyses>
{section_analyses}
</section_analyses>

Combine them into one complete research-paper analysis.

Return the JSON object immediately.
Do not provide explanations or Markdown code blocks.

{format_instructions}
""",
                    ),
                ]
            )
        )

        # NVIDIA section-level analysis.
        self.chunk_chain = (
            self.chunk_prompt
            | self.map_llm
            | self.chunk_parser
        )

        # Gemini fallback if NVIDIA returns invalid JSON.
        self.fallback_chunk_chain = (
            self.chunk_prompt
            | self.reduce_llm
            | self.chunk_parser
        )

        # Gemini final paper-level aggregation.
        self.final_chain = (
            self.final_prompt
            | self.reduce_llm
            | self.paper_parser
        )

    def analyze(
        self,
        paper_id: str,
    ) -> PaperAnalysis:
        paper_id = paper_id.strip()

        if not paper_id:
            raise ValueError("Paper ID cannot be empty")

        documents = self._get_paper_documents(
            paper_id
        )

        if not documents:
            raise ValueError(
                f"No parent chunks found for paper: {paper_id}"
            )

        section_analyses: list[dict[str, Any]] = []
        total_documents = len(documents)

        for index, document in enumerate(
            documents,
            start=1,
        ):
            page_number = document.metadata.get(
                "page_number",
                0,
            )

            parent_id = document.metadata.get(
                "parent_id"
            )

            print(
                f"Analyzing section {index}/{total_documents} "
                f"from page {page_number} using NVIDIA..."
            )

            chunk_input = {
                "paper_id": paper_id,
                "page_number": page_number,
                "content": document.page_content,
                "format_instructions": (
                    self.chunk_parser
                    .get_format_instructions()
                ),
            }

            analysis = self._analyze_section(
                chunk_input=chunk_input,
                section_number=index,
            )

            section_analyses.append(
                {
                    "page_number": page_number,
                    "parent_id": parent_id,
                    "analysis": analysis.model_dump(
                        mode="json"
                    ),
                }
            )

        print(
            "Combining all section analyses using Gemini..."
        )

        final_input = {
            "paper_id": paper_id,
            "section_analyses": json.dumps(
                section_analyses,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "format_instructions": (
                self.paper_parser
                .get_format_instructions()
            ),
        }

        try:
            final_analysis = self.final_chain.invoke(
                final_input
            )

        except OutputParserException as error:
            raise ValueError(
                "The final Gemini model returned invalid JSON. "
                "Ensure reduce_max_tokens is at least 4096 "
                "and check FINAL_ANALYSIS_PROMPT."
            ) from error

        final_analysis.topics = (
            self._deduplicate_topics(
                final_analysis.topics,
                maximum_topics=15,
            )
        )

        # Always use the original application paper ID.
        final_analysis.paper_id = paper_id

        return final_analysis

    def _analyze_section(
        self,
        chunk_input: dict[str, Any],
        section_number: int,
    ) -> ChunkAnalysis:
        try:
            # Primary map call uses NVIDIA.
            return self.chunk_chain.invoke(
                chunk_input
            )

        except OutputParserException:
            print(
                f"Section {section_number}: NVIDIA returned "
                "invalid JSON. Retrying with Gemini..."
            )

        try:
            # Gemini is used only when NVIDIA JSON parsing fails.
            return self.fallback_chunk_chain.invoke(
                chunk_input
            )

        except OutputParserException as error:
            raise ValueError(
                f"Section {section_number}: NVIDIA and Gemini "
                "both returned invalid JSON."
            ) from error

    def _get_paper_documents(
        self,
        paper_id: str,
    ) -> list[Document]:
        parents = self.parent_store.load()

        documents = [
            document
            for document in parents.values()
            if document.metadata.get(
                "paper_id"
            ) == paper_id
        ]

        return sorted(
            documents,
            key=lambda document: (
                document.metadata.get(
                    "page_number",
                    0,
                ),
                document.metadata.get(
                    "parent_index",
                    0,
                ),
            ),
        )

    @staticmethod
    def _deduplicate_topics(
        topics: list[str],
        maximum_topics: int = 15,
    ) -> list[str]:
        unique_topics: list[str] = []
        seen: set[str] = set()

        for topic in topics:
            cleaned = " ".join(
                topic.split()
            ).strip()

            if not cleaned:
                continue

            normalized = cleaned.casefold()

            if normalized in seen:
                continue

            seen.add(normalized)
            unique_topics.append(cleaned)

            if len(unique_topics) >= maximum_topics:
                break

        return unique_topics