import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.rag.prompts import RAG_SYSTEM_PROMPT
from src.utils.config_loader import load_config


load_dotenv()


class NVIDIAAnswerGenerator:
    CITATION_PATTERN = re.compile(r"\[S(\d+)\]")

    def __init__(self) -> None:
        config = load_config()
        generation_config = config["models"]["generation"]

        api_key = os.getenv("NVIDIA_API_KEY")

        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY is missing from .env"
            )

        self.llm = ChatNVIDIA(
            model=generation_config["model"],
            api_key=api_key,
            temperature=generation_config["temperature"],
            max_tokens=generation_config["max_tokens"],
        )

        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", RAG_SYSTEM_PROMPT),
                (
                    "human",
                    """
Answer the question by identifying relevant evidence in the
research-paper excerpts.

<question>
{question}
</question>

<context>
{context}
</context>

Important:
- The context contains retrieved sections of research papers.
- Search every supplied source before deciding information is absent.
- Cite factual statements using [S1], [S2], and so on.
- Only say the information is unavailable when none of the sources
contain evidence relevant to the question.
""",
                ),
            ]
        )

        self.chain = (
            self.prompt
            | self.llm
            | StrOutputParser()
        )

    def generate(
        self,
        question: str,
        documents: list[Document],
    ) -> dict[str, Any]:
        if not question.strip():
            raise ValueError("Question cannot be empty")

        if not documents:
            return {
                "question": question,
                "answer": (
                    "The provided research papers do not "
                    "contain enough information."
                ),
                "citations": [],
            }

        valid_documents = [
            document
            for document in documents
            if document.page_content.strip()
        ]

        if not valid_documents:
            return {
                "question": question,
                "answer": (
                    "The retrieved research-paper sections "
                    "contain no readable text."
                ),
                "citations": [],
            }

        context = self._format_context(valid_documents)

        answer = self.chain.invoke(
            {
                "question": question,
                "context": context,
            }
        )

        citations = self._extract_citations(
            answer=answer,
            documents=valid_documents,
        )

        return {
            "question": question,
            "answer": answer.strip(),
            "citations": citations,
        }

    @staticmethod
    def _format_context(
        documents: list[Document],
    ) -> str:
        context_blocks = []

        for index, document in enumerate(
            documents,
            start=1,
        ):
            metadata = document.metadata

            context_blocks.append(
                "\n".join(
                    [
                        f"[S{index}]",
                        (
                            "Paper: "
                            f"{metadata.get('file_name', 'Unknown')}"
                        ),
                        (
                            "Page: "
                            f"{metadata.get('page_number', 'Unknown')}"
                        ),
                        (
                            "Parent ID: "
                            f"{metadata.get('parent_id', 'Unknown')}"
                        ),
                        "Content:",
                        document.page_content,
                    ]
                )
            )

        return "\n\n".join(context_blocks)

    def _extract_citations(
        self,
        answer: str,
        documents: list[Document],
    ) -> list[dict[str, Any]]:
        citation_numbers = {
            int(match)
            for match in self.CITATION_PATTERN.findall(answer)
        }

        citations = []

        for citation_number in sorted(citation_numbers):
            document_index = citation_number - 1

            if not 0 <= document_index < len(documents):
                continue

            metadata = documents[document_index].metadata

            citations.append(
                {
                    "source_id": f"S{citation_number}",
                    "paper_id": metadata.get("paper_id"),
                    "file_name": metadata.get("file_name"),
                    "page_number": metadata.get("page_number"),
                    "parent_id": metadata.get("parent_id"),
                    "relevance_score": metadata.get(
                        "relevance_score"
                    ),
                }
            )

        return citations