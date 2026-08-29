import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from pydantic import BaseModel, Field

from src.utils.config_loader import load_config


load_dotenv()


class RewrittenQueries(BaseModel):
    queries: list[str] = Field(
        description=(
            "Alternative standalone retrieval queries"
        )
    )


class NVIDIAQueryRewriter:
    def __init__(self) -> None:
        config = load_config()
        model_config = config["models"]["query_rewriter"]

        api_key = os.getenv("NVIDIA_API_KEY")

        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY is missing from .env"
            )

        self.number_of_queries = model_config.get(
            "number_of_queries",
            3,
        )

        base_model = ChatNVIDIA(
            model=model_config["model"],
            api_key=api_key,
            temperature=model_config.get(
                "temperature",
                0.1,
            ),
            max_completion_tokens=model_config.get(
                "max_tokens",
                400,
            ),
        )

        # Prevent reasoning traces from contaminating output.
        clean_model = base_model.with_thinking_mode(
            enabled=False
        )

        # Native structured output avoids manual JSON parsing.
        self.structured_model = (
            clean_model.with_structured_output(
                RewrittenQueries
            )
        )

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
You generate alternative semantic-search queries for a
research-paper retrieval system.

Rules:
1. Do not answer the user's question.
2. Preserve the original meaning.
3. Generate exactly {number_of_queries} alternatives.
4. Make every query understandable without conversation context.
5. Do not invent authors, datasets, results, methods, or facts.
6. Use academic synonyms only when relevant.
7. Keep every query concise and suitable for vector search.
8. The research paper may belong to any academic domain.
""",
                ),
                (
                    "human",
                    """
Original question:

{question}

Generate alternative retrieval queries.
""",
                ),
            ]
        )

        self.chain = (
            self.prompt
            | self.structured_model
        )

    def rewrite(
        self,
        question: str,
    ) -> list[str]:
        question = " ".join(
            question.split()
        ).strip()

        if not question:
            return []

        try:
            result = self.chain.invoke(
                {
                    "question": question,
                    "number_of_queries":
                        self.number_of_queries,
                }
            )

        except Exception as error:
            # Query expansion is optional. The RAG pipeline can
            # still retrieve using the original question.
            print(
                "Query rewriting failed. "
                "Using the original question only. "
                f"Reason: {error}"
            )
            return []

        cleaned_queries: list[str] = []
        seen: set[str] = {
            question.casefold()
        }

        for rewritten_query in result.queries:
            cleaned = " ".join(
                rewritten_query.split()
            ).strip()

            if not cleaned:
                continue

            normalized = cleaned.casefold()

            if normalized in seen:
                continue

            seen.add(normalized)
            cleaned_queries.append(cleaned)

            if (
                len(cleaned_queries)
                >= self.number_of_queries
            ):
                break

        return cleaned_queries