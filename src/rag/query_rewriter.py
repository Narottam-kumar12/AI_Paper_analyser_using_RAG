import os

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from pydantic import BaseModel, Field

from src.utils.config_loader import load_config


load_dotenv()


class ExpandedQueries(BaseModel):
    queries: list[str] = Field(
        description="Alternative research-paper search queries"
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

        self.number_of_queries = model_config[
            "number_of_queries"
        ]

        self.parser = PydanticOutputParser(
            pydantic_object=ExpandedQueries
        )

        self.llm = ChatNVIDIA(
            model=model_config["model"],
            api_key=api_key,
            temperature=model_config["temperature"],
            max_tokens=model_config["max_tokens"],
        )

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
You rewrite questions for research-paper retrieval.

Generate alternative semantic-search queries that improve retrieval
coverage.

Rules:
1. Preserve the user's original intent.
2. Do not answer the question.
3. Do not assume which specific methods, results or authors appear.
4. Do not invent facts or named algorithms absent from the question.
5. Add useful academic synonyms such as method, model, classifier,
   experiment, result or methodology only when relevant.
6. Make every query understandable without conversation history.
7. Return only the required structured output.
""",
                ),
                (
                    "human",
                    """
Original question:
{question}

Generate exactly {number_of_queries} alternative retrieval queries.

{format_instructions}
""",
                ),
            ]
        )

        self.chain = self.prompt | self.llm | self.parser

    def rewrite(self, question: str) -> list[str]:
        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty")

        result = self.chain.invoke(
            {
                "question": question,
                "number_of_queries": self.number_of_queries,
                "format_instructions":
                    self.parser.get_format_instructions(),
            }
        )

        unique_queries = []
        seen = {question.lower()}

        for query in result.queries:
            cleaned_query = " ".join(query.split())

            if not cleaned_query:
                continue

            normalized_query = cleaned_query.lower()

            if normalized_query in seen:
                continue

            seen.add(normalized_query)
            unique_queries.append(cleaned_query)

            if len(unique_queries) == self.number_of_queries:
                break

        return unique_queries