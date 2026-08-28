import os

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from src.utils.config_loader import load_config


load_dotenv()


class NVIDIAEmbeddingProvider:
    def __init__(self) -> None:
        config = load_config()
        model_config = config["models"]["embeddings"]

        api_key = os.getenv("NVIDIA_API_KEY")

        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY is missing from the .env file"
            )

        self.model_name = model_config["model"]

        self.embeddings = NVIDIAEmbeddings(
            model=self.model_name,
            api_key=api_key,
        )

    def get_embeddings(self) -> NVIDIAEmbeddings:
        return self.embeddings

    def test_connection(self) -> int:
        vector = self.embeddings.embed_query(
            "Research paper retrieval test"
        )

        return len(vector)