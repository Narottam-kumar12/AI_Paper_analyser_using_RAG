import os

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings


load_dotenv()

api_key = os.getenv("NVIDIA_API_KEY")

if not api_key:
    raise ValueError("NVIDIA_API_KEY is missing from the .env file")


embeddings = NVIDIAEmbeddings(
    model="nvidia/nemotron-3.5-embed-1b",
    api_key=api_key,
)

vector = embeddings.embed_query(
    "The customer has not received their order."
)

print("Embedding dimension:", len(vector))
print("First five values:", vector[:5])