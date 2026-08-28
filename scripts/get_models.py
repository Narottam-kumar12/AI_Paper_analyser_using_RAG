import os

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import (
    ChatNVIDIA,
    NVIDIAEmbeddings,
)


load_dotenv()

api_key = os.getenv("NVIDIA_API_KEY")

chat = ChatNVIDIA(api_key=api_key)
embeddings = NVIDIAEmbeddings(api_key=api_key)

print("\nCHAT MODELS")
for model in chat.get_available_models():
    print(model.id)

print("\nEMBEDDING MODELS")
for model in embeddings.get_available_models():
    print(model.id)