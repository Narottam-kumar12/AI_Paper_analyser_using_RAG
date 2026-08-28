import os

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import NVIDIARerank


load_dotenv()

reranker = NVIDIARerank(
    api_key=os.environ["NVIDIA_API_KEY"]
)

models = reranker.get_available_models()

print("RERANKER MODELS")

for model in models:
    print(model.id)