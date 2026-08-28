import os

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA


load_dotenv()

llm = ChatNVIDIA(
    model="nvidia/nemotron-3-nano-30b-a3b",
    api_key=os.environ["NVIDIA_API_KEY"],
    temperature=0.1,
    max_tokens=500,
)

response = llm.invoke(
    """
    Analyze the following customer-support message.

    Customer: My payment was deducted, but the order was not created.

    Return:
    1. Customer intent
    2. Sentiment
    3. Emotion
    4. Required action
    """
)

print(response.content)