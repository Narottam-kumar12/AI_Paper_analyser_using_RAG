from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class SenderType(str, Enum):
    CUSTOMER = "customer"
    AGENT = "agent"
    SYSTEM = "system"


class ChatMessage(BaseModel):
    message_id: str
    conversation_id: str
    timestamp: datetime
    sender: SenderType
    message: str = Field(min_length=1)
    agent_id: str | None = None
    customer_id: str | None = None

    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str) -> str:
        cleaned = " ".join(value.split())

        if not cleaned:
            raise ValueError("Message cannot be empty")

        return cleaned


class Conversation(BaseModel):
    conversation_id: str
    messages: list[ChatMessage]
    channel: str = "unknown"
    language: str = "en"
    status: str = "unknown"

    @field_validator("messages")
    @classmethod
    def validate_messages(
        cls,
        messages: list[ChatMessage],
    ) -> list[ChatMessage]:
        if not messages:
            raise ValueError("Conversation must contain messages")

        return sorted(messages, key=lambda item: item.timestamp)


class ConversationAnalysis(BaseModel):
    conversation_id: str
    summary: str
    topics: list[str]
    customer_intent: str
    sentiment: str
    emotions: list[str]
    customer_questions: list[str]
    action_items: list[str]
    unresolved_issues: list[str]
    urgency: str
    resolution_status: str