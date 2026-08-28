import re

from src.models.schemas import Conversation


class ConversationPreprocessor:
    EMAIL_PATTERN = re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    PHONE_PATTERN = re.compile(
        r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b"
    )

    def preprocess(
        self,
        conversations: list[Conversation],
    ) -> list[Conversation]:
        for conversation in conversations:
            for message in conversation.messages:
                message.message = self._clean_text(message.message)

        return conversations

    def _clean_text(self, text: str) -> str:
        text = self.EMAIL_PATTERN.sub("[EMAIL]", text)
        text = self.PHONE_PATTERN.sub("[PHONE]", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    @staticmethod
    def to_transcript(conversation: Conversation) -> str:
        transcript_lines = []

        for message in conversation.messages:
            sender = message.sender.value.upper()
            timestamp = message.timestamp.isoformat()

            transcript_lines.append(
                f"[{timestamp}] {sender}: {message.message}"
            )

        return "\n".join(transcript_lines)