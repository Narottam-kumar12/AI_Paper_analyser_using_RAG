import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from src.models.schemas import ChatMessage, Conversation


class ConversationLoader:
    REQUIRED_COLUMNS = {
        "message_id",
        "conversation_id",
        "timestamp",
        "sender",
        "message",
    }

    def load(self, file_path: str | Path) -> list[Conversation]:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File does not exist: {path}")

        extension = path.suffix.lower()

        if extension == ".csv":
            rows = self._load_csv(path)
        elif extension == ".json":
            rows = self._load_json(path)
        else:
            raise ValueError(
                f"Unsupported file format: {extension}. "
                "Only CSV and JSON are supported."
            )

        return self._group_conversations(rows)

    def _load_csv(self, path: Path) -> list[dict[str, Any]]:
        dataframe = pd.read_csv(path)

        missing_columns = self.REQUIRED_COLUMNS - set(dataframe.columns)

        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required columns: {missing}")

        dataframe = dataframe.where(pd.notna(dataframe), None)

        return dataframe.to_dict(orient="records")

    def _load_json(self, path: Path) -> list[dict[str, Any]]:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, list):
            raise ValueError("JSON root must be a list of messages")

        return data

    def _group_conversations(
        self,
        rows: list[dict[str, Any]],
    ) -> list[Conversation]:
        grouped_messages: dict[str, list[ChatMessage]] = defaultdict(list)
        conversation_metadata: dict[str, dict[str, str]] = {}
        errors: list[str] = []

        for row_number, row in enumerate(rows, start=1):
            try:
                message = ChatMessage(
                    message_id=str(row["message_id"]),
                    conversation_id=str(row["conversation_id"]),
                    timestamp=row["timestamp"],
                    sender=str(row["sender"]).lower(),
                    message=str(row["message"]),
                    agent_id=self._optional_string(row.get("agent_id")),
                    customer_id=self._optional_string(
                        row.get("customer_id")
                    ),
                )

                conversation_id = message.conversation_id
                grouped_messages[conversation_id].append(message)

                conversation_metadata[conversation_id] = {
                    "channel": self._optional_string(
                        row.get("channel")
                    ) or "unknown",
                    "language": self._optional_string(
                        row.get("language")
                    ) or "en",
                    "status": self._optional_string(
                        row.get("status")
                    ) or "unknown",
                }

            except (ValidationError, KeyError, ValueError) as error:
                errors.append(f"Row {row_number}: {error}")

        if errors:
            formatted_errors = "\n".join(errors)
            raise ValueError(
                f"Dataset validation failed:\n{formatted_errors}"
            )

        conversations: list[Conversation] = []

        for conversation_id, messages in grouped_messages.items():
            metadata = conversation_metadata[conversation_id]

            conversations.append(
                Conversation(
                    conversation_id=conversation_id,
                    messages=messages,
                    **metadata,
                )
            )

        return conversations

    @staticmethod
    def _optional_string(value: Any) -> str | None:
        if value is None:
            return None

        string_value = str(value).strip()

        if not string_value or string_value.lower() == "nan":
            return None

        return string_value