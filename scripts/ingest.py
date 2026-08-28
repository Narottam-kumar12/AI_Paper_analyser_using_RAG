import json
from pathlib import Path

from src.ingestion.loader import ConversationLoader
from src.ingestion.preprocessor import ConversationPreprocessor


INPUT_FILE = Path("data/sample/customer_support_chats.csv")
OUTPUT_FILE = Path("data/processed/conversations.json")


def main() -> None:
    loader = ConversationLoader()
    preprocessor = ConversationPreprocessor()

    conversations = loader.load(INPUT_FILE)
    conversations = preprocessor.preprocess(conversations)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    output_data = [
        conversation.model_dump(mode="json")
        for conversation in conversations
    ]

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(output_data, file, indent=2, ensure_ascii=False)

    print(f"Loaded conversations: {len(conversations)}")
    print(f"Output saved to: {OUTPUT_FILE}")

    for conversation in conversations:
        print(
            f"- {conversation.conversation_id}: "
            f"{len(conversation.messages)} messages"
        )


if __name__ == "__main__":
    main()