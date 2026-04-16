import json
from pathlib import Path
from typing import List

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

import config


class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.file_path = Path(config.CHAT_HISTORY_DIR) / f"{session_id}.json"
        config.ensure_dirs()

    @property
    def messages(self) -> List[BaseMessage]:
        if not self.file_path.exists():
            return []
        try:
            with self.file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return messages_from_dict(data)
        except json.JSONDecodeError:
            return []

    def add_message(self, message: BaseMessage) -> None:
        all_messages = list(self.messages)
        all_messages.append(message)
        serialized = [message_to_dict(m) for m in all_messages]
        with self.file_path.open("w", encoding="utf-8") as f:
            json.dump(serialized, f, ensure_ascii=False, indent=2)

    def clear(self) -> None:
        with self.file_path.open("w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False)


def get_history(session_id: str) -> FileChatMessageHistory:
    return FileChatMessageHistory(session_id=session_id)
