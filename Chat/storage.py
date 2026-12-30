"""Lokale Chatdatei. Dieses Modul verwendet kein Modell und keine GPU."""
from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChatStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.path = self.directory / "chats.json"
        self.chats: list[dict] = []
        self.warning = ""
        if self.path.exists():
            try:
                value = json.loads(self.path.read_text(encoding="utf-8"))
                if value.get("version") != 1 or not isinstance(value.get("chats"), list):
                    raise ValueError("Unbekanntes Chatformat")
                for chat in value["chats"]:
                    if not isinstance(chat.get("id"), str) or not isinstance(chat.get("title"), str):
                        raise ValueError("Ungueltiger Chat")
                    if "image" in chat and not isinstance(chat["image"], str):
                        raise ValueError("Ungueltiger Bildpfad im Chat")
                    if not isinstance(chat.get("messages"), list):
                        raise ValueError("Ungueltige Nachrichtenliste")
                    for message in chat["messages"]:
                        if "image" in message and not isinstance(message["image"], str):
                            raise ValueError("Ungueltiger Bildpfad in Nachricht")
                        if message.get("role") not in ("user", "assistant") or not isinstance(message.get("content"), str):
                            raise ValueError("Ungueltige Nachricht")
                        if not isinstance(message.get("id"), str):
                            raise ValueError("Nachrichten-ID fehlt")
                        if message.get("status") == "generating":
                            message["status"] = "interrupted"
                self.chats = value["chats"]
            except (OSError, ValueError, TypeError, AttributeError) as error:
                # Preserve the original file rather than silently replacing history.
                raise ValueError(f"Der gespeicherte Chatverlauf konnte nicht geladen werden: {error}") from error

    def new_chat(self) -> dict:
        chat = {"id": uuid.uuid4().hex, "title": "Neuer Chat", "created": now(),
                "updated": now(), "messages": []}
        self.chats.insert(0, chat)
        return chat

    def get(self, chat_id: str) -> dict:
        return next(chat for chat in self.chats if chat["id"] == chat_id)

    def add(self, chat_id: str, role: str, content: str, status: str = "complete") -> dict:
        chat = self.get(chat_id)
        message = {"id": uuid.uuid4().hex, "role": role, "content": content, "status": status}
        chat["messages"].append(message)
        chat["updated"] = now()
        if role == "user" and chat["title"] == "Neuer Chat":
            title = " ".join(content.split())
            chat["title"] = title[:45] + ("…" if len(title) > 45 else "")
        return message

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".chats-", suffix=".json", dir=self.directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump({"version": 1, "chats": self.chats}, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def make_prompt(messages: list[dict]) -> str:
    """Keep recent turns; the C++ backend applies the model's actual token limit."""
    lines = []
    for message in messages[-12:]:
        if not message["content"].strip():
            continue
        label = "Frage" if message["role"] == "user" else "Antwort"
        lines.append(f"{label}: {message['content']}")
    lines.append("Antwort:")
    result = "\n".join(lines)
    # Protocol limit is 64 KiB of UTF-8. Retain the newest conversation text.
    raw = result.encode("utf-8")
    if len(raw) > 60000:
        result = raw[-60000:].decode("utf-8", errors="ignore")
    return result
