"""JSON persistence layer for LingoQuest.

This module stores conversation sessions, message history, and turn feedback in a
single local JSON file for fully offline operation without SQLite.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List


@dataclass
class Message:
    role: str
    content: str


class MemoryDatabase:
    """Simple JSON-backed memory for sessions and conversations."""

    def __init__(self, db_path: str = "lingoquest_memory.json") -> None:
        self.db_path = Path(db_path)
        self._lock = Lock()
        self._initialize()

    def _initialize(self) -> None:
        if not self.db_path.exists():
            initial = {
                "next_session_id": 1,
                "sessions": {},
                "messages": {},
                "feedback": {},
            }
            self.db_path.write_text(json.dumps(initial, indent=2), encoding="utf-8")

    def _read(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(self.db_path.read_text(encoding="utf-8"))

    def _write(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            self.db_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def create_session(self, initial_cefr: str = "A2") -> int:
        data = self._read()
        session_id = int(data["next_session_id"])
        data["next_session_id"] = session_id + 1

        now = datetime.now(tz=timezone.utc).isoformat()
        data["sessions"][str(session_id)] = {
            "id": session_id,
            "created_at": now,
            "cefr_level": initial_cefr,
        }
        data["messages"][str(session_id)] = []
        data["feedback"][str(session_id)] = []
        self._write(data)
        return session_id

    def get_session(self, session_id: int) -> Dict[str, Any] | None:
        data = self._read()
        return data["sessions"].get(str(session_id))

    def set_cefr_level(self, session_id: int, cefr_level: str) -> None:
        data = self._read()
        key = str(session_id)
        if key in data["sessions"]:
            data["sessions"][key]["cefr_level"] = cefr_level
            self._write(data)

    def add_message(self, session_id: int, role: str, content: str) -> None:
        data = self._read()
        key = str(session_id)
        now = datetime.now(tz=timezone.utc).isoformat()

        if key not in data["messages"]:
            data["messages"][key] = []

        data["messages"][key].append(
            {
                "role": role,
                "content": content,
                "created_at": now,
            }
        )
        self._write(data)

    def get_messages(self, session_id: int, limit: int = 20) -> List[Message]:
        data = self._read()
        key = str(session_id)
        rows = data["messages"].get(key, [])[-limit:]
        return [Message(role=r["role"], content=r["content"]) for r in rows]

    def add_feedback(self, session_id: int, turn_index: int, payload: Dict[str, Any]) -> None:
        data = self._read()
        key = str(session_id)
        now = datetime.now(tz=timezone.utc).isoformat()

        if key not in data["feedback"]:
            data["feedback"][key] = []

        data["feedback"][key].append(
            {
                "turn_index": turn_index,
                "payload": payload,
                "created_at": now,
            }
        )
        self._write(data)

    def get_turn_count(self, session_id: int) -> int:
        data = self._read()
        key = str(session_id)
        return sum(1 for msg in data["messages"].get(key, []) if msg.get("role") == "user")
