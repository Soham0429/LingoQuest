from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any


DEFAULT_SESSION_STATE: dict[str, Any] = {
    "cefr_level": "A2",
    "fluency_scores": [],
    "common_errors": [],
    "story_progress": 1,
    "conversation_history": [],
    "xp": 0,
}


class MemoryManager:
    """JSON-backed session memory with atomic writes and per-session locking."""

    def __init__(self, memory_dir: str = "memory") -> None:
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.Lock] = {}
        self._global_lock = threading.Lock()

    def _get_lock(self, session_id: str) -> threading.Lock:
        with self._global_lock:
            if session_id not in self._locks:
                self._locks[session_id] = threading.Lock()
            return self._locks[session_id]

    def _session_path(self, session_id: str) -> Path:
        return self.memory_dir / f"{session_id}.json"

    def _atomic_write_json(self, path: Path, payload: dict[str, Any]) -> None:
        fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                json.dump(payload, tmp_file, ensure_ascii=True, indent=2)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _coerce_state(self, data: dict[str, Any]) -> dict[str, Any]:
        state = deepcopy(DEFAULT_SESSION_STATE)
        state.update(data)
        return state

    def create_session(self, session_id: str | None = None) -> tuple[str, dict[str, Any]]:
        sid = session_id or str(uuid.uuid4())
        lock = self._get_lock(sid)
        with lock:
            path = self._session_path(sid)
            if path.exists():
                with path.open("r", encoding="utf-8") as file:
                    raw = json.load(file)
                return sid, self._coerce_state(raw)
            state = deepcopy(DEFAULT_SESSION_STATE)
            self._atomic_write_json(path, state)
            return sid, state

    def load_session(self, session_id: str) -> dict[str, Any]:
        lock = self._get_lock(session_id)
        with lock:
            path = self._session_path(session_id)
            if not path.exists():
                state = deepcopy(DEFAULT_SESSION_STATE)
                self._atomic_write_json(path, state)
                return state
            with path.open("r", encoding="utf-8") as file:
                raw = json.load(file)
            return self._coerce_state(raw)

    def save_session(self, session_id: str, data: dict[str, Any]) -> dict[str, Any]:
        lock = self._get_lock(session_id)
        with lock:
            path = self._session_path(session_id)
            payload = self._coerce_state(data)
            self._atomic_write_json(path, payload)
            return payload

    def update_session(self, session_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        current = self.load_session(session_id)
        current.update(updates)
        return self.save_session(session_id, current)
