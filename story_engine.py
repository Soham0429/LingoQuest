"""Story engine that drives NPC responses with a local Ollama model."""

from __future__ import annotations

import json
from typing import Dict, List

import requests

from database import Message


class StoryEngine:
    """Handles fantasy NPC chat using Ollama local API."""

    def __init__(self, model_name: str = "llama3.1:8b", ollama_url: str = "http://localhost:11434") -> None:
        self.model_name = model_name
        self.ollama_url = ollama_url.rstrip("/")

    @staticmethod
    def _system_prompt(cefr_level: str) -> str:
        return (
            "You are Nyra, a friendly yet mysterious guide in the fantasy town of LingoQuest. "
            "The user is a traveler learning the local language. Stay in character at all times. "
            "Progress the story gradually and reference prior events when possible. "
            "Ask at least one open-ended question in every response. "
            "Never directly correct grammar or pronunciation. "
            f"Target language complexity for CEFR {cefr_level}. "
            "Response length must be 3 to 6 sentences."
        )

    def generate_reply(self, user_text: str, history: List[Message], cefr_level: str, turn_index: int) -> str:
        messages: List[Dict[str, str]] = [{"role": "system", "content": self._system_prompt(cefr_level)}]

        story_state_instruction = (
            "Story pacing instruction: "
            f"This is turn {turn_index}. Reveal one small detail about LingoQuest, "
            "introduce one actionable clue, and end with an open question."
        )
        messages.append({"role": "system", "content": story_state_instruction})

        for msg in history[-10:]:
            role = "assistant" if msg.role == "npc" else msg.role
            messages.append({"role": role, "content": msg.content})

        messages.append({"role": "user", "content": user_text})

        payload = {
            "model": self.model_name,
            "stream": False,
            "messages": messages,
            "options": {
                "temperature": 0.7,
                "num_predict": 220,
            },
        }

        response = requests.post(
            f"{self.ollama_url}/api/chat",
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()

        if "message" not in data or "content" not in data["message"]:
            raise RuntimeError(f"Unexpected Ollama response: {json.dumps(data)[:500]}")

        content = data["message"]["content"].strip()
        if not content:
            raise RuntimeError("Ollama returned an empty response.")
        return content
