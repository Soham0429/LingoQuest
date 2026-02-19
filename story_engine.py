from __future__ import annotations

import json
from typing import Any

import requests


NPC_STORY_PROMPT_EXAMPLE = """
You are Elarion, a guide in the fantasy town of LingoQuest.
Stay in character: warm, curious, slightly mysterious.
Rules:
- Keep responses 3-6 sentences.
- Never directly correct grammar.
- Move the story forward slowly according to story stage.
- Ask one open-ended question at the end.
- Match vocabulary difficulty to CEFR level.
""".strip()


class StoryEngine:
    def __init__(
        self,
        ollama_base_url: str = "http://127.0.0.1:11434",
        model_name: str = "llama3.1:8b",
        npc_name: str = "Elarion",
    ) -> None:
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.model_name = model_name
        self.npc_name = npc_name
        self.story_stages = {
            1: "Arrival at the moonlit gate of LingoQuest.",
            2: "Exploring the whispering market and meeting townsfolk.",
            3: "Investigating a missing rune from the old tower.",
            4: "Crossing the fog bridge to seek the rune keeper.",
            5: "Recovering the rune and returning to the town square.",
            6: "Celebration feast and a new mystery appears.",
        }

    def _build_system_prompt(self, cefr_level: str, story_progress: int) -> str:
        stage = self.story_stages.get(story_progress, self.story_stages[max(self.story_stages)])
        return (
            f"You are {self.npc_name}, an NPC in the fantasy town LingoQuest. "
            f"Current story stage: {stage} "
            f"Player CEFR level: {cefr_level}. "
            "Use immersive narration and dialogue. Keep output between 3 and 6 sentences. "
            "Do not provide explicit grammar correction. Ask exactly one open-ended question at the end. "
            "Stay in character at all times."
        )

    def generate_reply(
        self,
        user_text: str,
        cefr_level: str,
        story_progress: int,
        conversation_history: list[dict[str, str]],
    ) -> str:
        system_prompt = self._build_system_prompt(cefr_level=cefr_level, story_progress=story_progress)

        recent_history = conversation_history[-6:]
        messages = [{"role": "system", "content": system_prompt}]
        for turn in recent_history:
            user_msg = turn.get("user", "")
            npc_msg = turn.get("npc", "")
            if user_msg:
                messages.append({"role": "user", "content": user_msg})
            if npc_msg:
                messages.append({"role": "assistant", "content": npc_msg})
        messages.append({"role": "user", "content": user_text})

        response = requests.post(
            f"{self.ollama_base_url}/api/chat",
            json={
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.8,
                    "top_p": 0.95,
                },
            },
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()

        content = payload.get("message", {}).get("content", "").strip()
        if not content:
            return (
                "The lanterns flicker in the evening mist, and I study the road ahead with you. "
                "A courier just rushed past the fountain, clutching a torn map. "
                "If we move quickly, we may learn where the missing rune was taken. "
                "Where should we investigate first?"
            )
        return content

    def check_ollama_ready(self) -> tuple[bool, str]:
        try:
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=8)
            response.raise_for_status()
            data = response.json()
            model_names = {m.get("name", "") for m in data.get("models", [])}
            if self.model_name not in model_names:
                return False, f"Model '{self.model_name}' not found in Ollama."
            return True, "ok"
        except requests.RequestException as exc:
            return False, str(exc)

    @staticmethod
    def pretty_json(data: Any) -> str:
        return json.dumps(data, indent=2, ensure_ascii=True)
