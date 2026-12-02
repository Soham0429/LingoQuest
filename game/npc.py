def build_npc_prompt(scores: dict) -> str:
    if scores["grammar"] < 60 or scores["pronunciation"] < 60:
        mood = "confused"
    else:
        mood = "friendly"

    return f"""
You are a fantasy RPG NPC.
You are also a language tutor.

Mood: {mood}

Rules:
- Stay in character
- React naturally
- Correct mistakes gently
- Encourage retry if incorrect
"""
