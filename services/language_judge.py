from services.llm_groq import call_llm
import json

def evaluate_language(transcript: str) -> dict:
    prompt = f"""
You are a language examiner.

Evaluate the spoken sentence:
"{transcript}"

Score from 0–100:
1. Grammar correctness
2. Fluency
3. Pronunciation confidence (estimated)

Return ONLY valid JSON:
{{
  "grammar": number,
  "fluency": number,
  "pronunciation": number,
  "feedback": "short explanation"
}}
"""
    response = call_llm(prompt)
    return json.loads(response)
