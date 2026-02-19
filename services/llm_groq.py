from groq import Groq
from config.settings import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)

def call_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
    messages=[
            {"role": "system", "content": prompt}
        ]
    )
    return response.choices[0].message.content
