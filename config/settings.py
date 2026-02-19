import os
from dotenv import load_dotenv

load_dotenv()

# Support legacy typo while preferring the correct key name.
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY") or os.getenv("LEVENLABS_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")

SAMPLE_RATE = 16000
DEFAULT_VOICE_ID = ELEVENLABS_VOICE_ID
