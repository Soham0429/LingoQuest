from elevenlabs import ElevenLabs
from config.settings import ELEVENLABS_API_KEY, DEFAULT_VOICE_ID

def speak(text: str) -> bytes:
    if not ELEVENLABS_API_KEY:
        raise RuntimeError("Missing ELEVENLABS_API_KEY in .env.")

    client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
    voice_id = DEFAULT_VOICE_ID
    if not voice_id:
        voices = client.voices.get_all().voices
        if not voices:
            raise RuntimeError("No ElevenLabs voices found on this account.")
        voice_id = voices[0].voice_id

    stream = client.text_to_speech.convert(
        voice_id=voice_id,
        text=text,
        model_id="eleven_turbo_v2_5",
        output_format="mp3_22050_32"
    )
    return b"".join(chunk for chunk in stream)
