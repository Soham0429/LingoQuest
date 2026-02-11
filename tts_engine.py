"""Local text-to-speech engine using Coqui TTS."""

from __future__ import annotations

import base64
from pathlib import Path
from TTS.api import TTS


class TTSEngine:
    """Synthesizes NPC speech and returns both file path and base64 audio."""

    def __init__(self, model_name: str = "tts_models/en/ljspeech/tacotron2-DDC") -> None:
        self.tts = TTS(model_name=model_name, progress_bar=False, gpu=False)
        self.output_dir = Path("generated_audio")
        self.output_dir.mkdir(exist_ok=True)

    def synthesize(self, text: str, session_id: int, turn_index: int) -> dict:
        wav_path = self.output_dir / f"session_{session_id}_turn_{turn_index}.wav"
        self.tts.tts_to_file(text=text, file_path=str(wav_path))

        with wav_path.open("rb") as f:
            audio_bytes = f.read()

        return {
            "audio_path": str(wav_path),
            "audio_base64": base64.b64encode(audio_bytes).decode("utf-8"),
            "mime_type": "audio/wav",
        }
