from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

try:
    from TTS.api import TTS
except Exception:  # pragma: no cover - optional runtime dependency
    TTS = None  # type: ignore[assignment]


class TTSEngine:
    """Local Coqui TTS wrapper that returns stable WAV bytes."""

    def __init__(self, model_name: str = "tts_models/en/ljspeech/tacotron2-DDC") -> None:
        self.tts = None
        if TTS is not None:
            try:
                self.tts = TTS(model_name=model_name, progress_bar=False, gpu=False)
            except Exception:
                self.tts = None
        self._lock = threading.Lock()

    @staticmethod
    def _sanitize_text(text: str) -> str:
        cleaned = text.replace("\n", " ").strip()
        # Remove markdown artifacts and collapse whitespace for more stable synthesis.
        cleaned = re.sub(r"[`*_#]+", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned

    @staticmethod
    def _split_text(text: str, max_chars: int = 220) -> list[str]:
        if len(text) <= max_chars:
            return [text]

        parts = re.split(r"(?<=[.!?])\s+", text)
        chunks: list[str] = []
        current = ""

        for part in parts:
            candidate = (current + " " + part).strip() if current else part.strip()
            if len(candidate) <= max_chars:
                current = candidate
                continue

            if current:
                chunks.append(current)
                current = ""

            # Fallback split for very long sentence.
            while len(part) > max_chars:
                chunks.append(part[:max_chars].strip())
                part = part[max_chars:].strip()
            if part:
                current = part

        if current:
            chunks.append(current)

        return [c for c in chunks if c]

    def _tts_chunk(self, text: str) -> bytes:
        if self.tts is None:
            raise RuntimeError("Coqui TTS is not available.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            with self._lock:
                self.tts.tts_to_file(text=text, file_path=str(temp_path))
            return temp_path.read_bytes()
        finally:
            if temp_path.exists():
                temp_path.unlink()

    @staticmethod
    def _synthesize_with_macos_say(text: str) -> bytes:
        say_bin = shutil.which("say")
        afconvert_bin = shutil.which("afconvert")
        if not say_bin or not afconvert_bin:
            raise RuntimeError("No local TTS backend available (Coqui missing and macOS say/afconvert not found).")

        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as aiff_tmp:
            aiff_path = Path(aiff_tmp.name)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_tmp:
            wav_path = Path(wav_tmp.name)

        try:
            subprocess.run(
                [say_bin, "-v", "Samantha", "-r", "180", "-o", str(aiff_path), text],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [afconvert_bin, "-f", "WAVE", "-d", "LEI16@22050", "-c", "1", str(aiff_path), str(wav_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            return wav_path.read_bytes()
        finally:
            if aiff_path.exists():
                aiff_path.unlink()
            if wav_path.exists():
                wav_path.unlink()

    @staticmethod
    def _concat_wav(wavs: list[bytes]) -> bytes:
        if not wavs:
            raise RuntimeError("No audio chunks to concatenate.")
        if len(wavs) == 1:
            return wavs[0]

        out_io = io.BytesIO()
        out_wave = None

        try:
            for index, payload in enumerate(wavs):
                with wave.open(io.BytesIO(payload), "rb") as w:
                    params = w.getparams()
                    frames = w.readframes(w.getnframes())

                if index == 0:
                    out_wave = wave.open(out_io, "wb")
                    out_wave.setparams(params)
                else:
                    if out_wave is None:
                        raise RuntimeError("WAV output stream not initialized.")
                out_wave.writeframes(frames)

            if out_wave is None:
                raise RuntimeError("Failed to build WAV output.")
            out_wave.close()
            return out_io.getvalue()
        finally:
            if out_wave is not None:
                try:
                    out_wave.close()
                except Exception:
                    pass

    def synthesize(self, text: str) -> bytes:
        cleaned = self._sanitize_text(text)
        if not cleaned:
            raise RuntimeError("Empty text for synthesis.")

        if self.tts is None:
            return self._synthesize_with_macos_say(cleaned)

        chunks = self._split_text(cleaned, max_chars=220)
        wav_chunks: list[bytes] = []

        for chunk in chunks:
            last_error: Exception | None = None
            for _ in range(2):
                try:
                    wav_chunks.append(self._tts_chunk(chunk))
                    last_error = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
            if last_error is not None:
                if wav_chunks:
                    continue
                raise RuntimeError(f"Failed to synthesize chunk: {last_error}") from last_error

        if wav_chunks:
            return self._concat_wav(wav_chunks)

        # If Coqui failed for all chunks, use system offline fallback.
        return self._synthesize_with_macos_say(cleaned)
