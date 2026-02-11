"""Speech-to-text module powered by faster-whisper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from faster_whisper import WhisperModel


@dataclass
class TranscriptionResult:
    text: str
    language: str
    segments: List[Dict]
    pronunciation: Dict


class WhisperTranscriber:
    """Wrapper around faster-whisper with pronunciation confidence extraction."""

    def __init__(self, model_size: str = "base", device: str = "cpu", compute_type: str = "int8") -> None:
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe_file(self, audio_path: str) -> TranscriptionResult:
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        segments_iter, info = self.model.transcribe(
            str(path),
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
        )

        segments: List[Dict] = []
        full_text_parts: List[str] = []
        words: List[Dict] = []

        for segment in segments_iter:
            seg_words = []
            for word in segment.words or []:
                probability = float(word.probability or 0.0)
                word_obj = {
                    "word": word.word.strip(),
                    "start": float(word.start),
                    "end": float(word.end),
                    "confidence": round(probability, 3),
                }
                seg_words.append(word_obj)
                words.append(word_obj)

            segment_obj = {
                "id": segment.id,
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text.strip(),
                "avg_logprob": float(segment.avg_logprob),
                "no_speech_prob": float(segment.no_speech_prob),
                "words": seg_words,
            }
            segments.append(segment_obj)
            full_text_parts.append(segment.text.strip())

        full_text = " ".join(part for part in full_text_parts if part).strip()
        pronunciation = self._build_pronunciation_report(words)

        return TranscriptionResult(
            text=full_text,
            language=info.language,
            segments=segments,
            pronunciation=pronunciation,
        )

    @staticmethod
    def _build_pronunciation_report(words: List[Dict], low_conf_threshold: float = 0.6) -> Dict:
        if not words:
            return {
                "overall_confidence": 0.0,
                "low_confidence_words": [],
                "word_scores": [],
            }

        overall = sum(w["confidence"] for w in words) / len(words)
        low_conf = [w for w in words if w["confidence"] < low_conf_threshold]
        return {
            "overall_confidence": round(overall, 3),
            "low_confidence_words": low_conf,
            "word_scores": words,
        }
