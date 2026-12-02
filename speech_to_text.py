from __future__ import annotations

import tempfile
from typing import Any

from faster_whisper import WhisperModel


class SpeechToTextEngine:
    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "auto",
        compute_type: str = "int8",
        language: str = "en",
        hotwords: str | None = None,
    ) -> None:
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        # Default to English for this app; set STT_LANGUAGE=auto to restore detection.
        self.language = language
        self.hotwords = hotwords

    def _run_transcribe(
        self,
        audio_path: str,
        language_arg: str | None,
        beam_size: int,
        best_of: int,
    ) -> tuple[dict[str, Any], list[dict[str, float | str]]]:
        base_kwargs: dict[str, Any] = {
            "beam_size": beam_size,
            "best_of": best_of,
            "temperature": [0.0, 0.2],
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 450, "speech_pad_ms": 280},
            "word_timestamps": True,
            "language": language_arg,
            "condition_on_previous_text": False,
            "initial_prompt": "Casual spoken English conversation." if language_arg == "en" else None,
            "hotwords": self.hotwords,
        }

        # Compatibility fallbacks for different faster-whisper versions.
        attempts = [
            dict(base_kwargs),
            {k: v for k, v in base_kwargs.items() if k != "hotwords"},
            {
                k: v
                for k, v in base_kwargs.items()
                if k not in {"hotwords", "vad_parameters", "temperature"}
            },
            {
                k: v
                for k, v in base_kwargs.items()
                if k
                not in {
                    "hotwords",
                    "vad_parameters",
                    "temperature",
                    "initial_prompt",
                    "condition_on_previous_text",
                }
            },
        ]

        last_error: Exception | None = None
        segments = None
        info = None
        for kwargs in attempts:
            try:
                segments, info = self.model.transcribe(audio_path, **kwargs)
                last_error = None
                break
            except TypeError as exc:
                last_error = exc
                continue
        if segments is None or info is None:
            raise RuntimeError(f"STT transcribe failed due to incompatible decoder options: {last_error}")

        transcript_parts: list[str] = []
        all_word_probs: list[float] = []
        low_confidence_words: list[dict[str, Any]] = []
        word_timings: list[dict[str, float | str]] = []

        for segment in segments:
            transcript_parts.append(segment.text.strip())
            for word in segment.words or []:
                prob = float(getattr(word, "probability", 0.0))
                token = (word.word or "").strip()
                start_time = float(word.start)
                end_time = float(word.end)
                all_word_probs.append(prob)
                if token:
                    word_timings.append({"word": token, "start": start_time, "end": end_time})
                if token and prob < 0.60:
                    low_confidence_words.append(
                        {
                            "word": token,
                            "confidence": round(prob, 3),
                            "start": round(start_time, 2),
                            "end": round(end_time, 2),
                        }
                    )

        transcript = " ".join(p for p in transcript_parts if p).strip()
        avg_conf = sum(all_word_probs) / len(all_word_probs) if all_word_probs else 0.0

        result = {
            "text": transcript,
            "language": getattr(info, "language", "unknown"),
            "language_probability": round(float(getattr(info, "language_probability", 0.0)), 3),
            "pronunciation": {
                "average_confidence": round(avg_conf, 3),
                "low_confidence_words": low_confidence_words,
            },
        }
        return result, word_timings

    def transcribe_audio(self, audio_bytes: bytes) -> dict[str, Any]:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()

            language_arg = None if self.language == "auto" else self.language
            primary_result, word_timings = self._run_transcribe(
                audio_path=tmp.name,
                language_arg=language_arg,
                beam_size=8,
                best_of=5,
            )

            # Retry with stronger beam search when confidence is weak or text is too short.
            low_conf = float(primary_result["pronunciation"]["average_confidence"]) < 0.62
            short_text = len(primary_result["text"].split()) <= 2
            if low_conf or short_text:
                retry_result, retry_word_timings = self._run_transcribe(
                    audio_path=tmp.name,
                    language_arg=language_arg,
                    beam_size=12,
                    best_of=8,
                )
                if float(retry_result["pronunciation"]["average_confidence"]) >= float(
                    primary_result["pronunciation"]["average_confidence"]
                ):
                    primary_result = retry_result
                    word_timings = retry_word_timings

        pauses: list[dict[str, float]] = []
        total_pause = 0.0
        long_pause_count = 0

        for i in range(1, len(word_timings)):
            prev_end = float(word_timings[i - 1]["end"])
            curr_start = float(word_timings[i]["start"])
            gap = curr_start - prev_end
            if gap >= 0.35:
                pauses.append({"start": round(prev_end, 2), "end": round(curr_start, 2), "gap": round(gap, 2)})
                total_pause += gap
                if gap >= 1.0:
                    long_pause_count += 1

        if word_timings:
            first_start = float(word_timings[0]["start"])
            last_end = float(word_timings[-1]["end"])
            total_window = max(0.01, last_end - first_start)
            speech_rate_wpm = (len(word_timings) / total_window) * 60.0
            pause_ratio = total_pause / total_window
            max_pause = max((float(p["gap"]) for p in pauses), default=0.0)
            avg_pause = (total_pause / len(pauses)) if pauses else 0.0
        else:
            speech_rate_wpm = 0.0
            pause_ratio = 0.0
            max_pause = 0.0
            avg_pause = 0.0

        return {
            **primary_result,
            "fluency_timing": {
                "pause_count": len(pauses),
                "long_pause_count": long_pause_count,
                "average_pause_seconds": round(avg_pause, 2),
                "max_pause_seconds": round(max_pause, 2),
                "pause_ratio": round(pause_ratio, 3),
                "speech_rate_wpm": round(speech_rate_wpm, 1),
                "pauses": pauses[:20],
            },
        }
