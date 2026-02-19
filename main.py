from __future__ import annotations

import base64
from datetime import datetime, timezone
from typing import Any
import threading
import os
import io
import wave

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from grammar_analyzer import analyze_text
from memory_manager import MemoryManager
from speech_to_text import SpeechToTextEngine
from story_engine import StoryEngine
from tts_engine import TTSEngine


class InitSessionResponse(BaseModel):
    session_id: str
    session: dict[str, Any]


class TurnResponse(BaseModel):
    session_id: str
    transcript: str
    npc_reply: str
    feedback: dict[str, Any]
    story_progress: int
    xp: int
    npc_audio_base64: str


app = FastAPI(title="LingoQuest Offline API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

memory = MemoryManager(memory_dir="memory")
story_engine = StoryEngine(model_name="llama3.1:8b")

_stt_engine: SpeechToTextEngine | None = None
_tts_engine: TTSEngine | None = None
_stt_lock = threading.Lock()
_tts_lock = threading.Lock()


def get_stt_engine() -> SpeechToTextEngine:
    global _stt_engine
    if _stt_engine is None:
        with _stt_lock:
            if _stt_engine is None:
                stt_language = os.getenv("STT_LANGUAGE", "en").strip().lower() or "en"
                stt_model_size = os.getenv("STT_MODEL_SIZE", "small.en").strip() or "small.en"
                stt_compute_type = os.getenv("STT_COMPUTE_TYPE", "int8").strip() or "int8"
                stt_hotwords = os.getenv("STT_HOTWORDS", "LingoQuest,Elarion,traveler")
                _stt_engine = SpeechToTextEngine(
                    model_size=stt_model_size,
                    device="auto",
                    compute_type=stt_compute_type,
                    language=stt_language,
                    hotwords=stt_hotwords,
                )
    return _stt_engine


def get_tts_engine() -> TTSEngine:
    global _tts_engine
    if _tts_engine is None:
        with _tts_lock:
            if _tts_engine is None:
                tts_model = os.getenv("TTS_MODEL_NAME", "tts_models/en/ljspeech/tacotron2-DDC").strip()
                _tts_engine = TTSEngine(model_name=tts_model)
    return _tts_engine


@app.get("/health")
def health() -> dict[str, Any]:
    ollama_ok, ollama_msg = story_engine.check_ollama_ready()
    return {
        "status": "ok",
        "ollama_ready": ollama_ok,
        "ollama_message": ollama_msg,
        "stt_loaded": _stt_engine is not None,
        "tts_loaded": _tts_engine is not None,
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/session/init", response_model=InitSessionResponse)
def init_session(session_id: str | None = Form(default=None)) -> InitSessionResponse:
    sid, state = memory.create_session(session_id=session_id)
    return InitSessionResponse(session_id=sid, session=state)


def _calc_xp_gain(feedback: dict[str, Any], transcript: str) -> int:
    grammar = int(feedback.get("grammar_score", 0))
    fluency = int(feedback.get("fluency_score", 0))
    word_bonus = min(8, len(transcript.split()) // 3)
    return max(3, (grammar + fluency) // 20 + word_bonus)


def _next_story_progress(current: int, fluency_score: int, turns_count: int) -> int:
    bump = 1 if (turns_count % 2 == 0 and fluency_score >= 55) else 0
    return min(6, current + bump)


def _silent_wav_bytes(duration_seconds: float = 0.2, sample_rate: int = 22050) -> bytes:
    frame_count = max(1, int(duration_seconds * sample_rate))
    pcm_silence = b"\x00\x00" * frame_count
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_silence)
    return buf.getvalue()


@app.post("/session/{session_id}/turn", response_model=TurnResponse)
def process_turn(
    session_id: str,
    audio: UploadFile = File(...),
    force_cefr: str | None = Form(default=None),
) -> TurnResponse:
    if not audio.filename:
        raise HTTPException(status_code=400, detail="Audio file missing.")

    session = memory.load_session(session_id)
    audio_bytes = audio.file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio content is empty.")

    try:
        stt_engine = get_stt_engine()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"STT initialization failed: {exc}") from exc

    try:
        stt_result = stt_engine.transcribe_audio(audio_bytes)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Speech transcription failed: {exc}") from exc
    transcript = stt_result["text"].strip()
    if not transcript:
        raise HTTPException(status_code=422, detail="No speech recognized from audio.")

    try:
        feedback = analyze_text(
            transcript,
            pronunciation=stt_result.get("pronunciation"),
            fluency_timing=stt_result.get("fluency_timing"),
            previous_cefr=str(session.get("cefr_level", "A2")),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Language analysis failed: {exc}") from exc
    if force_cefr:
        feedback["cefr_level"] = force_cefr

    try:
        npc_reply = story_engine.generate_reply(
            user_text=transcript,
            cefr_level=feedback["cefr_level"],
            story_progress=int(session.get("story_progress", 1)),
            conversation_history=session.get("conversation_history", []),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"NPC generation failed: {exc}") from exc

    try:
        tts_engine = get_tts_engine()
        npc_audio_bytes = tts_engine.synthesize(npc_reply)
    except Exception:
        # Keep gameplay responsive even when local TTS model files are missing.
        npc_audio_bytes = _silent_wav_bytes()

    conversation_history = list(session.get("conversation_history", []))
    conversation_history.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user": transcript,
            "npc": npc_reply,
            "feedback_summary": feedback.get("feedback", ""),
        }
    )

    fluency_scores = list(session.get("fluency_scores", []))
    fluency_scores.append(int(feedback.get("fluency_score", 0)))

    common_errors = list(session.get("common_errors", []))
    common_errors.extend(feedback.get("common_errors", []))

    xp_gain = _calc_xp_gain(feedback, transcript)
    new_story_progress = _next_story_progress(
        int(session.get("story_progress", 1)),
        int(feedback.get("fluency_score", 0)),
        len(conversation_history),
    )

    updated = {
        "cefr_level": feedback.get("cefr_level", session.get("cefr_level", "A2")),
        "fluency_scores": fluency_scores,
        "common_errors": common_errors[-30:],
        "story_progress": new_story_progress,
        "conversation_history": conversation_history,
        "xp": int(session.get("xp", 0)) + xp_gain,
    }
    updated = memory.save_session(session_id, updated)

    return TurnResponse(
        session_id=session_id,
        transcript=transcript,
        npc_reply=npc_reply,
        feedback=feedback,
        story_progress=int(updated["story_progress"]),
        xp=int(updated["xp"]),
        npc_audio_base64=base64.b64encode(npc_audio_bytes).decode("ascii"),
    )
