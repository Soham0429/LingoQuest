"""FastAPI backend for LingoQuest speech-based language learning game."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from database import MemoryDatabase
from grammar_analyzer import GrammarAnalyzer
from speech_to_text import WhisperTranscriber
from story_engine import StoryEngine
from tts_engine import TTSEngine


app = FastAPI(title="LingoQuest API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


db = MemoryDatabase("lingoquest_memory.json")
transcriber = WhisperTranscriber(model_size="base", device="cpu", compute_type="int8")
grammar_analyzer = GrammarAnalyzer()
story_engine = StoryEngine(model_name="llama3.1:8b", ollama_url="http://localhost:11434")
tts_engine = TTSEngine(model_name="tts_models/en/ljspeech/tacotron2-DDC")


class SessionResponse(BaseModel):
    session_id: int
    cefr_level: str


class TurnResponse(BaseModel):
    session_id: int
    turn_index: int
    user_transcript: str
    npc_transcript: str
    feedback: Dict[str, Any]
    pronunciation: Dict[str, Any]
    tts: Dict[str, Any]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/session/start", response_model=SessionResponse)
def start_session(initial_cefr: str = Form(default="A2")) -> SessionResponse:
    if initial_cefr not in {"A1", "A2", "B1", "B2", "C1"}:
        raise HTTPException(status_code=400, detail="Invalid CEFR level")

    session_id = db.create_session(initial_cefr=initial_cefr)
    return SessionResponse(session_id=session_id, cefr_level=initial_cefr)


@app.post("/session/{session_id}/turn", response_model=TurnResponse)
async def process_turn(
    session_id: int,
    audio_file: UploadFile = File(...),
) -> TurnResponse:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    suffix = Path(audio_file.filename or "input.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        contents = await audio_file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        stt_result = transcriber.transcribe_file(tmp_path)
        if not stt_result.text.strip():
            raise HTTPException(status_code=400, detail="No speech detected")

        analysis = grammar_analyzer.analyze(stt_result.text, stt_result.pronunciation)
        estimated_cefr = analysis["metrics"]["estimated_cefr"]
        db.set_cefr_level(session_id, estimated_cefr)

        history = db.get_messages(session_id, limit=20)
        turn_index = db.get_turn_count(session_id) + 1

        npc_reply = story_engine.generate_reply(
            user_text=stt_result.text,
            history=history,
            cefr_level=estimated_cefr,
            turn_index=turn_index,
        )

        tts_payload = tts_engine.synthesize(npc_reply, session_id=session_id, turn_index=turn_index)

        db.add_message(session_id, "user", stt_result.text)
        db.add_message(session_id, "npc", npc_reply)
        db.add_feedback(session_id, turn_index, analysis)

        return TurnResponse(
            session_id=session_id,
            turn_index=turn_index,
            user_transcript=stt_result.text,
            npc_transcript=npc_reply,
            feedback=analysis,
            pronunciation=stt_result.pronunciation,
            tts=tts_payload,
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)
