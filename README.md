# Conversational Language learning AI agent

Conversational Language learning AI agent is a fully local, speech-based AI language learning adventure game. You speak into your microphone, the app transcribes and analyzes your speech offline, then an in-character NPC (Nyra) responds in a fantasy storyline set in the town of **Conversational Language learning AI agent**.

## 1) Folder Structure

```text
Conversational Language learning AI agent/
├── main.py                # FastAPI backend (orchestration API)
├── story_engine.py        # Ollama NPC storytelling module
├── grammar_analyzer.py    # Grammar/fluency/CEFR/vocab/pronunciation analysis
├── speech_to_text.py      # faster-whisper transcription + word confidence extraction
├── tts_engine.py          # Coqui TTS synthesis for NPC speech
├── database.py            # JSON file session + memory persistence
├── streamlit_app.py       # Streamlit frontend UI
├── requirements.txt       # Python dependencies
├── generated_audio/       # Auto-created folder for TTS wav files
└── Conversational Language learning AI agent_memory.json # Auto-created JSON memory store
```

## 2) Architecture Overview

- **Frontend**: Streamlit (`streamlit_app.py`)
- **Backend**: FastAPI (`main.py`)
- **STT (offline)**: faster-whisper (`speech_to_text.py`)
- **TTS (offline)**: Coqui TTS (`tts_engine.py`)
- **Local LLM**: Ollama chat API (`story_engine.py`)
- **Memory**: JSON file (`database.py`)
- **Network policy**: Localhost only; no external paid APIs

## 3) Installation

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed locally
- Microphone access for browser/Streamlit

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 4) Ollama Model Setup (Example)

Pull a local model (example: Llama 3.1 8B):

```bash
ollama pull llama3.1:8b
```

Validate:

```bash
ollama list
```

Optional quick test:

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "llama3.1:8b",
  "stream": false,
  "messages": [{"role":"user","content":"Hello from Conversational Language learning AI agent"}]
}'
```

## 5) Run the App

Start backend:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

In another terminal:

```bash
streamlit run streamlit_app.py --server.port 8501
```

Open your browser at:

- http://localhost:8501

## 6) Complete Feature Coverage

### Speech Input + Transcription
- `streamlit_app.py` uses `st.audio_input` (live microphone capture).
- Audio is posted to FastAPI endpoint `/session/{session_id}/turn`.
- `speech_to_text.py` transcribes speech with faster-whisper locally.

### Analysis Output
`grammar_analyzer.py` returns structured feedback including:
- Grammar score + actionable notes
- Fluency score + filler-word observations
- CEFR estimate (A1-C1)
- Vocabulary improvement suggestions (adaptive by CEFR)
- Pronunciation confidence summary using Whisper word probabilities
- Low-confidence words list

### NPC Story Engine
- `story_engine.py` sends chat context to Ollama local API.
- NPC remains in character as **Nyra**.
- Story progresses gradually by turn index.
- Every response includes an open-ended question.
- NPC never directly corrects grammar.

### Separate Feedback Panel
- Streamlit right column shows private feedback panel, distinct from NPC dialogue.
- NPC transcript and correction feedback are intentionally separated.

### NPC Voice (TTS)
- `tts_engine.py` generates local WAV files with Coqui TTS.
- Backend returns base64 audio; frontend plays it inline.

## 7) Example System Prompts

### NPC Story Engine System Prompt

```text
You are Nyra, a friendly yet mysterious guide in the fantasy town of Conversational Language learning AI agent.
The user is a traveler learning the local language.
Stay in character at all times.
Progress the story gradually and reference prior events when possible.
Ask at least one open-ended question in every response.
Never directly correct grammar or pronunciation.
Target language complexity for CEFR {level}.
Response length must be 3 to 6 sentences.
```

### Grammar Analyzer Prompt (Optional future LLM mode)

```text
You are a strict but supportive language coach.
Given a learner transcript and pronunciation confidence map, return JSON with:
- grammar_feedback: list of concise actionable suggestions
- fluency_feedback: list
- estimated_cefr: A1/A2/B1/B2/C1
- vocabulary_improvements: list of upgraded alternatives
- pronunciation: summary + low_confidence_words
Do not role-play. Do not include markdown.
```

> Current implementation uses deterministic local rules in `grammar_analyzer.py` for speed and reliability.

## 8) Session Memory Design (JSON)

Memory is persisted in `Conversational Language learning AI agent_memory.json`:

- `sessions`: keyed session metadata including creation time and CEFR
- `messages`: keyed per-session ordered user/NPC history
- `feedback`: keyed per-session list of turn analyzer payloads

Flow:
1. Frontend starts a session (`/session/start`).
2. Backend creates a session object in `sessions`.
3. Each turn appends user + NPC messages into the session list in `messages`.
4. Analysis payload is appended in `feedback`.
5. Story engine retrieves recent history (`last 10`) and turn count to continue narrative.

This enables persistent narrative continuity and level adaptation across turns.

## 9) API Endpoints

- `GET /health`
- `POST /session/start` (form field: `initial_cefr`)
- `POST /session/{session_id}/turn` (multipart audio file)

## 10) Notes for Production Hardening

- Add auth if multi-user deployment is needed.
- Pin model assets and warm-load startup checks.
- Add retry/backoff for Ollama/TTS transient failures.
- Add structured logging and metrics.
- Add unit + integration tests and CI checks.
