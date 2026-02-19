from __future__ import annotations

import base64
import hashlib
import os

import requests
import streamlit as st
from PIL import UnidentifiedImageError


API_BASE_URL = os.getenv("LINGOQUEST_API_URL", "http://127.0.0.1:8000")
NPC_AVATAR_PATH = "ui/assets/npc_happy.png"

st.set_page_config(page_title="LingoQuest", page_icon="🗡️", layout="wide")
st.title("🗡️ LingoQuest")
st.caption("Offline speech RPG for language learning")


def init_backend_session() -> tuple[str | None, str | None]:
    try:
        response = requests.post(f"{API_BASE_URL}/session/init", timeout=30)
        response.raise_for_status()
        return response.json()["session_id"], None
    except requests.RequestException as exc:
        return None, str(exc)


def backend_health() -> dict:
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        return {"status": "error", "detail": str(exc)}


def _extract_error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text or response.reason
    detail = payload.get("detail")
    if isinstance(detail, str):
        return detail
    return str(payload)


def render_feedback_panel(feedback: dict, progress: str | None) -> None:
    grammar_score = int(feedback.get("grammar_score", 0))
    fluency_score = int(feedback.get("fluency_score", 0))
    cefr_level = feedback.get("cefr_level", "A1")
    vocab = feedback.get("vocabulary_improvements", []) or []
    errors = feedback.get("common_errors", []) or []
    low_words = feedback.get("pronunciation_low_confidence", []) or []
    fluency_notes = feedback.get("fluency_notes", []) or []
    fluency_timing = feedback.get("fluency_timing", {}) or {}

    m1, m2 = st.columns(2)
    with m1:
        st.metric("Grammar", f"{grammar_score}/100")
    with m2:
        st.metric("Fluency", f"{fluency_score}/100")

    st.markdown(f"**CEFR Level:** `{cefr_level}`")

    st.markdown("**What to improve**")
    if errors:
        for item in errors[:4]:
            st.write(f"- {item}")
    else:
        st.write("- No major grammar issues detected.")

    st.markdown("**Vocabulary upgrades**")
    if vocab:
        for item in vocab[:4]:
            src = item.get("from", "")
            dst = item.get("to", "")
            st.write(f"- `{src}` -> `{dst}`")
    else:
        st.write("- No vocabulary upgrades suggested yet.")

    st.markdown("**Pronunciation focus words**")
    if low_words:
        concise_rows = [
            {
                "Word": w.get("word", ""),
                "Confidence": w.get("confidence", 0.0),
            }
            for w in low_words[:8]
        ]
        st.table(concise_rows)
    else:
        st.write("No low-confidence words detected.")

    st.markdown("**Fluency (pauses)**")
    if fluency_notes:
        for note in fluency_notes[:4]:
            st.write(f"- {note}")
    else:
        st.write("- Pausing pattern looks natural.")

    if fluency_timing:
        st.caption(
            "Pause count: {0} | Long pauses: {1} | Max pause: {2}s | Speech rate: {3} wpm".format(
                fluency_timing.get("pause_count", 0),
                fluency_timing.get("long_pause_count", 0),
                fluency_timing.get("max_pause_seconds", 0.0),
                fluency_timing.get("speech_rate_wpm", 0.0),
            )
        )

    if progress:
        st.caption(progress)


if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "backend_error" not in st.session_state:
    st.session_state.backend_error = None
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None
if "last_feedback" not in st.session_state:
    st.session_state.last_feedback = None
if "last_progress" not in st.session_state:
    st.session_state.last_progress = None

health = backend_health()
backend_online = health.get("status") == "ok"
if backend_online:
    ready = "yes" if health.get("ollama_ready") else "no"
    st.info(f"Backend: online | Ollama model ready: {ready}")
    if st.session_state.session_id is None:
        session_id, init_error = init_backend_session()
        st.session_state.session_id = session_id
        st.session_state.backend_error = init_error
    if st.session_state.backend_error:
        st.error(f"Session init failed: {st.session_state.backend_error}")
else:
    st.error(f"Backend error: {health.get('detail', 'unknown error')}")
    st.session_state.backend_error = health.get("detail")

left, right = st.columns([2, 1])

with left:
    if os.path.exists(NPC_AVATAR_PATH):
        try:
            st.image(NPC_AVATAR_PATH, width=180)
        except (UnidentifiedImageError, OSError):
            st.warning("NPC avatar file is not a valid image. Skipping avatar render.")

    st.subheader("Conversation")
    for turn in st.session_state.messages:
        with st.chat_message("user"):
            st.write(turn["user"])
        with st.chat_message("assistant"):
            st.write(turn["npc"])
            npc_audio_b64 = turn.get("npc_audio_base64")
            if npc_audio_b64:
                try:
                    st.audio(base64.b64decode(npc_audio_b64), format="audio/wav")
                except Exception:
                    st.caption("Audio unavailable for this reply.")

    if st.session_state.backend_error:
        st.warning("Backend is offline. Start FastAPI on port 8000, then refresh.")
    audio = st.audio_input(
        "Record your line",
        sample_rate=16000,
        disabled=(not backend_online) or (st.session_state.session_id is None),
    )

with right:
    st.subheader("Feedback Panel")
    if st.session_state.last_feedback:
        render_feedback_panel(st.session_state.last_feedback, st.session_state.last_progress)
    else:
        st.caption("No feedback yet. Record a line to see grammar, fluency, CEFR, and pronunciation notes.")

if audio and st.session_state.session_id:
    audio_bytes = audio.read()
    if not audio_bytes:
        st.stop()

    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
    if audio_hash == st.session_state.last_audio_hash:
        st.stop()

    st.session_state.last_audio_hash = audio_hash
    files = {"audio": ("speech.wav", audio_bytes, "audio/wav")}
    try:
        response = requests.post(
            f"{API_BASE_URL}/session/{st.session_state.session_id}/turn",
            files=files,
            timeout=240,
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        st.session_state.last_audio_hash = None
        status = exc.response.status_code if exc.response is not None else "unknown"
        detail = _extract_error_detail(exc.response) if exc.response is not None else str(exc)
        if status == 422:
            st.warning(f"No usable speech recognized. {detail}")
        else:
            st.error(f"Request failed ({status}): {detail}")
    except requests.RequestException as exc:
        st.session_state.last_audio_hash = None
        st.error(f"Request failed: {exc}")
    else:
        payload = response.json()
        st.session_state.messages.append(
            {
                "user": payload["transcript"],
                "npc": payload["npc_reply"],
                "npc_audio_base64": payload.get("npc_audio_base64"),
            }
        )

        feedback = payload["feedback"]
        low_words = feedback.get("pronunciation", {}).get("low_confidence_words", [])

        st.session_state.last_feedback = {
            "grammar_score": feedback.get("grammar_score"),
            "fluency_score": feedback.get("fluency_score"),
            "cefr_level": feedback.get("cefr_level"),
            "vocabulary_improvements": feedback.get("vocabulary_improvements"),
            "common_errors": feedback.get("common_errors"),
            "fluency_notes": feedback.get("fluency_notes"),
            "fluency_timing": feedback.get("fluency_timing"),
            "pronunciation_low_confidence": low_words,
        }
        st.session_state.last_progress = f"Story Progress: {payload['story_progress']} | XP: {payload['xp']}"

        st.rerun()
