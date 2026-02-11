"""Streamlit frontend for LingoQuest."""

from __future__ import annotations

import base64
import json
from typing import Any, Dict

import requests
import streamlit as st

API_URL = "http://localhost:8000"


st.set_page_config(page_title="LingoQuest", page_icon="🧭", layout="wide")
st.title("🧭 LingoQuest — Speech Adventure")
st.caption("Speak with Nyra in the fantasy town of LingoQuest and get private language feedback.")

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "history" not in st.session_state:
    st.session_state.history = []


def start_new_session(cefr: str) -> None:
    response = requests.post(f"{API_URL}/session/start", data={"initial_cefr": cefr}, timeout=30)
    response.raise_for_status()
    payload = response.json()
    st.session_state.session_id = payload["session_id"]
    st.session_state.history = []


def process_audio(audio_bytes: bytes) -> Dict[str, Any]:
    files = {"audio_file": ("recording.wav", audio_bytes, "audio/wav")}
    response = requests.post(
        f"{API_URL}/session/{st.session_state.session_id}/turn",
        files=files,
        timeout=240,
    )
    response.raise_for_status()
    return response.json()


left, right = st.columns([2, 1])

with left:
    st.subheader("🎙️ Conversation")

    if st.session_state.session_id is None:
        cefr_choice = st.selectbox("Choose your starting level", ["A1", "A2", "B1", "B2", "C1"], index=1)
        if st.button("Start Quest"):
            with st.spinner("Opening your adventure in LingoQuest..."):
                start_new_session(cefr_choice)
            st.success(f"Session started (ID: {st.session_state.session_id})")

    else:
        st.info(f"Session ID: {st.session_state.session_id}")
        audio_data = st.audio_input("Record your next message")

        if audio_data is not None:
            if st.button("Send to Nyra", type="primary"):
                with st.spinner("Transcribing, analyzing, and generating NPC response..."):
                    turn = process_audio(audio_data.read())

                st.session_state.history.append(turn)

        for idx, turn in enumerate(st.session_state.history, start=1):
            with st.container(border=True):
                st.markdown(f"**🧙 Nyra (Avatar):** {'🧝‍♀️' if idx % 2 else '🧙‍♀️'}")
                st.markdown(f"**You:** {turn['user_transcript']}")
                st.markdown(f"**Nyra:** {turn['npc_transcript']}")

                tts = turn.get("tts", {})
                if tts.get("audio_base64"):
                    audio_bytes = base64.b64decode(tts["audio_base64"])
                    st.audio(audio_bytes, format=tts.get("mime_type", "audio/wav"))

with right:
    st.subheader("📊 Feedback Panel")
    if not st.session_state.history:
        st.write("Your grammar, fluency, CEFR estimate, and pronunciation feedback will appear here after each turn.")
    else:
        latest = st.session_state.history[-1]
        feedback = latest["feedback"]

        metrics = feedback["metrics"]
        st.metric("Estimated CEFR", metrics["estimated_cefr"])
        st.metric("Grammar Score", metrics["grammar_score"])
        st.metric("Fluency Score", metrics["fluency_score"])
        st.metric("Lexical Diversity", metrics["lexical_diversity"])

        st.markdown("### Grammar")
        for item in feedback.get("grammar_feedback", []):
            st.write(f"- {item}")

        st.markdown("### Fluency")
        for item in feedback.get("fluency_feedback", []):
            st.write(f"- {item}")

        st.markdown("### Vocabulary Improvements")
        for item in feedback.get("vocabulary_improvements", []):
            st.write(f"- {item}")

        pronunciation = feedback.get("pronunciation", {})
        st.markdown("### Pronunciation Confidence")
        st.write(pronunciation.get("summary", ""))
        st.progress(min(max(pronunciation.get("overall_confidence", 0.0), 0.0), 1.0))

        low_words = pronunciation.get("low_confidence_words", [])
        if low_words:
            st.markdown("Low-confidence words")
            st.code(json.dumps(low_words[:15], indent=2))
