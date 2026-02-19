import streamlit as st

from services.stt_whisper import transcribe_audio
from services.language_judge import evaluate_language
from services.llm_groq import call_llm
from services.tts_elevenlabs import speak
from game.npc import build_npc_prompt
from game.state import init_state

st.set_page_config("LingoQuest")
init_state(st.session_state)

st.title("🗡️ LingoQuest")

audio = st.audio_input("Speak to the NPC", sample_rate=16000)

if audio:
    audio_bytes = audio.read()

    # 1. Speech → Text
    transcript = transcribe_audio(audio_bytes)
    st.chat_message("user").write(transcript)

    # 2. Language Evaluation
    scores = evaluate_language(transcript)
    st.write(scores["feedback"])

    # 3. NPC Brain
    npc_prompt = build_npc_prompt(scores)
    npc_reply = call_llm(npc_prompt + f"\nUser said: {transcript}")

    st.chat_message("assistant").write(npc_reply)

    # 4. NPC Voice
    try:
        npc_audio = speak(npc_reply)
        st.audio(npc_audio, format="audio/mp3")
    except Exception as exc:
        st.error(f"TTS error: {exc}")
