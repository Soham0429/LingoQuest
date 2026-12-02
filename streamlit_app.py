from __future__ import annotations

import base64
import hashlib
import os
import re
from html import escape

import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import UnidentifiedImageError


API_BASE_URL = os.getenv("LINGOQUEST_API_URL", "http://127.0.0.1:8000")
NPC_AVATAR_PATH = "ui/assets/npc_happy.png"
MAX_VISIBLE_TURNS = 6

st.set_page_config(page_title="LingoQuest", page_icon="🗡️", layout="wide")
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;700;800&family=Spectral:wght@400;500;600&display=swap');

:root {
  --bg-0: #070a14;
  --bg-1: #10172a;
  --bg-2: #1a243f;
  --gold: #d8b36a;
  --gold-soft: rgba(216, 179, 106, 0.22);
  --panel: rgba(11, 17, 32, 0.86);
  --panel-border: rgba(216, 179, 106, 0.32);
  --text-main: #f3f1ea;
  --text-soft: #c7d0e6;
}

html, body, [class*="stApp"] {
  font-family: "Spectral", Georgia, serif;
  color: var(--text-main);
}

.stApp {
  background:
    radial-gradient(1200px 520px at 18% -10%, rgba(81, 122, 194, 0.22), transparent 60%),
    radial-gradient(900px 460px at 85% 0%, rgba(181, 110, 52, 0.18), transparent 60%),
    linear-gradient(180deg, var(--bg-0), var(--bg-1) 46%, var(--bg-2));
}

.main .block-container {
  padding-top: 1.25rem;
  max-width: 1300px;
}

.rpg-header {
  border: 1px solid var(--panel-border);
  border-radius: 14px;
  background: linear-gradient(120deg, rgba(14,21,40,.9), rgba(22,30,54,.78));
  padding: 1rem 1.1rem;
  margin-bottom: 0.9rem;
  box-shadow: 0 8px 25px rgba(0,0,0,.35);
}

.rpg-title {
  font-family: "Cinzel", serif;
  font-size: 2.25rem;
  font-weight: 800;
  letter-spacing: 0.5px;
  color: var(--gold);
  margin-bottom: 0.15rem;
}

.rpg-sub {
  color: var(--text-soft);
  opacity: .95;
}

.hud-row {
  display: flex;
  gap: 0.55rem;
  flex-wrap: wrap;
  margin-top: 0.8rem;
}

.hud-chip {
  border: 1px solid var(--panel-border);
  border-radius: 999px;
  padding: 0.34rem 0.72rem;
  background: rgba(12, 19, 35, 0.75);
  color: #f5e8cb;
  font-size: 0.82rem;
}

.panel {
  border: 1px solid var(--panel-border);
  border-radius: 12px;
  background: var(--panel);
  padding: 0.8rem;
  box-shadow: 0 10px 26px rgba(0,0,0,.33);
}

.feedback-sticky {
  position: relative;
  top: auto;
}

.section-title {
  font-family: "Cinzel", serif;
  color: var(--gold);
  letter-spacing: .4px;
}

.user-card {
  border-left: 4px solid #5c8edb;
  border-radius: 10px;
  padding: 0.5rem 0.75rem;
  background: rgba(18, 32, 61, 0.56);
  margin-bottom: 0.35rem;
}

.npc-card {
  border-left: 4px solid #ca9250;
  border-radius: 10px;
  padding: 0.5rem 0.75rem;
  background: rgba(43, 27, 11, 0.44);
  margin-bottom: 0.35rem;
}

.small-note {
  font-size: 0.82rem;
  color: var(--text-soft);
  opacity: 0.88;
}

div[data-testid="stMetricValue"] {
  font-family: "Cinzel", serif;
}

@media (max-width: 900px) {
  .rpg-title { font-size: 1.8rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


def _parse_progress(progress: str | None) -> tuple[str, str]:
    if not progress:
        return "-", "-"
    stage_match = re.search(r"Story Progress:\s*(\d+)", progress)
    xp_match = re.search(r"XP:\s*(\d+)", progress)
    stage = stage_match.group(1) if stage_match else "-"
    xp = xp_match.group(1) if xp_match else "-"
    return stage, xp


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


def render_conversation_box(messages: list[dict]) -> None:
    rows: list[str] = []
    for turn in messages:
        user_text = escape(str(turn.get("user", ""))).replace("\n", "<br>")
        npc_text = escape(str(turn.get("npc", ""))).replace("\n", "<br>")
        rows.append(
            f"""
            <div class='msg user'><div class='label'>You</div><div class='txt'>{user_text}</div></div>
            <div class='msg npc'><div class='label'>Elarion</div><div class='txt'>{npc_text}</div></div>
            """
        )

    if not rows:
        rows.append("<div class='empty'>No conversation yet. Speak to begin your quest.</div>")

    html = f"""
    <style>
      .log-wrap {{
        border: 1px solid rgba(216, 179, 106, 0.32);
        border-radius: 12px;
        background: rgba(7, 12, 25, 0.75);
        height: 430px;
        overflow-y: auto;
        padding: 0.75rem;
        color: #ffffff;
        font-family: "Cinzel", serif;
      }}
      .msg {{
        border-radius: 10px;
        padding: 0.5rem 0.7rem;
        margin-bottom: 0.5rem;
        border-left: 4px solid transparent;
      }}
      .msg.user {{
        background: rgba(18, 32, 61, 0.56);
        border-left-color: #5c8edb;
      }}
      .msg.npc {{
        background: rgba(43, 27, 11, 0.44);
        border-left-color: #ca9250;
      }}
      .label {{
        font-weight: 700;
        margin-bottom: 0.15rem;
        opacity: 1;
        color: #ffffff;
        font-family: "Cinzel", serif;
      }}
      .txt {{
        line-height: 1.45;
        color: #ffffff;
        font-family: "Cinzel", serif;
      }}
      .empty {{
        opacity: 0.95;
        padding: 0.4rem;
        color: #ffffff;
      }}
    </style>
    <div id="log-wrap" class="log-wrap">
      {''.join(rows)}
    </div>
    <script>
      const el = document.getElementById('log-wrap');
      if (el) {{ el.scrollTop = el.scrollHeight; }}
    </script>
    """
    components.html(html, height=445, scrolling=False)


def render_feedback_panel(feedback: dict, progress: str | None) -> None:
    grammar_score = int(feedback.get("grammar_score", 0))
    fluency_score = int(feedback.get("fluency_score", 0))
    cefr_level = feedback.get("cefr_level", "A1")
    vocab = feedback.get("vocabulary_improvements", []) or []
    errors = feedback.get("common_errors", []) or []
    low_words = feedback.get("pronunciation_low_confidence", []) or []
    fluency_notes = feedback.get("fluency_notes", []) or []
    fluency_timing = feedback.get("fluency_timing", {}) or {}

    stage, xp = _parse_progress(progress)
    st.markdown(f"<div class='hud-row'><span class='hud-chip'>CEFR: {cefr_level}</span><span class='hud-chip'>Stage: {stage}</span><span class='hud-chip'>XP: {xp}</span></div>", unsafe_allow_html=True)

    m1, m2 = st.columns(2)
    with m1:
        st.metric("Grammar", f"{grammar_score}/100")
        st.progress(max(0, min(100, grammar_score)) / 100)
    with m2:
        st.metric("Fluency", f"{fluency_score}/100")
        st.progress(max(0, min(100, fluency_score)) / 100)

    st.markdown("**Quest Hints**")
    if errors:
        for item in errors[:4]:
            st.write(f"- {item}")
    else:
        st.write("- No major grammar issues detected.")

    st.markdown("**Lexicon Upgrades**")
    if vocab:
        for item in vocab[:4]:
            src = item.get("from", "")
            dst = item.get("to", "")
            st.write(f"- `{src}` -> `{dst}`")
    else:
        st.write("- No vocabulary upgrades suggested yet.")

    st.markdown("**Pronunciation Watchlist**")
    if low_words:
        st.table([{"Word": w.get("word", ""), "Confidence": w.get("confidence", 0.0)} for w in low_words[:8]])
    else:
        st.write("No low-confidence words detected.")

    st.markdown("**Fluency Notes**")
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
    if st.session_state.session_id is None:
        session_id, init_error = init_backend_session()
        st.session_state.session_id = session_id
        st.session_state.backend_error = init_error
else:
    st.session_state.backend_error = health.get("detail")

session_short = (st.session_state.session_id or "-")[:8]
st.markdown(
    (
        "<div class='rpg-header'>"
        "<div class='rpg-title'>LingoQuest</div>"
        "<div class='rpg-sub'>Enter the town gates, speak with Elarion, and level your language through live dialogue.</div>"
        "<div class='hud-row'>"
        f"<span class='hud-chip'>Backend: {'Online' if backend_online else 'Offline'}</span>"
        f"<span class='hud-chip'>Ollama: {ready if backend_online else 'no'}</span>"
        f"<span class='hud-chip'>Session: {session_short}</span>"
        "</div></div>"
    ),
    unsafe_allow_html=True,
)

if st.session_state.backend_error:
    st.error(f"Backend error: {st.session_state.backend_error}")

left, right = st.columns([2.15, 1])

with left:
    with st.container(border=True):
        st.markdown("<div class='section-title'>Town Square</div>", unsafe_allow_html=True)
        if os.path.exists(NPC_AVATAR_PATH):
            try:
                st.image(NPC_AVATAR_PATH, width=180)
            except (UnidentifiedImageError, OSError):
                st.warning("NPC avatar file is not a valid image. Skipping avatar render.")
        st.markdown("<div class='small-note'>Speak naturally; Elarion will respond in character.</div>", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>Conversation Log</div>", unsafe_allow_html=True)
    render_conversation_box(st.session_state.messages)

    if st.session_state.messages:
        with st.expander("NPC Voice Replay", expanded=False):
            for idx, turn in enumerate(st.session_state.messages[-5:], start=1):
                npc_audio_b64 = turn.get("npc_audio_base64")
                if npc_audio_b64:
                    st.caption(f"Reply {idx}")
                    try:
                        st.audio(base64.b64decode(npc_audio_b64), format="audio/wav")
                    except Exception:
                        st.caption("Audio unavailable for this reply.")

    audio = st.audio_input(
        "Speak to Elarion",
        sample_rate=16000,
        disabled=(not backend_online) or (st.session_state.session_id is None),
    )

with right:
    st.markdown("<div class='feedback-sticky panel'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Adventurer Feedback</div>", unsafe_allow_html=True)
    if st.session_state.last_feedback:
        render_feedback_panel(st.session_state.last_feedback, st.session_state.last_progress)
    else:
        st.caption("No feedback yet. Record a line to see grammar, fluency, CEFR, and pronunciation notes.")
    st.markdown("</div>", unsafe_allow_html=True)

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
