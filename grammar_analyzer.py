from __future__ import annotations

import math
import os
import re
import threading
from collections import Counter
from typing import Any

try:
    import language_tool_python  # type: ignore
except Exception:
    language_tool_python = None

GRAMMAR_ANALYZER_PROMPT_EXAMPLE = (
    "You are an English language assessment engine. Analyze user text and return strict JSON with keys: "
    "grammar_score, fluency_score, cefr_level, vocabulary_improvements, common_errors, concise_feedback."
)

_LT_TOOL = None
_LT_INIT_LOCK = threading.Lock()
_LT_CHECK_LOCK = threading.Lock()

COMMON_MISTAKES = [
    (re.compile(r"\bI goed\b", flags=re.IGNORECASE), "Use 'I went' instead of 'I goed'."),
    (re.compile(r"\bhe don't\b", flags=re.IGNORECASE), "Use 'he doesn't' for third person singular."),
    (re.compile(r"\bshe don't\b", flags=re.IGNORECASE), "Use 'she doesn't' for third person singular."),
    (re.compile(r"\ba apple\b", flags=re.IGNORECASE), "Use 'an apple'."),
    (re.compile(r"\ban university\b", flags=re.IGNORECASE), "Use 'a university'."),
]

ADDITIONAL_MISTAKE_RULES = [
    (
        re.compile(r"\b(we|they|you)\s+am\s+\w+\b", flags=re.IGNORECASE),
        "Use 'am' only with 'I'; use 'are' with you/we/they.",
        12,
    ),
    (
        re.compile(r"\bi\s+am\s+(look|go|stay|live|work|study|want|need|search)\b", flags=re.IGNORECASE),
        "Use a natural verb form, e.g. 'I am looking...' or 'I want to...'.",
        12,
    ),
    (
        re.compile(r"\bi\s+look\s+for\s+stay\b", flags=re.IGNORECASE),
        "Say 'I am looking for a place to stay.'",
        14,
    ),
    (
        re.compile(r"\b(he|she|it)\s+(go|want|need|look|work|live|say|think)\b", flags=re.IGNORECASE),
        "Use third-person singular verbs, e.g. 'he wants', 'she goes'.",
        10,
    ),
    (
        re.compile(r"\b(i|you|we|they)\s+is\b", flags=re.IGNORECASE),
        "Use 'am/are' instead of 'is' with I/you/we/they.",
        14,
    ),
    (
        re.compile(r"\b(he|she|it)\s+are\b", flags=re.IGNORECASE),
        "Use 'is' with he/she/it.",
        14,
    ),
    (
        re.compile(r"\b(i|he|she|it)\s+have\b", flags=re.IGNORECASE),
        "Use 'has' with he/she/it; use 'have' with I/you/we/they.",
        10,
    ),
    (
        re.compile(r"\b(i|he|she|it)\s+don't\b", flags=re.IGNORECASE),
        "Use 'don't' with I/you/we/they; use 'doesn't' with he/she/it.",
        12,
    ),
    (
        re.compile(
            r"\b(i|i'm|im)\s+(need|want|look(?:ing)?\s+for|search(?:ing)?\s+for)\s+(room|place|hotel|job)\b",
            flags=re.IGNORECASE,
        ),
        "Add an article: 'a room', 'a place', etc.",
        8,
    ),
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def _estimate_cefr(unique_words: int, total_words: int, avg_sentence_len: float, grammar_score: float) -> str:
    richness = unique_words / max(1, total_words)
    complexity = (avg_sentence_len * 0.8) + (richness * 8)
    mastery = (grammar_score * 0.55) + complexity

    if mastery < 20:
        return "A1"
    if mastery < 30:
        return "A2"
    if mastery < 40:
        return "B1"
    if mastery < 52:
        return "B2"
    if mastery < 65:
        return "C1"
    return "C2"


def _cap_cefr_for_utterance_length(cefr: str, token_count: int) -> str:
    order = ["A1", "A2", "B1", "B2", "C1", "C2"]
    idx = order.index(cefr)
    if token_count <= 3:
        return order[min(idx, 1)]
    if token_count <= 7:
        return order[min(idx, 2)]
    if token_count <= 12:
        return order[min(idx, 3)]
    return cefr


def _cap_cefr_for_accuracy(cefr: str, grammar_score: int) -> str:
    order = ["A1", "A2", "B1", "B2", "C1", "C2"]
    idx = order.index(cefr)
    if grammar_score < 60:
        return order[min(idx, 1)]
    if grammar_score < 75:
        return order[min(idx, 2)]
    if grammar_score < 85:
        return order[min(idx, 3)]
    return cefr


def _suggest_vocabulary(tokens: list[str]) -> list[dict[str, str]]:
    freq = Counter(tokens)
    simple_map = {
        "good": "excellent",
        "bad": "unfavorable",
        "big": "enormous",
        "small": "tiny",
        "nice": "pleasant",
        "happy": "delighted",
        "sad": "disappointed",
        "go": "proceed",
        "get": "obtain",
        "thing": "artifact",
    }

    suggestions: list[dict[str, str]] = []
    for word, _ in freq.most_common(5):
        if word in simple_map:
            suggestions.append({"from": word, "to": simple_map[word]})
    return suggestions


def _get_language_tool():
    global _LT_TOOL
    if os.getenv("GRAMMAR_ENGINE", "languagetool").lower() == "rules":
        return None
    if language_tool_python is None:
        return None
    if _LT_TOOL is None:
        with _LT_INIT_LOCK:
            if _LT_TOOL is None:
                try:
                    _LT_TOOL = language_tool_python.LanguageTool("en-US")
                except Exception:
                    _LT_TOOL = None
    return _LT_TOOL


def _language_tool_feedback(text: str) -> tuple[list[str], int, int]:
    tool = _get_language_tool()
    if tool is None:
        return [], 0, 0

    try:
        with _LT_CHECK_LOCK:
            matches = tool.check(text)
    except Exception:
        return [], 0, 0

    ignore_categories = {"TYPOS", "CASING"}
    messages: list[str] = []
    penalty = 0

    for match in matches:
        category = str(getattr(match, "category", "") or "")
        if category in ignore_categories:
            continue

        message = str(getattr(match, "message", "") or "").strip()
        replacements = getattr(match, "replacements", None) or []
        if replacements:
            message = f"{message} Suggested: {replacements[0]}."
        if not message:
            continue
        messages.append(message)

        if "grammar" in category.lower():
            penalty += 8
        else:
            penalty += 5

    unique_messages = list(dict.fromkeys(messages))
    return unique_messages[:5], min(40, penalty), len(unique_messages)


def analyze_text(
    text: str,
    pronunciation: dict[str, Any] | None = None,
    fluency_timing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized = text.strip()
    if not normalized:
        return {
            "grammar_score": 0,
            "fluency_score": 0,
            "cefr_level": "A1",
            "vocabulary_improvements": [],
            "common_errors": ["No speech detected."],
            "fluency_notes": [],
            "fluency_timing": fluency_timing
            or {
                "pause_count": 0,
                "long_pause_count": 0,
                "average_pause_seconds": 0.0,
                "max_pause_seconds": 0.0,
                "pause_ratio": 0.0,
                "speech_rate_wpm": 0.0,
                "pauses": [],
            },
            "pronunciation": pronunciation or {"average_confidence": 0.0, "low_confidence_words": []},
            "feedback": "Try speaking a complete sentence so I can evaluate your language.",
        }

    tokens = _tokenize(normalized)
    token_count = len(tokens)
    unique_words = len(set(tokens))

    sentence_chunks = [s.strip() for s in re.split(r"[.!?]+", normalized) if s.strip()]
    avg_sentence_len = token_count / max(1, len(sentence_chunks))

    common_errors: list[str] = []
    penalty = 0

    for pattern, message in COMMON_MISTAKES:
        if pattern.search(normalized):
            common_errors.append(message)
            penalty += 10

    for pattern, message, rule_penalty in ADDITIONAL_MISTAKE_RULES:
        if pattern.search(normalized):
            common_errors.append(message)
            penalty += rule_penalty

    lt_errors, lt_penalty, lt_error_count = _language_tool_feedback(normalized)
    if lt_errors:
        common_errors.extend(lt_errors)
        penalty += lt_penalty

    if normalized and normalized[0].islower():
        common_errors.append("Start sentences with a capital letter.")
        penalty += 6

    if normalized and normalized[-1] not in ".!?":
        common_errors.append("End the sentence with punctuation.")
        penalty += 6

    if token_count <= 2:
        common_errors.append("Try a longer, complete sentence.")
        penalty += 8

    if token_count >= 4 and not re.search(
        r"\b(am|is|are|was|were|be|been|being|do|does|did|have|has|had|can|could|will|would|should|may|might|must|go|goes|went|want|wants|wanted|need|needs|needed|look|looks|looked|looking|stay|stays|stayed|staying|live|lives|lived|living|work|works|worked|working|like|likes|liked|liking)\b",
        normalized,
        flags=re.IGNORECASE,
    ):
        common_errors.append("Your sentence may be missing a clear verb.")
        penalty += 10

    common_errors = list(dict.fromkeys(common_errors))
    error_count = len(common_errors)
    if error_count > 1:
        penalty += (error_count - 1) * 4

    repeated_ratio = 1 - (unique_words / max(1, token_count))
    hesitation_penalty = int(min(20, repeated_ratio * 24))
    fluency_notes: list[str] = []
    timing = fluency_timing or {}
    pause_count = int(timing.get("pause_count", 0))
    long_pause_count = int(timing.get("long_pause_count", 0))
    max_pause_seconds = float(timing.get("max_pause_seconds", 0.0))
    pause_ratio = float(timing.get("pause_ratio", 0.0))
    speech_rate_wpm = float(timing.get("speech_rate_wpm", 0.0))

    pause_penalty = 0
    if pause_count >= 3:
        pause_penalty += min(16, (pause_count - 2) * 3)
        fluency_notes.append(f"Frequent pausing detected ({pause_count} pauses).")
    if long_pause_count >= 1:
        pause_penalty += min(20, long_pause_count * 8)
        fluency_notes.append(f"Long pause(s) detected ({long_pause_count} over 1.0s).")
    if max_pause_seconds >= 1.6:
        pause_penalty += 8
        fluency_notes.append(f"Very long single pause detected ({max_pause_seconds:.1f}s).")
    if pause_ratio >= 0.22:
        pause_penalty += min(18, int(pause_ratio * 40))
        fluency_notes.append("Large portion of speaking time was silence.")

    if speech_rate_wpm > 0 and speech_rate_wpm < 85:
        pause_penalty += min(10, int((85 - speech_rate_wpm) / 8))
        fluency_notes.append(f"Slow speech rate detected ({speech_rate_wpm:.0f} wpm).")

    grammar_score = max(0, min(100, 82 - penalty))
    fluency_base = 60 + min(25, int(math.log(max(2, token_count), 2) * 5))
    fluency_score = max(0, min(100, fluency_base - hesitation_penalty - int(penalty * 0.6) - pause_penalty))

    cefr_level = _estimate_cefr(unique_words, token_count, avg_sentence_len, grammar_score)
    cefr_level = _cap_cefr_for_utterance_length(cefr_level, token_count)
    cefr_level = _cap_cefr_for_accuracy(cefr_level, grammar_score)
    # Grammar error density caps CEFR so incorrect sentences do not score too high.
    if token_count > 0:
        errors_per_100_words = ((error_count + lt_error_count) * 100) / token_count
        if errors_per_100_words >= 35:
            cefr_level = "A2" if cefr_level not in {"A1"} else cefr_level
        elif errors_per_100_words >= 22 and cefr_level in {"B2", "C1", "C2"}:
            cefr_level = "B1"
        elif errors_per_100_words >= 15 and cefr_level in {"C1", "C2"}:
            cefr_level = "B2"
    vocabulary_improvements = _suggest_vocabulary(tokens)

    pronunciation_payload = pronunciation or {"average_confidence": 0.0, "low_confidence_words": []}
    low_words = pronunciation_payload.get("low_confidence_words", [])

    feedback_parts = [
        f"Grammar: {grammar_score}/100",
        f"Fluency: {fluency_score}/100",
        f"Estimated CEFR: {cefr_level}",
    ]
    if common_errors:
        feedback_parts.append("Focus on: " + " | ".join(common_errors[:3]))
    if vocabulary_improvements:
        mapped = [f"{item['from']} -> {item['to']}" for item in vocabulary_improvements[:3]]
        feedback_parts.append("Vocabulary upgrades: " + ", ".join(mapped))
    if low_words:
        low_list = ", ".join(w["word"] for w in low_words[:5])
        feedback_parts.append(f"Pronunciation review words: {low_list}")
    if fluency_notes:
        feedback_parts.append("Fluency notes: " + " | ".join(fluency_notes[:3]))

    return {
        "grammar_score": grammar_score,
        "fluency_score": fluency_score,
        "cefr_level": cefr_level,
        "vocabulary_improvements": vocabulary_improvements,
        "common_errors": common_errors,
        "fluency_notes": fluency_notes,
        "fluency_timing": timing,
        "pronunciation": pronunciation_payload,
        "feedback": "\n".join(feedback_parts),
    }
