from __future__ import annotations

import json
import math
import os
import re
import threading
from collections import Counter
from typing import Any
import requests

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
_CEFR_LEVELS = {"A1", "A2", "B1", "B2", "C1", "C2"}
_CEFR_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]
_PUNCTUATION_WORDS = {"punctuation", "comma", "period", "full stop", "apostrophe", "capital letter", "capitalization"}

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
        re.compile(r"\b(he|she|it)\s+have\b", flags=re.IGNORECASE),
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


def _cefr_to_index(level: str) -> int:
    return _CEFR_ORDER.index(level) if level in _CEFR_ORDER else _CEFR_ORDER.index("A2")


def _index_to_cefr(idx: int) -> str:
    idx = max(0, min(len(_CEFR_ORDER) - 1, idx))
    return _CEFR_ORDER[idx]


def _cefr_from_proficiency(grammar_score: int, fluency_score: int, token_count: int) -> str:
    length_bonus = min(10, max(0, token_count - 4))
    proficiency = (0.58 * grammar_score) + (0.34 * fluency_score) + (0.8 * length_bonus)

    if proficiency < 42:
        return "A1"
    if proficiency < 52:
        return "A2"
    if proficiency < 64:
        return "B1"
    if proficiency < 76:
        return "B2"
    if proficiency < 88:
        return "C1"
    return "C2"


def _smooth_cefr(previous_cefr: str | None, proposed_cefr: str, token_count: int) -> str:
    if previous_cefr not in _CEFR_LEVELS:
        return proposed_cefr

    prev_idx = _cefr_to_index(previous_cefr)
    new_idx = _cefr_to_index(proposed_cefr)

    # Limit movement to one CEFR band per turn for consistency.
    if new_idx > prev_idx + 1:
        new_idx = prev_idx + 1
    elif new_idx < prev_idx - 1:
        new_idx = prev_idx - 1

    return _index_to_cefr(new_idx)


def _cap_cefr_for_utterance_length(cefr: str, token_count: int) -> str:
    # Keep this as a no-op so short spoken turns are not directly CEFR-penalized.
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

    ignore_categories = {"TYPOS", "CASING", "PUNCTUATION"}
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


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    try:
        return json.loads(raw)
    except Exception:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def _llm_grammar_feedback(text: str) -> dict[str, Any] | None:
    if not text.strip():
        return None

    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("GRAMMAR_LLM_MODEL", "llama3.1:8b")
    system_prompt = (
        "You are an English grammar assessor. Return ONLY JSON with keys: "
        "grammar_score (0-100 int), cefr_level (A1|A2|B1|B2|C1|C2), "
        "common_errors (array of objects with keys: span, issue, suggestion), "
        "vocabulary_improvements (array of objects with keys 'from' and 'to'). "
        "Treat this as spoken language: ignore punctuation and capitalization issues. "
        "Each grammar error must reference an exact span from the user text. "
        "If there are no clear grammar errors, return an empty common_errors array. "
        "Do not include markdown or extra commentary."
    )

    try:
        response = requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Analyze this sentence: {text}"},
                ],
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=30,
        )
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "")
        parsed = _extract_json_object(content)
        if not isinstance(parsed, dict):
            return None
        return parsed
    except Exception:
        return None


def _normalize_llm_errors(llm_errors: Any, source_text: str) -> list[str]:
    if not isinstance(llm_errors, list):
        return []

    source_n = _normalize_vocab_phrase(source_text)
    messages: list[str] = []
    for item in llm_errors:
        if isinstance(item, dict):
            span = _normalize_vocab_phrase(str(item.get("span", "")))
            issue = str(item.get("issue", "")).strip()
            suggestion = str(item.get("suggestion", "")).strip()
            if not span or span not in source_n:
                continue
            if not issue:
                continue
            msg = issue
            if suggestion:
                msg = f"{issue} Suggested: {suggestion}."
            messages.append(msg)
        elif isinstance(item, str):
            # Old format fallback: keep only concise, non-punctuation messages.
            msg = item.strip()
            if msg:
                messages.append(msg)

    return _drop_punctuation_errors(list(dict.fromkeys(messages)))[:6]


def _llm_result_is_sane(
    llm_result: dict[str, Any],
    normalized: str,
    token_count: int,
    rule_grammar_score: int,
) -> bool:
    try:
        score = int(llm_result.get("grammar_score", rule_grammar_score))
    except Exception:
        return False
    if score < 0 or score > 100:
        return False
    if abs(score - rule_grammar_score) > 40 and token_count <= 10:
        return False

    cefr = str(llm_result.get("cefr_level", "")).upper().strip()
    if cefr and cefr not in _CEFR_LEVELS:
        return False

    normalized_errors = _normalize_llm_errors(llm_result.get("common_errors", []), normalized)
    if token_count <= 7 and len(normalized_errors) > 3:
        return False
    return True


def _drop_punctuation_errors(errors: list[str]) -> list[str]:
    cleaned: list[str] = []
    for err in errors:
        low = err.lower()
        if any(term in low for term in _PUNCTUATION_WORDS):
            continue
        cleaned.append(err)
    return cleaned


def _normalize_vocab_phrase(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _is_valid_vocab_upgrade(src: str, dst: str, source_text: str, token_count: int) -> bool:
    src_n = _normalize_vocab_phrase(src)
    dst_n = _normalize_vocab_phrase(dst)
    text_n = _normalize_vocab_phrase(source_text)

    if not src_n or not dst_n or src_n == dst_n:
        return False

    # Must refer to something the user actually said.
    if src_n not in text_n:
        return False

    src_words = src_n.split()
    dst_words = dst_n.split()

    # Vocabulary upgrades should be short lexical substitutions, not sentence rewrites.
    if len(src_words) > 3 or len(dst_words) > 3:
        return False
    if token_count <= 6 and (len(src_words) > 2 or len(dst_words) > 2):
        return False

    blocked_patterns = [
        r"\?$",
        r"\bwhere am i\b",
        r"\bi don't know\b",
        r"\bi am\b",
        r"\byou are\b",
        r"\bwhat\b",
        r"\bhow\b",
        r"\bwhy\b",
    ]
    if any(re.search(p, dst_n) for p in blocked_patterns):
        return False

    return True


def _short_sentence_penalty_scale(token_count: int) -> float:
    # Spoken turns are often brief; avoid over-penalizing small utterances.
    if token_count <= 3:
        return 0.45
    if token_count <= 6:
        return 0.62
    if token_count <= 10:
        return 0.80
    return 1.0


def _apply_short_sentence_leniency(grammar_score: int, token_count: int) -> int:
    if token_count <= 3:
        return min(100, grammar_score + 18)
    if token_count <= 6:
        return min(100, grammar_score + 10)
    if token_count <= 10:
        return min(100, grammar_score + 4)
    return grammar_score


def _short_sentence_fluency_scale(token_count: int) -> float:
    # Short spoken responses should not be heavily punished on fluency.
    if token_count <= 3:
        return 0.35
    if token_count <= 6:
        return 0.55
    if token_count <= 10:
        return 0.75
    return 1.0


def analyze_text(
    text: str,
    pronunciation: dict[str, Any] | None = None,
    fluency_timing: dict[str, Any] | None = None,
    previous_cefr: str | None = None,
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
    short_scale = _short_sentence_penalty_scale(token_count)
    short_fluency_scale = _short_sentence_fluency_scale(token_count)

    sentence_chunks = [s.strip() for s in re.split(r"[.!?]+", normalized) if s.strip()]
    avg_sentence_len = token_count / max(1, len(sentence_chunks))

    common_errors: list[str] = []
    penalty = 0
    grammar_engine = os.getenv("GRAMMAR_ENGINE", "hybrid").strip().lower()
    llm_result = _llm_grammar_feedback(normalized) if grammar_engine in {"llm", "hybrid"} else None
    use_rule_pass = grammar_engine in {"rules", "hybrid", "languagetool"} or not isinstance(llm_result, dict)
    lt_error_count = 0

    if use_rule_pass:
        for pattern, message in COMMON_MISTAKES:
            if pattern.search(normalized):
                common_errors.append(message)
                penalty += int(round(10 * short_scale))

        for pattern, message, rule_penalty in ADDITIONAL_MISTAKE_RULES:
            if pattern.search(normalized):
                common_errors.append(message)
                penalty += int(round(rule_penalty * short_scale))

        lt_errors, lt_penalty, lt_error_count = _language_tool_feedback(normalized)
        if lt_errors:
            common_errors.extend(lt_errors)
            penalty += int(round(lt_penalty * short_scale))

        if token_count <= 2:
            common_errors.append("Try a longer, complete sentence.")
            penalty += int(round(8 * short_scale))

        if token_count >= 4 and not re.search(
            r"\b(am|is|are|was|were|be|been|being|do|does|did|have|has|had|can|could|will|would|should|may|might|must|go|goes|went|want|wants|wanted|need|needs|needed|look|looks|looked|looking|stay|stays|stayed|staying|live|lives|lived|living|work|works|worked|working|like|likes|liked|liking)\b",
            normalized,
            flags=re.IGNORECASE,
        ):
            common_errors.append("Your sentence may be missing a clear verb.")
            penalty += int(round(10 * short_scale))

    common_errors = list(dict.fromkeys(common_errors))
    common_errors = _drop_punctuation_errors(common_errors)
    if token_count <= 4 and len(common_errors) > 2:
        common_errors = common_errors[:2]
    elif token_count <= 7 and len(common_errors) > 3:
        common_errors = common_errors[:3]
    error_count = len(common_errors)
    if error_count > 1:
        penalty += int(round((error_count - 1) * 4 * short_scale))

    repeated_ratio = 1 - (unique_words / max(1, token_count))
    hesitation_penalty = int(round(min(20, repeated_ratio * 24) * short_fluency_scale))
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

    pause_penalty = int(round(pause_penalty * short_fluency_scale))

    grammar_score = max(0, min(100, 82 - penalty))
    grammar_score = _apply_short_sentence_leniency(grammar_score, token_count)
    rule_grammar_score = grammar_score
    fluency_base = 60 + min(25, int(math.log(max(2, token_count), 2) * 5))
    if token_count <= 6:
        fluency_base = max(fluency_base, 68)
    fluency_score = max(
        0,
        min(100, fluency_base - hesitation_penalty - int((penalty * 0.6) * short_fluency_scale) - pause_penalty),
    )

    cefr_estimate = _estimate_cefr(unique_words, token_count, avg_sentence_len, grammar_score)
    cefr_from_prof = _cefr_from_proficiency(grammar_score, fluency_score, token_count)
    # Blend lexical estimate with performance estimate, biased toward performance for stability.
    cefr_idx = round((0.35 * _cefr_to_index(cefr_estimate)) + (0.65 * _cefr_to_index(cefr_from_prof)))
    cefr_level = _index_to_cefr(cefr_idx)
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

    if isinstance(llm_result, dict) and _llm_result_is_sane(llm_result, normalized, token_count, rule_grammar_score):
        try:
            llm_score = int(llm_result.get("grammar_score", grammar_score))
            grammar_score = max(0, min(100, llm_score))
        except Exception:
            pass

        llm_cefr = str(llm_result.get("cefr_level", cefr_level)).upper().strip()
        if llm_cefr in _CEFR_LEVELS:
            # Keep LLM CEFR but avoid noisy jumps on very short turns.
            if token_count <= 8:
                llm_idx = _cefr_to_index(llm_cefr)
                current_idx = _cefr_to_index(cefr_level)
                if llm_idx > current_idx + 1:
                    llm_cefr = _index_to_cefr(current_idx + 1)
            cefr_level = llm_cefr
        cefr_level = _cap_cefr_for_utterance_length(cefr_level, token_count)
        cefr_level = _cap_cefr_for_accuracy(cefr_level, grammar_score)

        normalized_llm_errors = _normalize_llm_errors(llm_result.get("common_errors", []), normalized)
        if normalized_llm_errors and grammar_engine == "llm":
            common_errors = normalized_llm_errors

        llm_vocab = llm_result.get("vocabulary_improvements", [])
        if isinstance(llm_vocab, list):
            cleaned_vocab: list[dict[str, str]] = []
            for item in llm_vocab[:6]:
                if not isinstance(item, dict):
                    continue
                src = str(item.get("from", "")).strip()
                dst = str(item.get("to", "")).strip()
                if _is_valid_vocab_upgrade(src, dst, normalized, token_count):
                    cleaned_vocab.append({"from": src, "to": dst})
            if cleaned_vocab:
                vocabulary_improvements = cleaned_vocab

        grammar_penalty_proxy = max(0, 82 - grammar_score)
        fluency_score = max(
            0,
            min(
                100,
                fluency_base - hesitation_penalty - int((grammar_penalty_proxy * 0.6) * short_fluency_scale)
                - pause_penalty,
            ),
        )
        grammar_score = _apply_short_sentence_leniency(grammar_score, token_count)

    cefr_level = _smooth_cefr(previous_cefr, cefr_level, token_count)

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
    if isinstance(llm_result, dict):
        feedback_parts.append("Grammar engine: local LLM (Ollama).")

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
