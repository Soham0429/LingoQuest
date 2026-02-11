"""Local grammar and fluency analysis utilities for LingoQuest."""

from __future__ import annotations

import re
from typing import Dict, List


COMMON_FILLERS = {
    "um",
    "uh",
    "like",
    "you know",
    "sort of",
    "kind of",
    "actually",
}


class GrammarAnalyzer:
    """Rule-based analyzer for grammar, fluency, CEFR estimate, and vocabulary tips."""

    def analyze(self, transcript: str, pronunciation: Dict) -> Dict:
        words = self._tokenize(transcript)
        sentence_count = max(1, len(re.findall(r"[.!?]+", transcript)))
        unique_words = len(set(w.lower() for w in words))
        total_words = len(words)

        grammar_score, grammar_findings = self._grammar_score(transcript, words)
        fluency_score, fluency_findings = self._fluency_score(transcript, words)
        cefr = self._estimate_cefr(total_words, unique_words, grammar_score)
        vocab_improvements = self._vocabulary_suggestions(words, cefr)

        pronunciation_feedback = {
            "overall_confidence": pronunciation.get("overall_confidence", 0.0),
            "low_confidence_words": pronunciation.get("low_confidence_words", []),
            "summary": self._pronunciation_summary(pronunciation),
        }

        return {
            "metrics": {
                "word_count": total_words,
                "sentence_count": sentence_count,
                "lexical_diversity": round(unique_words / total_words, 3) if total_words else 0.0,
                "grammar_score": grammar_score,
                "fluency_score": fluency_score,
                "estimated_cefr": cefr,
            },
            "grammar_feedback": grammar_findings,
            "fluency_feedback": fluency_findings,
            "vocabulary_improvements": vocab_improvements,
            "pronunciation": pronunciation_feedback,
        }

    def _grammar_score(self, transcript: str, words: List[str]) -> tuple[int, List[str]]:
        score = 80
        findings: List[str] = []

        if transcript and transcript[0].islower():
            score -= 5
            findings.append("Try starting sentences with capital letters.")

        if transcript and transcript[-1] not in ".!?":
            score -= 5
            findings.append("End your thought with punctuation to improve readability.")

        repeated = self._find_repeated_words(words)
        if repeated:
            score -= min(15, len(repeated) * 3)
            findings.append(f"Repeated words detected: {', '.join(repeated[:5])}.")

        if len(words) < 4:
            score -= 10
            findings.append("Use longer responses with more detail to practice sentence structure.")

        return max(0, min(100, score)), findings

    def _fluency_score(self, transcript: str, words: List[str]) -> tuple[int, List[str]]:
        score = 82
        findings: List[str] = []

        lower_transcript = transcript.lower()
        filler_count = sum(lower_transcript.count(filler) for filler in COMMON_FILLERS)
        if filler_count > 0:
            score -= min(20, filler_count * 3)
            findings.append(f"You used filler expressions {filler_count} time(s); try pausing silently instead.")

        avg_word_len = (sum(len(w) for w in words) / len(words)) if words else 0
        if avg_word_len < 3.5 and len(words) > 8:
            score -= 8
            findings.append("Consider including more descriptive words to improve fluency depth.")

        if len(words) >= 18:
            score += 5
            findings.append("Great sustained speaking length—this supports fluency growth.")

        return max(0, min(100, score)), findings

    def _estimate_cefr(self, total_words: int, unique_words: int, grammar_score: int) -> str:
        lexical_diversity = unique_words / total_words if total_words else 0

        if total_words > 40 and lexical_diversity > 0.65 and grammar_score > 82:
            return "C1"
        if total_words > 30 and lexical_diversity > 0.58 and grammar_score > 75:
            return "B2"
        if total_words > 18 and lexical_diversity > 0.5 and grammar_score > 68:
            return "B1"
        if total_words > 8 and grammar_score > 55:
            return "A2"
        return "A1"

    def _vocabulary_suggestions(self, words: List[str], cefr: str) -> List[str]:
        base = {
            "A1": ["Use connectors like 'and', 'but', 'because'.", "Add place words: market, bridge, inn."],
            "A2": ["Try time markers: 'earlier', 'soon', 'meanwhile'.", "Use feeling words: curious, relieved, worried."],
            "B1": ["Add nuanced verbs: negotiate, investigate, persuade.", "Try contrast phrases: however, although, whereas."],
            "B2": ["Use precise adjectives: intricate, fragile, luminous.", "Try idiomatic chunks suitable for fantasy dialogue."],
            "C1": ["Experiment with rhetorical framing and subtle modal verbs.", "Use richer collocations to convey tone and intent."],
        }

        repeated = self._find_repeated_words(words)
        dynamic_note = (
            f"You repeated {', '.join(repeated[:3])}; replace repeats with synonyms."
            if repeated
            else "Good variation—continue diversifying nouns and verbs."
        )

        return base[cefr] + [dynamic_note]

    @staticmethod
    def _find_repeated_words(words: List[str]) -> List[str]:
        repeated = []
        normalized = [w.lower() for w in words if len(w) > 2]
        for i in range(1, len(normalized)):
            if normalized[i] == normalized[i - 1] and normalized[i] not in repeated:
                repeated.append(normalized[i])
        return repeated

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[A-Za-z']+", text)

    @staticmethod
    def _pronunciation_summary(pronunciation: Dict) -> str:
        overall = pronunciation.get("overall_confidence", 0.0)
        low_count = len(pronunciation.get("low_confidence_words", []))
        if overall >= 0.82:
            return f"Strong pronunciation confidence ({overall:.2f}). Keep your pace steady."
        if overall >= 0.65:
            return f"Moderate pronunciation confidence ({overall:.2f}) with {low_count} words needing clearer articulation."
        return f"Pronunciation confidence is still developing ({overall:.2f}); slow down and emphasize syllables."
