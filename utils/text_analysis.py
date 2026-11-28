"""Deterministic local text and speech-metric analysis for SpeakMate AI."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# Matches word tokens including internal apostrophes/hyphens (e.g., "I'm", "well-known").
WORD_TOKEN_PATTERN = re.compile(r"\b[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*\b")

# Strictly match unambiguous hesitation sounds on word boundaries (case-insensitive).
# Context-sensitive words such as "like", "actually", "you know", and "basically"
# are intentionally excluded because they frequently carry legitimate meaning.
FILLER_WORD_PATTERN = re.compile(
    r"\b(?:"
    r"u+h+m+"          # uhm, uhmm
    r"|u+m+"           # um, umm, ummm
    r"|u+h+"           # uh, uhh, uhhh
    r"|e+r+m+"         # erm, errm
    r"|h+m{2,}"        # hmm, hmmm
    r"|m{2,}"          # mm, mmm
    r"|a+h{2,}"        # ahh, ahhh
    r")\b",
    re.IGNORECASE,
)

TRANSCRIPTION_ACCURACY_NOTE = (
    "Detected fillers and repetitions depend on transcription accuracy and may "
    "underestimate actual occurrences."
)


@dataclass(frozen=True)
class SpeechAnalysisResult:
    """Deterministic local measurements computed without external API calls."""

    is_speech: bool
    assessed_text: str
    word_count: int
    duration_seconds: float | None = None
    estimated_wpm: float | None = None
    filler_count: int = 0
    filler_frequencies: dict[str, int] = field(default_factory=dict)
    repeated_words: list[str] = field(default_factory=list)
    repetition_events: int = 0
    additional_repeated_word_count: int = 0
    accuracy_note: str = ""


def count_words(text: str) -> int:
    """Count lexical word tokens in plain text."""
    if not text or not text.strip():
        return 0
    return len(WORD_TOKEN_PATTERN.findall(text))


def detect_filler_words(text: str) -> tuple[int, dict[str, int]]:
    """Detect unambiguous hesitation sounds using case-insensitive word boundaries."""
    if not text or not text.strip():
        return 0, {}
    matches = [m.group(0).lower() for m in FILLER_WORD_PATTERN.finditer(text)]
    if not matches:
        return 0, {}
    counts = dict(Counter(matches))
    return len(matches), counts


def detect_consecutive_repetitions(text: str) -> tuple[list[str], int, int]:
    """Detect consecutive identical word tokens (e.g., 'I I', 'to to').

    Returns (repeated_words, repetition_events, additional_repeated_word_count).
    Note: Detected repetitions are informational and not necessarily errors.
    """
    if not text or not text.strip():
        return [], 0, 0

    tokens = WORD_TOKEN_PATTERN.findall(text)
    if len(tokens) < 2:
        return [], 0, 0

    repeated_words: list[str] = []
    seen_lower: set[str] = set()
    repetition_events = 0
    additional_count = 0

    idx = 1
    while idx < len(tokens):
        current_lower = tokens[idx].lower()
        prev_lower = tokens[idx - 1].lower()
        if current_lower == prev_lower:
            repetition_events += 1
            if current_lower not in seen_lower:
                seen_lower.add(current_lower)
                repeated_words.append(current_lower)
            while idx < len(tokens) and tokens[idx].lower() == current_lower:
                additional_count += 1
                idx += 1
        else:
            idx += 1

    return repeated_words, repetition_events, additional_count


def calculate_estimated_wpm(
    word_count: int,
    duration_seconds: float | None,
) -> float | None:
    """Compute estimated words per minute over the full recording duration."""
    if word_count <= 0 or duration_seconds is None or duration_seconds <= 0:
        return None
    return round((word_count / float(duration_seconds)) * 60.0, 1)


def analyze_spoken_transcript(
    original_transcript: str | None,
    duration_seconds: float | None = None,
) -> SpeechAnalysisResult:
    """Compute local speech metrics from the original machine transcript and duration."""
    cleaned = (original_transcript or "").strip()
    valid_duration = (
        round(float(duration_seconds), 2)
        if duration_seconds is not None and duration_seconds > 0
        else None
    )

    if not cleaned:
        return SpeechAnalysisResult(
            is_speech=True,
            assessed_text="",
            word_count=0,
            duration_seconds=valid_duration,
            estimated_wpm=None,
            accuracy_note=TRANSCRIPTION_ACCURACY_NOTE,
        )

    words = count_words(cleaned)
    filler_count, filler_freqs = detect_filler_words(cleaned)
    repeated_words, rep_events, rep_extra = detect_consecutive_repetitions(cleaned)
    wpm = calculate_estimated_wpm(words, valid_duration)

    return SpeechAnalysisResult(
        is_speech=True,
        assessed_text=cleaned,
        word_count=words,
        duration_seconds=valid_duration,
        estimated_wpm=wpm,
        filler_count=filler_count,
        filler_frequencies=filler_freqs,
        repeated_words=repeated_words,
        repetition_events=rep_events,
        additional_repeated_word_count=rep_extra,
        accuracy_note=TRANSCRIPTION_ACCURACY_NOTE,
    )


def analyze_typed_message(typed_text: str | None) -> SpeechAnalysisResult:
    """Return an unapplicable speech-metric result for typed messages."""
    cleaned = (typed_text or "").strip()
    return SpeechAnalysisResult(
        is_speech=False,
        assessed_text=cleaned,
        word_count=count_words(cleaned),
        duration_seconds=None,
        estimated_wpm=None,
        filler_count=0,
        filler_frequencies={},
        repeated_words=[],
        repetition_events=0,
        additional_repeated_word_count=0,
        accuracy_note="",
    )
