"""Unit tests for deterministic local text and speech analysis."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.text_analysis import (  # noqa: E402
    analyze_spoken_transcript,
    analyze_typed_message,
    calculate_estimated_wpm,
    count_words,
    detect_consecutive_repetitions,
    detect_filler_words,
)


class TestTextAnalysis(unittest.TestCase):
    def test_case_insensitive_filler_detection(self) -> None:
        text = "Um, I went to UH the library, Uhh, ERM, Hmm, MMM yes."
        count, freqs = detect_filler_words(text)
        self.assertEqual(count, 6)
        self.assertEqual(
            freqs,
            {"um": 1, "uh": 1, "uhh": 1, "erm": 1, "hmm": 1, "mmm": 1},
        )

    def test_filler_word_boundaries_do_not_match_substrings(self) -> None:
        text = "I carried an umbrella in summer and confirmed with a human hammer."
        count, freqs = detect_filler_words(text)
        self.assertEqual(count, 0)
        self.assertEqual(freqs, {})

    def test_context_sensitive_words_not_blindly_counted_as_fillers(self) -> None:
        text = "I like coffee. Actually, you know what? Basically, it helps me study."
        count, freqs = detect_filler_words(text)
        self.assertEqual(count, 0)
        self.assertEqual(freqs, {})

    def test_consecutive_repetitions_examples(self) -> None:
        for sample, expected_word in (
            ("I I want to learn.", "i"),
            ("The the project is ready.", "the"),
            ("I want to to improve.", "to"),
        ):
            words, events, extra = detect_consecutive_repetitions(sample)
            self.assertEqual(words, [expected_word])
            self.assertEqual(events, 1)
            self.assertEqual(extra, 1)

    def test_multiple_repetitions_and_runs(self) -> None:
        text = "I I I want to to improve my my speaking."
        words, events, extra = detect_consecutive_repetitions(text)
        self.assertEqual(words, ["i", "to", "my"])
        self.assertEqual(events, 3)
        self.assertEqual(extra, 4)  # 2 extra 'i', 1 extra 'to', 1 extra 'my'

    def test_empty_input_handled_safely(self) -> None:
        for empty_val in ("", "   ", None):
            self.assertEqual(count_words(empty_val or ""), 0)
            self.assertEqual(detect_filler_words(empty_val or ""), (0, {}))
            self.assertEqual(detect_consecutive_repetitions(empty_val or ""), ([], 0, 0))
            res = analyze_spoken_transcript(empty_val, duration_seconds=5.0)
            self.assertEqual(res.word_count, 0)
            self.assertIsNone(res.estimated_wpm)
            self.assertTrue(res.accuracy_note)

    def test_word_count_handles_punctuation_and_contractions(self) -> None:
        self.assertEqual(count_words("Hello, world!"), 2)
        self.assertEqual(count_words("I'm practicing well-known idioms."), 4)
        self.assertEqual(count_words("... --- !!!"), 0)

    def test_valid_and_invalid_speaking_duration_and_wpm(self) -> None:
        self.assertEqual(calculate_estimated_wpm(30, 15.0), 120.0)
        self.assertEqual(calculate_estimated_wpm(25, 10.0), 150.0)
        self.assertIsNone(calculate_estimated_wpm(10, None))
        self.assertIsNone(calculate_estimated_wpm(10, 0.0))
        self.assertIsNone(calculate_estimated_wpm(10, -3.5))
        self.assertIsNone(calculate_estimated_wpm(0, 10.0))

        spoken = analyze_spoken_transcript("Um I I practice English every day.", duration_seconds=12.0)
        self.assertTrue(spoken.is_speech)
        self.assertEqual(spoken.word_count, 7)
        self.assertEqual(spoken.duration_seconds, 12.0)
        self.assertEqual(spoken.estimated_wpm, 35.0)
        self.assertEqual(spoken.filler_count, 1)
        self.assertEqual(spoken.repetition_events, 1)

        invalid_dur = analyze_spoken_transcript("Hello everyone.", duration_seconds=-1.0)
        self.assertIsNone(invalid_dur.duration_seconds)
        self.assertIsNone(invalid_dur.estimated_wpm)

    def test_typed_message_disables_speech_metrics(self) -> None:
        typed = analyze_typed_message("Um I I typed this message.")
        self.assertFalse(typed.is_speech)
        self.assertEqual(typed.word_count, 6)
        self.assertIsNone(typed.duration_seconds)
        self.assertIsNone(typed.estimated_wpm)
        self.assertEqual(typed.filler_count, 0)
        self.assertEqual(typed.repetition_events, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
