"""Unit and mocked tests for Phase 6 local acoustic analysis and pronunciation feedback."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from services.feedback_service import GeminiFeedbackService  # noqa: E402
from services.speech_service import (  # noqa: E402
    UNAVAILABLE_PRONUNCIATION_MSG,
    GeminiSpeechService,
    parse_speech_response,
)
from utils.acoustic_analysis import (  # noqa: E402
    ACOUSTIC_APPROXIMATION_DISCLAIMER,
    analyze_audio_bytes,
    analyze_pcm_samples,
)


def _tone(duration_s: float, sample_rate: int = 16000, amplitude: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(duration_s * sample_rate)), dtype=np.float32) / sample_rate
    return (np.sin(2.0 * np.pi * 440.0 * t) * amplitude).astype(np.float32)


def _silence(duration_s: float, sample_rate: int = 16000) -> np.ndarray:
    return np.zeros(int(round(duration_s * sample_rate)), dtype=np.float32)


def _float_to_wav_bytes(samples: np.ndarray, sample_rate: int = 16000, channels: int = 1) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


class _FakeModels:
    def __init__(self, responses=None, side_effects=None) -> None:
        self.responses = list(responses or [])
        self.side_effects = list(side_effects or [])
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.side_effects:
            outcome = self.side_effects.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        item = self.responses.pop(0)
        if isinstance(item, dict):
            return SimpleNamespace(text=json.dumps(item), parsed=None)
        if isinstance(item, SimpleNamespace):
            return item
        return SimpleNamespace(text=str(item), parsed=None)


class _FakeClient:
    def __init__(self, models) -> None:
        self.models = models


def _dummy_settings() -> Settings:
    return Settings(
        gemini_api_key="dummy-test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-3.1-flash-lite",
        gemini_tts_model="",
    )


class TestLocalAcousticAnalysis(unittest.TestCase):
    def test_excludes_leading_and_trailing_silence_and_detects_internal_pauses(self) -> None:
        # 0.8s leading silence + 1.0s speech + 0.6s internal pause + 0.8s speech
        # + 0.2s short dip (< 0.4s, not counted) + 0.6s speech + 0.9s trailing silence
        waveform = np.concatenate(
            [
                _silence(0.8),
                _tone(1.0),
                _silence(0.6),
                _tone(0.8),
                _silence(0.2),
                _tone(0.6),
                _silence(0.9),
            ]
        )
        result = analyze_pcm_samples(16000, waveform)

        self.assertTrue(result.available)
        self.assertAlmostEqual(result.recording_duration_seconds or 0.0, 4.9, places=1)
        self.assertAlmostEqual(result.active_speech_duration_seconds, 2.4, delta=0.15)
        self.assertAlmostEqual(result.silence_duration_seconds, 2.5, delta=0.15)
        self.assertEqual(result.internal_pause_count, 1)
        self.assertAlmostEqual(result.longest_internal_pause_duration_seconds, 0.6, delta=0.1)
        self.assertAlmostEqual(result.total_internal_pause_duration_seconds, 0.6, delta=0.1)
        self.assertAlmostEqual(result.average_internal_pause_duration_seconds, 0.6, delta=0.1)
        self.assertIsNotNone(result.speech_activity_ratio)
        self.assertIsNotNone(result.speech_to_silence_ratio)
        self.assertFalse(result.clipping_detected)

    def test_multiple_internal_pauses_total_average_and_longest(self) -> None:
        waveform = np.concatenate(
            [
                _tone(0.6),
                _silence(0.5),
                _tone(0.6),
                _silence(1.0),
                _tone(0.6),
            ]
        )
        result = analyze_pcm_samples(16000, waveform)
        self.assertTrue(result.available)
        self.assertEqual(result.internal_pause_count, 2)
        self.assertAlmostEqual(result.total_internal_pause_duration_seconds, 1.5, delta=0.12)
        self.assertAlmostEqual(result.average_internal_pause_duration_seconds, 0.75, delta=0.1)
        self.assertAlmostEqual(result.longest_internal_pause_duration_seconds, 1.0, delta=0.1)

    def test_mono_and_stereo_wav_bytes_handled_safely(self) -> None:
        mono_signal = np.concatenate([_tone(0.7), _silence(0.5), _tone(0.7)])
        stereo_signal = np.column_stack([mono_signal, mono_signal * 0.8])

        wav_stereo = _float_to_wav_bytes(stereo_signal.reshape(-1), channels=2)
        result = analyze_audio_bytes(wav_stereo, "audio/wav")

        self.assertTrue(result.available)
        self.assertAlmostEqual(result.recording_duration_seconds or 0.0, 1.9, places=1)
        self.assertEqual(result.internal_pause_count, 1)
        self.assertAlmostEqual(result.longest_internal_pause_duration_seconds, 0.5, delta=0.1)

    def test_clipping_and_low_volume_quality_warnings(self) -> None:
        clipped = np.ones(16000, dtype=np.float32)  # Saturated at 1.0
        clip_res = analyze_pcm_samples(16000, clipped)
        self.assertTrue(clip_res.clipping_detected)
        self.assertTrue(any("clipping" in w.lower() for w in clip_res.quality_warnings))

        quiet = _tone(1.5, amplitude=0.01)
        quiet_res = analyze_pcm_samples(16000, quiet)
        self.assertFalse(quiet_res.clipping_detected)
        self.assertTrue(any("low" in w.lower() for w in quiet_res.quality_warnings))

    def test_silent_short_invalid_and_non_wav_handled_safely(self) -> None:
        silent_res = analyze_pcm_samples(16000, _silence(1.0))
        self.assertTrue(silent_res.available)
        self.assertEqual(silent_res.active_speech_duration_seconds, 0.0)
        self.assertEqual(silent_res.internal_pause_count, 0)
        self.assertTrue(any("no active speech" in w.lower() for w in silent_res.quality_warnings))

        short_res = analyze_pcm_samples(16000, _tone(0.3))
        self.assertTrue(short_res.available)
        self.assertTrue(any("short recording" in w.lower() for w in short_res.quality_warnings))

        empty_res = analyze_audio_bytes(b"", "audio/wav")
        self.assertFalse(empty_res.available)

        bad_wav = analyze_audio_bytes(b"corrupt-wav-data", "audio/wav")
        self.assertFalse(bad_wav.available)

        mp3_res = analyze_audio_bytes(b"ID3mp3data", "audio/mp3")
        self.assertFalse(mp3_res.available)
        self.assertIn("audio/mp3", mp3_res.unavailability_reason)


class TestPronunciationAndPhase6Integration(unittest.TestCase):
    def test_single_audio_call_returns_transcript_pronunciation_and_cached_acoustics(self) -> None:
        speech_payload = {
            "transcript": "Yesterday I went to the university library.",
            "pronunciation_observations": [
                "Overall speech was clear and steady.",
                "Ending consonant in 'went' was slightly soft.",
            ],
            "difficult_words_or_sounds": ["university", "library"],
            "stress_and_rhythm_tips": ["Place primary stress on 'VER' in university."],
            "pronunciation_exercise": "Read 'university library' aloud three times slowly.",
            "observations_available": True,
        }
        fake_models = _FakeModels(responses=[speech_payload])
        speech_svc = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )

        wav_bytes = _float_to_wav_bytes(
            np.concatenate([_tone(0.8), _silence(0.5), _tone(0.8)])
        )
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "clip.wav"
            wav_path.write_bytes(wav_bytes)
            result = speech_svc.transcribe_audio(str(wav_path))

        # Only ONE Gemini API call for transcription + pronunciation feedback.
        self.assertEqual(len(fake_models.calls), 1)
        self.assertEqual(result.transcript, "Yesterday I went to the university library.")
        self.assertIsNotNone(result.pronunciation)
        assert result.pronunciation is not None
        self.assertTrue(result.pronunciation.observations_available)
        self.assertEqual(len(result.pronunciation.observations), 2)
        self.assertEqual(result.pronunciation.difficult_words_or_sounds, ["university", "library"])
        self.assertIsNotNone(result.acoustic_analysis)
        assert result.acoustic_analysis is not None
        self.assertTrue(result.acoustic_analysis.available)
        self.assertEqual(result.acoustic_analysis.internal_pause_count, 1)

    def test_unavailable_and_malformed_pronunciation_json_degrade_without_extra_calls(self) -> None:
        truncated = SimpleNamespace(
            text='{"transcript": "Hello everyone.", "pronunciation_observations": [',
            parsed=None,
        )
        transcript, pron = parse_speech_response(truncated)
        self.assertEqual(transcript, "Hello everyone.")
        self.assertFalse(pron.observations_available)
        self.assertEqual(pron.unavailable_reason, UNAVAILABLE_PRONUNCIATION_MSG)

    def test_spoken_turn_reuses_cached_analysis_and_typed_turn_clears_stale_panel(self) -> None:
        speech_payload = {
            "transcript": "Um, I like study English.",
            "pronunciation_observations": ["Clear pacing overall."],
            "difficult_words_or_sounds": ["English"],
            "stress_and_rhythm_tips": ["Stress the first syllable in 'ENG-lish'."],
            "pronunciation_exercise": "Repeat 'English practice' five times.",
            "observations_available": True,
        }
        fb_payload_spoken = {
            "conversation_reply": "Nice effort! What part of English do you enjoy most?",
            "grammar_corrections": [
                {
                    "original": "like study",
                    "corrected": "like studying",
                    "explanation": "Use 'studying' or 'to study' after 'like'.",
                }
            ],
            "corrected_sentence": "I like studying English.",
            "vocabulary_suggestions": [],
            "fluency_tips": ["Keep a steady pace."],
            "personalized_exercise": None,
            "encouragement": "Great speaking practice!",
        }
        fb_payload_typed = {
            "conversation_reply": "Reading is very helpful! What books do you read?",
            "grammar_corrections": [],
            "corrected_sentence": None,
            "vocabulary_suggestions": [],
            "fluency_tips": ["Keep writing complete sentences."],
            "personalized_exercise": None,
            "encouragement": "Well written!",
        }

        speech_models = _FakeModels(responses=[speech_payload])
        fb_models = _FakeModels(responses=[fb_payload_spoken, fb_payload_typed])

        speech_svc = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(speech_models),
        )
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fb_models),
        )
        sid = speakmate_app._new_session_id()

        wav_bytes = _float_to_wav_bytes(
            np.concatenate([_tone(0.9), _silence(0.5), _tone(0.9)])
        )
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "voice.wav"
            wav_path.write_bytes(wav_bytes)
            # Request 1 (API call #1): Transcribe + audio pronunciation + local acoustics.
            tr_out, meta, err_upd = speakmate_app.handle_transcribe_audio(
                str(wav_path), speech_service=speech_svc
            )

        self.assertEqual(tr_out, "Um, I like study English.")
        self.assertFalse(err_upd["visible"])
        self.assertEqual(len(speech_models.calls), 1)
        self.assertTrue(meta["acoustic_analysis"]["available"])

        # Student edits transcript; original audio observations & acoustics remain intact.
        edited = "I like study English."
        busy, epoch, _, _, _, _, _ = speakmate_app.begin_text_action(edited, False, sid)
        # Request 2 (API call #2): Send Transcript reuses cached meta without re-reading WAV.
        send_out = speakmate_app.execute_send_transcript_with_phase6_step(
            edited,
            [],
            meta,
            {},
            busy,
            sid,
            epoch,
            feedback_service=fb_svc,
        )

        # Total API calls for spoken turn = 1 speech + 1 feedback = 2.
        self.assertEqual(len(speech_models.calls), 1)
        self.assertEqual(len(fb_models.calls), 1)

        pron_group_upd = send_out[11]
        pron_md = send_out[12]
        self.assertTrue(pron_group_upd["visible"])
        self.assertIn(ACOUSTIC_APPROXIMATION_DISCLAIMER, pron_md)
        self.assertIn("Internal pause count", pron_md)
        self.assertIn("Clear pacing overall.", pron_md)
        self.assertIn("English", pron_md)
        self.assertIn("Original transcript: Um, I like study English.", pron_md)
        self.assertIn("grammar and vocabulary above reflect your edited text", pron_md.lower())
        self.assertIn("Detected unclear words or sounds:", pron_md)
        self.assertIn("Optional pronunciation practice exercise:", pron_md)

        # Now user switches to typed input: Request 3 (1 API call total for typed turn).
        history_after_spoken = send_out[0]
        fb_state_after_spoken = send_out[5]
        busy2, epoch2, _, _, _, _, _ = speakmate_app.begin_text_action(
            "I also read short stories.", False, sid
        )
        typed_out = speakmate_app.execute_text_with_phase6_step(
            "I also read short stories.",
            history_after_spoken,
            fb_state_after_spoken,
            busy2,
            sid,
            epoch2,
            feedback_service=fb_svc,
        )

        # Total feedback calls = 2 (1 for spoken turn + 1 for typed turn).
        self.assertEqual(len(fb_models.calls), 2)
        self.assertEqual(len(speech_models.calls), 1)

        # Typed turn hides and clears stale speech & pronunciation/acoustic panels.
        self.assertFalse(typed_out[6]["visible"])
        self.assertEqual(typed_out[7], speakmate_app.EMPTY_SPEECH_MD)
        self.assertFalse(typed_out[9]["visible"])
        self.assertEqual(typed_out[10], speakmate_app.EMPTY_PRONUNCIATION_FLUENCY_MD)
        self.assertEqual(typed_out[3]["pronunciation"], {})
        self.assertEqual(typed_out[3]["acoustic_analysis"], {})

    def test_clear_recording_and_reset_clear_phase6_state(self) -> None:
        sid = speakmate_app._new_session_id()
        cleared = speakmate_app.clear_recording_with_phase6()
        self.assertIsNone(cleared[0])
        self.assertEqual(cleared[1], "")
        self.assertEqual(cleared[2], {})
        self.assertFalse(cleared[3]["visible"])
        self.assertEqual(cleared[4], speakmate_app.EMPTY_PRONUNCIATION_FLUENCY_MD)

        reset_out = speakmate_app.reset_conversation_with_phase6(sid)
        self.assertEqual(reset_out[0], [])
        self.assertEqual(reset_out[5], {})
        self.assertEqual(reset_out[6], {})
        self.assertFalse(reset_out[9]["visible"])
        self.assertFalse(reset_out[12]["visible"])
        self.assertEqual(reset_out[13], speakmate_app.EMPTY_PRONUNCIATION_FLUENCY_MD)

    def test_pronunciation_panel_escapes_html_and_shows_unavailable_fallback(self) -> None:
        meta = {
            "original_transcript": "<script>alert(1)</script>",
            "acoustic_analysis": {"available": False, "unavailability_reason": "MP3 format"},
            "pronunciation": {
                "observations_available": False,
                "unavailable_reason": UNAVAILABLE_PRONUNCIATION_MSG,
            },
        }
        md = speakmate_app.render_pronunciation_fluency_markdown(meta, {})
        self.assertNotIn("<script>", md)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", md)
        self.assertIn(UNAVAILABLE_PRONUNCIATION_MSG, md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
