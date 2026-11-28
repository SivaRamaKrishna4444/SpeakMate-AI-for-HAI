"""Deterministic unit and callback-contract tests for Phase 8 AI Spoken Responses."""

from __future__ import annotations

import ast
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
from google.genai import errors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from services.feedback_service import GeminiFeedbackService  # noqa: E402
from services.speech_service import GeminiSpeechService  # noqa: E402
from utils import speech_playback  # noqa: E402
from utils.practice_modes import DEFAULT_PRACTICE_MODE, get_opening_history  # noqa: E402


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


def _wav_file(path: Path) -> Path:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    pcm16 = (np.sin(2.0 * np.pi * 440.0 * t) * 8000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())
    path.write_bytes(buf.getvalue())
    return path


def _fb_json(reply: str) -> dict:
    return {
        "conversation_reply": reply,
        "grammar_corrections": [
            {
                "original": "goed",
                "corrected": "went",
                "explanation": "Irregular past tense.",
            }
        ],
        "corrected_sentence": "I went to the library.",
        "vocabulary_suggestions": [
            {
                "original_word": "good",
                "suggested_word": "helpful",
                "meaning": "Useful",
                "example": "This practice was helpful.",
            }
        ],
        "fluency_tips": ["Keep your sentences short and clear."],
        "personalized_exercise": "Practice past-tense verbs.",
        "encouragement": "Great job!",
    }


class TestSpeechPlaybackHelpers(unittest.TestCase):
    def test_clamp_speech_rate_enforces_bounds(self) -> None:
        self.assertEqual(speech_playback.clamp_speech_rate(0.5), 0.75)
        self.assertEqual(speech_playback.clamp_speech_rate(0.75), 0.75)
        self.assertEqual(speech_playback.clamp_speech_rate(1.0), 1.0)
        self.assertEqual(speech_playback.clamp_speech_rate(1.25), 1.25)
        self.assertEqual(speech_playback.clamp_speech_rate(2.0), 1.25)
        self.assertEqual(speech_playback.clamp_speech_rate(None), 1.0)
        self.assertEqual(speech_playback.clamp_speech_rate("invalid"), 1.0)
        self.assertEqual(speech_playback.clamp_speech_rate(float("nan")), 1.0)

    def test_build_and_parse_tts_payload(self) -> None:
        raw = speech_playback.build_tts_payload(
            "Hello! What do you study?",
            should_play=True,
            epoch=2,
            mode="Everyday Conversation",
        )
        parsed = speech_playback.parse_tts_payload(raw)
        self.assertTrue(parsed["should_play"])
        self.assertEqual(parsed["text"], "Hello! What do you study?")
        self.assertEqual(parsed["epoch"], 2)
        self.assertEqual(parsed["mode"], "Everyday Conversation")
        self.assertTrue(parsed["request_id"])

        empty_raw = speech_playback.build_tts_payload("   ", should_play=True, epoch=1)
        empty_parsed = speech_playback.parse_tts_payload(empty_raw)
        self.assertFalse(empty_parsed["should_play"])
        self.assertEqual(empty_parsed["text"], "")
        self.assertEqual(empty_parsed["request_id"], "")

    def test_parse_english_voices_filters_non_english_and_handles_unsupported(self) -> None:
        payload = json.dumps(
            {
                "supported": True,
                "voices": [
                    {"name": "Google US English", "lang": "en-US"},
                    {"name": "Microsoft Zira", "lang": "en-US", "label": "Microsoft Zira (en-US)"},
                    {"name": "Google US English", "lang": "en-US"},
                    {"name": "Google francais", "lang": "fr-FR"},
                    {"name": "Google Hindi", "lang": "hi-IN"},
                ],
            }
        )
        choices, supported = speech_playback.parse_english_voices_payload(payload)
        self.assertTrue(supported)
        self.assertEqual(
            choices,
            [
                speech_playback.DEFAULT_VOICE_CHOICE,
                "Google US English (en-US)",
                "Microsoft Zira (en-US)",
            ],
        )

        # Preserves valid current selection, falls back if unavailable.
        upd_keep, status_keep = speech_playback.resolve_voice_dropdown_update(
            payload, "Microsoft Zira (en-US)"
        )
        self.assertEqual(upd_keep["value"], "Microsoft Zira (en-US)")
        self.assertIn("2 English browser voice", status_keep)

        upd_fallback, _ = speech_playback.resolve_voice_dropdown_update(
            payload, "Removed Voice (en-GB)"
        )
        self.assertEqual(upd_fallback["value"], speech_playback.DEFAULT_VOICE_CHOICE)

        # Unsupported browser fallback.
        unsupported_json = json.dumps({"supported": False, "voices": []})
        upd_unsup, status_unsup = speech_playback.resolve_voice_dropdown_update(
            unsupported_json, speech_playback.DEFAULT_VOICE_CHOICE
        )
        self.assertEqual(upd_unsup["value"], speech_playback.DEFAULT_VOICE_CHOICE)
        self.assertIn("not supported", status_unsup.lower())

    def test_js_helpers_avoid_unsafe_dom_html_or_eval(self) -> None:
        all_js = "\n".join(
            [
                speech_playback.INIT_AND_COLLECT_VOICES_JS,
                speech_playback.COLLECT_VOICES_JS,
                speech_playback.AUTO_SPEAK_JS,
                speech_playback.REPLAY_LATEST_JS,
                speech_playback.STOP_SPEAKING_JS,
                speech_playback.STOP_FOR_RECORDING_JS,
                speech_playback.CANCEL_ON_RESET_JS,
            ]
        )
        self.assertNotIn("innerHTML", all_js)
        self.assertNotIn("eval(", all_js)
        self.assertIn("SpeechSynthesisUtterance", all_js)
        self.assertIn("voiceschanged", all_js)
        self.assertIn("not-allowed", all_js)


class TestPhase8TurnTakingAndContracts(unittest.TestCase):
    def test_typed_and_spoken_turns_emit_only_conversational_reply_and_keep_api_counts(self) -> None:
        speech_models = _FakeModels(
            responses=[
                {
                    "transcript": "I goed to the library.",
                    "pronunciation_observations": ["Clear voice."],
                    "difficult_words_or_sounds": [],
                    "stress_and_rhythm_tips": [],
                    "pronunciation_exercise": None,
                    "observations_available": True,
                }
            ]
        )
        fb_models = _FakeModels(
            responses=[
                _fb_json("Nice! What did you read at the library?"),
                _fb_json("Great! Could you tell me about your favorite project?"),
            ]
        )
        speech_svc = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(speech_models),
        )
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fb_models),
        )
        sid = speakmate_app._new_session_id()

        # 1) Typed turn -> exactly 1 API call, TTS speaks ONLY conversation_reply.
        busy1, ep1, *_ = speakmate_app.begin_text_action("I goed to the library.", False, sid)
        typed_res = speakmate_app.execute_text_with_phase8_step(
            "I goed to the library.",
            get_opening_history(DEFAULT_PRACTICE_MODE),
            {},
            busy1,
            sid,
            ep1,
            feedback_service=fb_svc,
            practice_mode=DEFAULT_PRACTICE_MODE,
        )
        self.assertEqual(len(typed_res), len(speakmate_app.SEND_TEXT_OUTPUT_KEYS))
        self.assertEqual(len(fb_models.calls), 1)
        payload1 = speech_playback.parse_tts_payload(typed_res[-1])
        self.assertTrue(payload1["should_play"])
        self.assertEqual(payload1["text"], "Nice! What did you read at the library?")
        self.assertNotIn("grammar_corrections", payload1["text"])
        self.assertNotIn("helpful", payload1["text"])
        self.assertEqual(payload1["epoch"], ep1)

        # 2) Spoken turn in Job Interview -> 1 speech + 1 feedback = 2 API calls total.
        with tempfile.TemporaryDirectory() as tmp:
            wav = _wav_file(Path(tmp) / "voice.wav")
            tr_text, meta, _ = speakmate_app.handle_transcribe_audio(
                str(wav), speech_service=speech_svc
            )
        busy2, ep2, *_ = speakmate_app.begin_text_action(tr_text, False, sid)
        spoken_res = speakmate_app.execute_send_transcript_with_phase8_step(
            tr_text,
            get_opening_history("Job Interview"),
            meta,
            {},
            busy2,
            sid,
            ep2,
            feedback_service=fb_svc,
            practice_mode="Job Interview",
        )
        self.assertEqual(len(spoken_res), len(speakmate_app.SEND_TRANSCRIPT_OUTPUT_KEYS))
        self.assertEqual(len(speech_models.calls), 1)
        self.assertEqual(len(fb_models.calls), 2)
        payload2 = speech_playback.parse_tts_payload(spoken_res[-1])
        self.assertTrue(payload2["should_play"])
        self.assertEqual(
            payload2["text"],
            "Great! Could you tell me about your favorite project?",
        )
        self.assertEqual(payload2["mode"], "Job Interview")
        self.assertNotEqual(payload1["request_id"], payload2["request_id"])

        # Voice refresh requires 0 API calls.
        speech_playback.resolve_voice_dropdown_update('{"supported": true, "voices": []}', None)
        self.assertEqual(len(speech_models.calls), 1)
        self.assertEqual(len(fb_models.calls), 2)

    def test_error_responses_do_not_trigger_tts_playback(self) -> None:
        err_503 = errors.APIError(503, {"error": {"message": "busy"}}, None)
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(_FakeModels(side_effects=[err_503, err_503])),
        )
        sid = speakmate_app._new_session_id()
        busy, ep, *_ = speakmate_app.begin_text_action("Hello", False, sid)
        res = speakmate_app.execute_text_with_phase8_step(
            "Hello",
            get_opening_history(DEFAULT_PRACTICE_MODE),
            {},
            busy,
            sid,
            ep,
            feedback_service=fb_svc,
        )
        self.assertEqual(len(res), len(speakmate_app.SEND_TEXT_OUTPUT_KEYS))
        self.assertTrue(res[11]["visible"])  # error_banner visible
        self.assertEqual(res[-1], gr.skip())  # tts_payload_box not updated to play error

    def test_stale_response_and_reset_and_mode_switch_clear_tts_payload(self) -> None:
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(
                _FakeModels(responses=[_fb_json("Old stale spoken reply.")])
            ),
        )
        sid = speakmate_app._new_session_id()
        busy, stale_ep, *_ = speakmate_app.begin_text_action("Hello", False, sid)

        # User resets conversation -> clears tts_payload_box and bumps epoch.
        reset_res = speakmate_app.reset_conversation_with_phase7(sid, "Travel English")
        self.assertEqual(len(reset_res), len(speakmate_app.MODE_RESET_OUTPUT_KEYS))
        reset_payload = speech_playback.parse_tts_payload(reset_res[-1])
        self.assertFalse(reset_payload["should_play"])
        self.assertEqual(reset_payload["text"], "")
        self.assertGreater(reset_payload["epoch"], stale_ep)

        # Stale request finishing later returns gr.skip() across all 18 / 20 outputs.
        stale_text = speakmate_app.execute_text_with_phase8_step(
            "Hello", [], {}, busy, sid, stale_ep, feedback_service=fb_svc
        )
        self.assertEqual(
            stale_text, tuple(gr.skip() for _ in range(len(speakmate_app.SEND_TEXT_OUTPUT_KEYS)))
        )

        stale_tr = speakmate_app.execute_send_transcript_with_phase8_step(
            "Hello", [], {}, {}, busy, sid, stale_ep, feedback_service=fb_svc
        )
        self.assertEqual(
            stale_tr,
            tuple(gr.skip() for _ in range(len(speakmate_app.SEND_TRANSCRIPT_OUTPUT_KEYS))),
        )

        # Confirmed mode switch also clears tts_payload_box and bumps epoch.
        confirm_res = speakmate_app.confirm_mode_switch("Job Interview", "Travel English", sid)
        confirm_payload = speech_playback.parse_tts_payload(confirm_res[-1])
        self.assertFalse(confirm_payload["should_play"])
        self.assertEqual(confirm_payload["text"], "")
        self.assertGreater(confirm_payload["epoch"], reset_payload["epoch"])

    def test_build_app_registers_phase8_voice_events_in_ast(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        build_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_app"
        )

        js_hooks: list[tuple[str, str, str]] = []
        for node in ast.walk(build_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                method = node.func.attr
                for kw in node.keywords:
                    if kw.arg == "js" and isinstance(kw.value, ast.Name):
                        js_hooks.append((owner, method, kw.value.id))

        hook_set = set(js_hooks)
        self.assertIn(("demo", "load", "INIT_AND_COLLECT_VOICES_JS"), hook_set)
        self.assertIn(("refresh_voices_button", "click", "COLLECT_VOICES_JS"), hook_set)
        self.assertIn(("replay_button", "click", "REPLAY_LATEST_JS"), hook_set)
        self.assertIn(("stop_speaking_button", "click", "STOP_SPEAKING_JS"), hook_set)
        self.assertIn(("audio_input", "start_recording", "STOP_FOR_RECORDING_JS"), hook_set)
        self.assertIn(("send_tr_reply_event", "then", "AUTO_SPEAK_JS"), hook_set)
        self.assertIn(("send_reply_event", "then", "AUTO_SPEAK_JS"), hook_set)
        self.assertIn(("submit_reply_event", "then", "AUTO_SPEAK_JS"), hook_set)
        self.assertIn(("mode_select_event", "then", "CANCEL_ON_RESET_JS"), hook_set)
        self.assertIn(("confirm_switch_event", "then", "CANCEL_ON_RESET_JS"), hook_set)
        self.assertIn(("reset_event", "then", "CANCEL_ON_RESET_JS"), hook_set)


if __name__ == "__main__":
    unittest.main(verbosity=2)
