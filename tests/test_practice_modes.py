"""Unit and mocked integration tests for Phase 7: Five Conversation Practice Modes."""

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from services.feedback_service import (  # noqa: E402
    GeminiFeedbackService,
    build_feedback_system_instruction,
)
from services.gemini_service import (  # noqa: E402
    GeminiConversationService,
    build_conversation_system_instruction,
)
from services.speech_service import GeminiSpeechService  # noqa: E402
from utils.practice_modes import (  # noqa: E402
    DEFAULT_PRACTICE_MODE,
    PRACTICE_MODE_NAMES,
    PRACTICE_MODES,
    get_opening_history,
    get_practice_mode,
)


class _FakeModels:
    def __init__(self, responses=None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.responses.pop(0) if self.responses else {"conversation_reply": "Tell me more!"}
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
        "grammar_corrections": [],
        "corrected_sentence": None,
        "vocabulary_suggestions": [],
        "fluency_tips": ["Keep your response concise and focused."],
        "personalized_exercise": None,
        "encouragement": "Good practice!",
    }


class TestPracticeModeConfigurations(unittest.TestCase):
    def test_all_five_modes_defined_with_roles_openings_and_focus(self) -> None:
        expected = (
            "Everyday Conversation",
            "Job Interview",
            "Travel English",
            "Presentation Practice",
            "Group Discussion",
        )
        self.assertEqual(PRACTICE_MODE_NAMES, expected)
        self.assertEqual(DEFAULT_PRACTICE_MODE, "Everyday Conversation")

        for name in expected:
            cfg = get_practice_mode(name)
            self.assertEqual(cfg.name, name)
            self.assertTrue(cfg.short_description)
            self.assertTrue(cfg.scenario_info)
            self.assertTrue(cfg.ai_role)
            self.assertTrue(cfg.role_instructions)
            self.assertTrue(cfg.feedback_focus)
            self.assertTrue(cfg.opening_message)

            opening = get_opening_history(name)
            self.assertEqual(len(opening), 1)
            self.assertEqual(opening[0]["role"], "assistant")
            self.assertEqual(opening[0]["content"], cfg.opening_message)

        # Group Discussion must explicitly indicate viewpoints are simulated (no real people).
        gd = PRACTICE_MODES["Group Discussion"]
        self.assertIn("no real", gd.opening_message.lower())
        self.assertIn("no real", gd.scenario_info.lower())

        # Unknown mode falls back safely to default.
        self.assertEqual(get_practice_mode("Unknown Mode").name, DEFAULT_PRACTICE_MODE)

    def test_mode_specific_prompt_construction_and_no_repeated_questions(self) -> None:
        for name in PRACTICE_MODE_NAMES:
            conv_prompt = build_conversation_system_instruction(name)
            fb_prompt = build_feedback_system_instruction(name)
            cfg = get_practice_mode(name)

            self.assertIn(cfg.name, conv_prompt)
            self.assertIn(cfg.ai_role, conv_prompt)
            self.assertIn("do not repeat questions", conv_prompt.lower())

            self.assertIn(cfg.name, fb_prompt)
            self.assertIn(cfg.ai_role, fb_prompt)
            self.assertIn(cfg.feedback_focus, fb_prompt)
            self.assertIn("avoid repeating earlier questions", fb_prompt.lower())


class TestModePersistenceSwitchingAndIsolation(unittest.TestCase):
    def test_mode_persists_across_text_and_speech_turns_with_exact_api_counts(self) -> None:
        speech_models = _FakeModels(
            responses=[
                {
                    "transcript": "I built a web app using Python and SQLite.",
                    "pronunciation_observations": ["Clear delivery."],
                    "difficult_words_or_sounds": [],
                    "stress_and_rhythm_tips": ["Maintain steady pacing."],
                    "pronunciation_exercise": None,
                    "observations_available": True,
                }
            ]
        )
        fb_models = _FakeModels(
            responses=[
                _fb_json("Great introduction! What technical challenges did you solve?"),
                _fb_json("Nice project! How did you test the database queries?"),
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

        # Selecting Job Interview before any turns switches immediately with 0 API calls.
        idle_hist = get_opening_history(DEFAULT_PRACTICE_MODE)
        switch_res = speakmate_app.handle_mode_select(
            "Job Interview",
            DEFAULT_PRACTICE_MODE,
            idle_hist,
            "",
            None,
            sid,
        )
        self.assertEqual(switch_res[0], "Job Interview")
        self.assertFalse(switch_res[4]["visible"])  # No confirmation needed when idle.
        self.assertEqual(switch_res[6], get_opening_history("Job Interview"))
        self.assertEqual(len(fb_models.calls), 0)
        self.assertEqual(len(speech_models.calls), 0)

        # Turn 1 (typed) in Job Interview -> 1 API call.
        busy1, ep1, *_ = speakmate_app.begin_text_action("I am a CS junior.", False, sid)
        typed_out = speakmate_app.execute_text_with_phase6_step(
            "I am a CS junior.",
            switch_res[6],
            {},
            busy1,
            sid,
            ep1,
            feedback_service=fb_svc,
            practice_mode="Job Interview",
        )
        self.assertEqual(len(fb_models.calls), 1)
        self.assertIn("Active Practice Mode: Job Interview", fb_models.calls[0]["config"].system_instruction)
        self.assertEqual(typed_out[3]["practice_mode"], "Job Interview")

        # Turn 2 (spoken) in Job Interview -> 1 speech call + 1 feedback call = 2 calls.
        with tempfile.TemporaryDirectory() as tmp:
            wav = _wav_file(Path(tmp) / "interview.wav")
            tr_text, meta, _ = speakmate_app.handle_transcribe_audio(
                str(wav), speech_service=speech_svc
            )
        self.assertEqual(len(speech_models.calls), 1)

        busy2, ep2, *_ = speakmate_app.begin_text_action(tr_text, False, sid)
        spoken_out = speakmate_app.execute_send_transcript_with_phase6_step(
            tr_text,
            typed_out[0],
            meta,
            typed_out[3],
            busy2,
            sid,
            ep2,
            feedback_service=fb_svc,
            practice_mode="Job Interview",
        )
        self.assertEqual(len(fb_models.calls), 2)
        self.assertEqual(len(speech_models.calls), 1)
        self.assertIn("Active Practice Mode: Job Interview", fb_models.calls[1]["config"].system_instruction)
        self.assertEqual(spoken_out[5]["practice_mode"], "Job Interview")
        # Both typed and spoken turns share the continuous Job Interview history.
        self.assertEqual(len(spoken_out[0]), 5)  # opening + 2 user + 2 assistant

    def test_mode_switch_requires_confirmation_and_prevents_contamination(self) -> None:
        fb_models = _FakeModels(
            responses=[
                _fb_json("Airport reply!"),
                _fb_json("Old Travel response that must be discarded if stale."),
                _fb_json("Presentation reply!"),
            ]
        )
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fb_models),
        )
        sid = speakmate_app._new_session_id()

        # Start in Travel English with one user turn.
        travel_hist = get_opening_history("Travel English")
        b1, ep1, *_ = speakmate_app.begin_text_action("Where is Gate 5?", False, sid)
        travel_out = speakmate_app.execute_text_with_phase6_step(
            "Where is Gate 5?",
            travel_hist,
            {},
            b1,
            sid,
            ep1,
            feedback_service=fb_svc,
            practice_mode="Travel English",
        )
        active_hist = travel_out[0]
        self.assertEqual(len(active_hist), 3)

        # User tries switching to Presentation Practice -> confirmation prompt shown, history kept.
        pending_res = speakmate_app.handle_mode_select(
            "Presentation Practice",
            "Travel English",
            active_hist,
            "",
            None,
            sid,
        )
        self.assertEqual(pending_res[0], "Travel English")
        self.assertEqual(pending_res[1], "Presentation Practice")
        self.assertTrue(pending_res[4]["visible"])
        self.assertIn("Travel English", pending_res[5])
        self.assertIn("Presentation Practice", pending_res[5])
        self.assertEqual(pending_res[6], gr.skip())  # Existing history untouched.

        # Cancel keeps Travel English and hides confirmation.
        cancel_res = speakmate_app.cancel_mode_switch("Travel English")
        self.assertEqual(cancel_res[0], "Travel English")
        self.assertEqual(cancel_res[1], "")
        self.assertEqual(cancel_res[2], "Travel English")
        self.assertFalse(cancel_res[3]["visible"])

        # Suppose an old Travel request starts before user confirms switch.
        busy_old, stale_ep, *_ = speakmate_app.begin_text_action("Is Gate 5 near?", False, sid)

        # Now user selects and confirms switch to Presentation Practice.
        confirm_res = speakmate_app.confirm_mode_switch(
            "Presentation Practice", "Travel English", sid
        )
        self.assertEqual(confirm_res[0], "Presentation Practice")
        self.assertEqual(confirm_res[1], "")
        self.assertEqual(confirm_res[2], "Presentation Practice")
        self.assertFalse(confirm_res[4]["visible"])
        self.assertEqual(confirm_res[6], get_opening_history("Presentation Practice"))
        self.assertIsNone(confirm_res[9])   # audio_input cleared
        self.assertEqual(confirm_res[10], "")  # transcript cleared
        self.assertEqual(confirm_res[11], {})  # speech_metadata cleared
        self.assertEqual(confirm_res[12], {})  # feedback_state cleared

        # Old Travel request finishes late -> MUST be discarded so Travel context never leaks!
        stale_out = speakmate_app.execute_text_with_phase6_step(
            "Is Gate 5 near?",
            active_hist,
            {},
            busy_old,
            sid,
            stale_ep,
            feedback_service=fb_svc,
            practice_mode="Travel English",
        )
        self.assertEqual(stale_out, tuple(gr.skip() for _ in range(17)))

        # New Presentation turn sends ONLY Presentation history (no Travel messages!).
        b2, ep2, *_ = speakmate_app.begin_text_action("My topic is AI in education.", False, sid)
        speakmate_app.execute_text_with_phase6_step(
            "My topic is AI in education.",
            confirm_res[6],
            {},
            b2,
            sid,
            ep2,
            feedback_service=fb_svc,
            practice_mode="Presentation Practice",
        )
        sent_contents = fb_models.calls[-1]["contents"]
        combined_texts = " ".join(
            part.text for c in sent_contents for part in c.parts if getattr(part, "text", None)
        )
        self.assertNotIn("Gate 5", combined_texts)
        self.assertIn("Presentation Practice", combined_texts)

    def test_reset_keeps_active_mode_and_sessions_stay_isolated(self) -> None:
        sid_a = speakmate_app._new_session_id()
        sid_b = speakmate_app._new_session_id()

        # Session A switches to Group Discussion; Session B stays in Everyday Conversation.
        res_a = speakmate_app.handle_mode_select(
            "Group Discussion",
            DEFAULT_PRACTICE_MODE,
            get_opening_history(DEFAULT_PRACTICE_MODE),
            "",
            None,
            sid_a,
        )
        self.assertEqual(res_a[0], "Group Discussion")
        self.assertEqual(speakmate_app._get_session_epoch(sid_b), 0)

        # Resetting Session A restarts fresh in Group Discussion (preserving selected mode).
        reset_a = speakmate_app.reset_conversation_with_phase7(sid_a, "Group Discussion")
        self.assertEqual(reset_a[0], "Group Discussion")
        self.assertEqual(reset_a[6], get_opening_history("Group Discussion"))
        self.assertEqual(reset_a[12], {})  # feedback cleared
        self.assertFalse(reset_a[15]["visible"])  # speech metrics hidden
        self.assertFalse(reset_a[18]["visible"])  # pronunciation panel hidden

        # Clear Recording preserves history and does not change active mode.
        cleared = speakmate_app.clear_recording_with_phase6()
        self.assertIsNone(cleared[0])
        self.assertEqual(cleared[1], "")
        self.assertEqual(cleared[2], {})

    def test_gemini_conversation_service_supports_practice_mode(self) -> None:
        fake_models = _FakeModels(responses=["Sure! Where would you like to go?"])
        conv = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        reply = conv.generate_reply("How do I get to the train station?", [], practice_mode="Travel English")
        self.assertEqual(reply, "Sure! Where would you like to go?")
        self.assertIn("Active Practice Mode: Travel English", fake_models.calls[0]["config"].system_instruction)


def _extract_output_names_from_ast(node: ast.AST, action_button_names: list[str]) -> list[str]:
    """Resolve a Gradio outputs=[...] AST node into ordered component variable names."""
    if isinstance(node, ast.Name) and node.id == "mode_reset_outputs":
        return list(speakmate_app.MODE_RESET_OUTPUT_KEYS)
    if isinstance(node, ast.List):
        names: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Name):
                names.append(elt.id)
            elif isinstance(elt, ast.Starred) and isinstance(elt.value, ast.Name):
                if elt.value.id == "action_buttons":
                    names.extend(action_button_names)
        return names
    return []


class TestGradioCallbackContracts(unittest.TestCase):
    """Verify exact output counts & ordering against build_app() registered definitions."""

    def test_registered_gradio_outputs_and_dropdown_input_event_in_build_app(self) -> None:
        app_path = PROJECT_ROOT / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"))
        build_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_app"
        )

        # Extract `action_buttons` and `mode_reset_outputs` definitions inside build_app.
        action_button_names: list[str] = []
        mode_reset_names: list[str] = []
        event_calls: list[tuple[str, str, str, list[str]]] = []

        for node in ast.walk(build_fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target_id = node.targets[0].id
                if target_id == "action_buttons" and isinstance(node.value, ast.List):
                    action_button_names = [
                        e.id for e in node.value.elts if isinstance(e, ast.Name)
                    ]
                elif target_id == "mode_reset_outputs" and isinstance(node.value, ast.List):
                    mode_reset_names = _extract_output_names_from_ast(
                        node.value, action_button_names
                    )

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                method = node.func.attr
                if method in ("click", "input", "change", "submit", "then"):
                    owner = (
                        node.func.value.id
                        if isinstance(node.func.value, ast.Name)
                        else ""
                    )
                    fn_name = ""
                    out_names: list[str] = []
                    for kw in node.keywords:
                        if kw.arg == "fn" and isinstance(kw.value, ast.Name):
                            fn_name = kw.value.id
                        elif kw.arg == "outputs":
                            out_names = _extract_output_names_from_ast(
                                kw.value, action_button_names
                            )
                    event_calls.append((owner, method, fn_name, out_names))

        self.assertEqual(tuple(mode_reset_names), speakmate_app.MODE_RESET_OUTPUT_KEYS)
        self.assertEqual(len(mode_reset_names), 27)

        # Dropdown must use .input (user-initiated only), never .change.
        dropdown_events = [c for c in event_calls if c[0] == "mode_dropdown"]
        self.assertEqual([(c[1], c[2]) for c in dropdown_events], [("input", "handle_mode_select")])

        # Verify every registered callback's output tuple matches its canonical spec.
        by_fn = {fn: outs for _, _, fn, outs in event_calls if fn}
        self.assertEqual(tuple(by_fn["handle_mode_select"]), speakmate_app.MODE_RESET_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["confirm_mode_switch"]), speakmate_app.MODE_RESET_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["reset_conversation_with_phase7"]), speakmate_app.MODE_RESET_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["cancel_mode_switch"]), speakmate_app.CANCEL_MODE_SWITCH_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["begin_transcription"]), speakmate_app.BEGIN_ACTION_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["begin_transcript_send"]), speakmate_app.BEGIN_ACTION_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["begin_typed_send"]), speakmate_app.BEGIN_ACTION_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["on_transcribe"]), speakmate_app.TRANSCRIBE_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["on_send_text"]), speakmate_app.SEND_TEXT_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["on_send_transcript"]), speakmate_app.SEND_TRANSCRIPT_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["clear_recording_with_phase6"]), speakmate_app.CLEAR_RECORDING_OUTPUT_KEYS)
        self.assertEqual(tuple(by_fn["resolve_voice_dropdown_update"]), speakmate_app.VOICE_REFRESH_OUTPUT_KEYS)

    def _map_mode_reset(self, result: tuple) -> dict[str, object]:
        self.assertEqual(len(result), len(speakmate_app.MODE_RESET_OUTPUT_KEYS))
        return dict(zip(speakmate_app.MODE_RESET_OUTPUT_KEYS, result, strict=True))

    def test_contract_idle_mode_switching(self) -> None:
        sid = speakmate_app._new_session_id()
        res = speakmate_app.handle_mode_select(
            "Travel English",
            DEFAULT_PRACTICE_MODE,
            get_opening_history(DEFAULT_PRACTICE_MODE),
            "",
            None,
            sid,
        )
        mapped = self._map_mode_reset(res)
        self.assertEqual(mapped["active_mode_state"], "Travel English")
        self.assertEqual(mapped["pending_mode_state"], "")
        self.assertEqual(mapped["mode_dropdown"], "Travel English")
        self.assertIn("Travel English", mapped["mode_info_md"])
        self.assertFalse(mapped["mode_switch_group"]["visible"])
        self.assertEqual(mapped["mode_switch_prompt_md"], "")
        self.assertEqual(mapped["session_history"], get_opening_history("Travel English"))
        self.assertEqual(mapped["chatbot"], get_opening_history("Travel English"))
        self.assertEqual(mapped["message_input"], "")
        self.assertIsNone(mapped["audio_input"])
        self.assertEqual(mapped["transcript_input"], "")
        self.assertEqual(mapped["speech_metadata_state"], {})
        self.assertEqual(mapped["feedback_state"], {})
        self.assertFalse(mapped["speech_metrics_group"]["visible"])
        self.assertFalse(mapped["pronunciation_fluency_group"]["visible"])
        self.assertFalse(mapped["in_flight_state"])
        self.assertTrue(mapped["send_button"]["interactive"])
        self.assertTrue(mapped["transcribe_button"]["interactive"])
        self.assertTrue(mapped["send_transcript_button"]["interactive"])

    def test_contract_active_session_mode_switching(self) -> None:
        sid = speakmate_app._new_session_id()
        active_hist = [
            *get_opening_history("Everyday Conversation"),
            {"role": "user", "content": "I like reading."},
            {"role": "assistant", "content": "What books do you enjoy?"},
        ]
        res = speakmate_app.handle_mode_select(
            "Job Interview",
            "Everyday Conversation",
            active_hist,
            "",
            None,
            sid,
        )
        mapped = self._map_mode_reset(res)
        self.assertEqual(mapped["active_mode_state"], "Everyday Conversation")
        self.assertEqual(mapped["pending_mode_state"], "Job Interview")
        self.assertEqual(mapped["mode_dropdown"], gr.skip())
        self.assertEqual(mapped["mode_info_md"], gr.skip())
        self.assertTrue(mapped["mode_switch_group"]["visible"])
        self.assertIn("Job Interview", mapped["mode_switch_prompt_md"])
        # Every session/panel output (indices 6..25) must be gr.skip() so nothing is cleared!
        for key in speakmate_app.MODE_RESET_OUTPUT_KEYS[6:]:
            self.assertEqual(mapped[key], gr.skip(), f"Expected gr.skip() for {key}")

    def test_contract_selecting_currently_active_mode(self) -> None:
        sid = speakmate_app._new_session_id()
        active_hist = [
            *get_opening_history("Travel English"),
            {"role": "user", "content": "Where is gate 4?"},
        ]
        res = speakmate_app.handle_mode_select(
            "Travel English",
            "Travel English",
            active_hist,
            "",
            None,
            sid,
        )
        mapped = self._map_mode_reset(res)
        self.assertEqual(mapped["active_mode_state"], "Travel English")
        self.assertEqual(mapped["pending_mode_state"], "")
        self.assertFalse(mapped["mode_switch_group"]["visible"])
        for key in speakmate_app.MODE_RESET_OUTPUT_KEYS[6:]:
            self.assertEqual(mapped[key], gr.skip(), f"Expected gr.skip() for {key}")

    def test_contract_confirm_and_cancel_mode_switch(self) -> None:
        sid = speakmate_app._new_session_id()
        confirm_res = speakmate_app.confirm_mode_switch(
            "Presentation Practice", "Everyday Conversation", sid
        )
        mapped_confirm = self._map_mode_reset(confirm_res)
        self.assertEqual(mapped_confirm["active_mode_state"], "Presentation Practice")
        self.assertEqual(mapped_confirm["pending_mode_state"], "")
        self.assertEqual(mapped_confirm["mode_dropdown"], "Presentation Practice")
        self.assertFalse(mapped_confirm["mode_switch_group"]["visible"])
        self.assertEqual(
            mapped_confirm["session_history"],
            get_opening_history("Presentation Practice"),
        )
        self.assertTrue(mapped_confirm["send_transcript_button"]["interactive"])

        cancel_res = speakmate_app.cancel_mode_switch("Everyday Conversation")
        self.assertEqual(len(cancel_res), len(speakmate_app.CANCEL_MODE_SWITCH_OUTPUT_KEYS))
        mapped_cancel = dict(
            zip(speakmate_app.CANCEL_MODE_SWITCH_OUTPUT_KEYS, cancel_res, strict=True)
        )
        self.assertEqual(mapped_cancel["active_mode_state"], "Everyday Conversation")
        self.assertEqual(mapped_cancel["pending_mode_state"], "")
        self.assertEqual(mapped_cancel["mode_dropdown"], "Everyday Conversation")
        self.assertFalse(mapped_cancel["mode_switch_group"]["visible"])
        self.assertEqual(mapped_cancel["mode_switch_prompt_md"], "")

    def test_contract_pending_recording_or_transcript_triggers_confirmation(self) -> None:
        sid = speakmate_app._new_session_id()
        idle_hist = get_opening_history("Everyday Conversation")

        # 1) Pending transcript (no sent user turns yet)
        res_tr = speakmate_app.handle_mode_select(
            "Group Discussion",
            "Everyday Conversation",
            idle_hist,
            "Unsent spoken transcript",
            None,
            sid,
        )
        mapped_tr = self._map_mode_reset(res_tr)
        self.assertTrue(mapped_tr["mode_switch_group"]["visible"])
        self.assertEqual(mapped_tr["pending_mode_state"], "Group Discussion")
        self.assertEqual(mapped_tr["transcript_input"], gr.skip())

        # 2) Pending audio recording (no transcript or sent user turns yet)
        res_audio = speakmate_app.handle_mode_select(
            "Job Interview",
            "Everyday Conversation",
            idle_hist,
            "",
            "temp_recording.wav",
            sid,
        )
        mapped_audio = self._map_mode_reset(res_audio)
        self.assertTrue(mapped_audio["mode_switch_group"]["visible"])
        self.assertEqual(mapped_audio["pending_mode_state"], "Job Interview")
        self.assertEqual(mapped_audio["audio_input"], gr.skip())

    def test_contract_reset_selected_mode(self) -> None:
        sid = speakmate_app._new_session_id()
        res = speakmate_app.reset_conversation_with_phase7(sid, "Job Interview")
        mapped = self._map_mode_reset(res)
        self.assertEqual(mapped["active_mode_state"], "Job Interview")
        self.assertEqual(mapped["mode_dropdown"], "Job Interview")
        self.assertFalse(mapped["mode_switch_group"]["visible"])
        self.assertEqual(mapped["session_history"], get_opening_history("Job Interview"))
        self.assertEqual(mapped["chatbot"], get_opening_history("Job Interview"))
        self.assertEqual(mapped["feedback_state"], {})
        self.assertEqual(mapped["grammar_feedback_md"], speakmate_app.EMPTY_GRAMMAR_MD)
        self.assertFalse(mapped["in_flight_state"])
        self.assertTrue(mapped["send_button"]["interactive"])
        self.assertTrue(mapped["transcribe_button"]["interactive"])
        self.assertTrue(mapped["send_transcript_button"]["interactive"])

    def test_contract_invalid_or_unexpected_mode_values(self) -> None:
        sid = speakmate_app._new_session_id()
        active_hist = [
            *get_opening_history("Job Interview"),
            {"role": "user", "content": "I worked on Python APIs."},
        ]
        for bad_val in ("Invalid Mode", "", None):
            res = speakmate_app.handle_mode_select(
                bad_val,  # type: ignore[arg-type]
                "Job Interview",
                active_hist,
                "",
                None,
                sid,
            )
            mapped = self._map_mode_reset(res)
            self.assertEqual(mapped["active_mode_state"], "Job Interview")
            self.assertEqual(mapped["pending_mode_state"], "")
            self.assertEqual(mapped["mode_dropdown"], "Job Interview")
            self.assertFalse(mapped["mode_switch_group"]["visible"])
            for key in speakmate_app.MODE_RESET_OUTPUT_KEYS[6:]:
                self.assertEqual(mapped[key], gr.skip(), f"Expected gr.skip() for {key}")

        # confirm_mode_switch with invalid pending mode preserves active mode cleanly.
        confirm_bad = speakmate_app.confirm_mode_switch("NonExistent", "Job Interview", sid)
        mapped_bad_confirm = self._map_mode_reset(confirm_bad)
        self.assertEqual(mapped_bad_confirm["active_mode_state"], "Job Interview")
        self.assertEqual(mapped_bad_confirm["session_history"], get_opening_history("Job Interview"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
