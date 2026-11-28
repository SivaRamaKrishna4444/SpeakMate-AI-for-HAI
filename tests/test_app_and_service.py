"""Unit and mocked integration tests for SpeakMate AI."""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors, types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import ConfigurationError, Settings, load_settings  # noqa: E402
from services.gemini_service import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    MAX_HISTORY_MESSAGES,
    PER_ATTEMPT_TIMEOUT_MS,
    GeminiConversationService,
    GeminiServiceError,
    bound_conversation_history,
    build_gemini_contents,
)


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
            return SimpleNamespace(text=outcome)
        text = (
            self.responses.pop(0)
            if self.responses
            else "That sounds great! What do you enjoy most about it?"
        )
        return SimpleNamespace(text=text)


class _FakeClient:
    def __init__(self, models) -> None:
        self.models = models


def _dummy_settings(
    primary: str = "gemini-3.5-flash-lite",
    fallback: str = "gemini-3.1-flash-lite",
) -> Settings:
    return Settings(
        gemini_api_key="dummy-test-key",
        gemini_model=primary,
        gemini_fallback_model=fallback,
        gemini_tts_model="",
    )


class TestConfig(unittest.TestCase):
    def test_missing_api_key_raises_clear_error_without_exposing_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "GEMINI_API_KEY=\nGEMINI_MODEL=gemini-3.5-flash-lite\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"GEMINI_API_KEY": "", "GEMINI_MODEL": "gemini-3.5-flash-lite"},
                clear=False,
            ):
                with self.assertRaises(ConfigurationError) as ctx:
                    load_settings(
                        env_path=env_path, require_api_key=True, require_model=True
                    )
                self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_settings_str_and_repr_never_expose_api_key(self) -> None:
        secret = "super-secret-value-12345"
        settings = Settings(
            gemini_api_key=secret,
            gemini_model="gemini-3.5-flash-lite",
            gemini_fallback_model="gemini-3.1-flash-lite",
            gemini_tts_model="",
        )
        self.assertNotIn(secret, repr(settings))
        self.assertNotIn(secret, str(settings))


class TestGeminiServiceOptimizationAndReliability(unittest.TestCase):
    def test_generation_config_uses_minimal_thinking_and_bounded_tokens(self) -> None:
        fake_models = _FakeModels(responses=["Hi! How was your day?"])
        service = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        reply = service.generate_reply("Hello!", [])
        self.assertEqual(reply, "Hi! How was your day?")
        self.assertEqual(len(fake_models.calls), 1)
        call = fake_models.calls[0]
        self.assertEqual(call["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call["config"].max_output_tokens, DEFAULT_MAX_OUTPUT_TOKENS)
        self.assertEqual(
            call["config"].thinking_config.thinking_level,
            types.ThinkingLevel.MINIMAL,
        )
        self.assertEqual(call["config"].http_options.timeout, PER_ATTEMPT_TIMEOUT_MS)
        self.assertEqual(call["config"].http_options.retry_options.attempts, 1)

    def test_history_is_bounded_while_preserving_opening_context(self) -> None:
        long_history = []
        for idx in range(10):
            long_history.append({"role": "user", "content": f"User turn {idx}"})
            long_history.append({"role": "assistant", "content": f"Bot turn {idx}"})

        bounded = bound_conversation_history(long_history, max_messages=MAX_HISTORY_MESSAGES)
        self.assertEqual(len(bounded), MAX_HISTORY_MESSAGES)
        # First exchange preserved for session context.
        self.assertEqual(bounded[0]["content"], "User turn 0")
        self.assertEqual(bounded[1]["content"], "Bot turn 0")
        # Most recent turns preserved.
        self.assertEqual(bounded[-2]["content"], "User turn 9")
        self.assertEqual(bounded[-1]["content"], "Bot turn 9")

    def test_fallback_runs_once_on_503_or_504_and_succeeds(self) -> None:
        for code in (503, 504):
            err = errors.APIError(code, {"error": {"message": "busy"}}, None)
            fake_models = _FakeModels(
                side_effects=[err, "Fallback worked! What did you study today?"]
            )
            service = GeminiConversationService(
                settings=_dummy_settings(),
                client=_FakeClient(fake_models),
            )
            reply = service.generate_reply("Hello", [])
            self.assertEqual(reply, "Fallback worked! What did you study today?")
            self.assertEqual(
                [c["model"] for c in fake_models.calls],
                ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
            )

    def test_no_retry_or_fallback_on_quota_429_or_auth_401(self) -> None:
        for code, expected_fragment in (
            (429, "http 429"),
            (401, "authentication failed"),
        ):
            err = errors.APIError(code, {"error": {"message": "blocked"}}, None)
            fake_models = _FakeModels(side_effects=[err, "Should not run"])
            service = GeminiConversationService(
                settings=_dummy_settings(),
                client=_FakeClient(fake_models),
            )
            with self.assertRaises(GeminiServiceError) as ctx:
                service.generate_reply("Hello", [])
            self.assertIn(expected_fragment, str(ctx.exception).lower())
            self.assertEqual(len(fake_models.calls), 1)

    def test_fallback_skipped_when_overall_deadline_exhausted(self) -> None:
        err = errors.APIError(504, {"error": {"message": "timeout"}}, None)
        fake_models = _FakeModels(side_effects=[err, "Should not run"])
        service = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
            overall_deadline_s=0.0,
        )
        with self.assertRaises(GeminiServiceError) as ctx:
            service.generate_reply("Hello", [])
        self.assertIn("too long", str(ctx.exception).lower())
        self.assertEqual(len(fake_models.calls), 1)

    def test_logs_only_metadata_and_never_secrets_or_student_text(self) -> None:
        secret = "secret-api-key-should-never-appear"
        student_msg = "My private practice sentence about Hyderabad"
        fake_models = _FakeModels(responses=["Nice! What do you like there?"])
        service = GeminiConversationService(
            settings=Settings(
                gemini_api_key=secret,
                gemini_model="gemini-3.5-flash-lite",
                gemini_fallback_model="gemini-3.1-flash-lite",
            ),
            client=_FakeClient(fake_models),
        )
        with self.assertLogs("speakmate.gemini", level=logging.INFO) as captured:
            service.generate_reply(student_msg, [])

        joined_logs = "\n".join(captured.output)
        self.assertIn("model=gemini-3.5-flash-lite", joined_logs)
        self.assertIn("status=success", joined_logs)
        self.assertIn("duration_s=", joined_logs)
        self.assertNotIn(secret, joined_logs)
        self.assertNotIn(student_msg, joined_logs)


class TestGradioHandlersAndUX(unittest.TestCase):
    def test_empty_input_rejected_without_api_call(self) -> None:
        fake_models = _FakeModels()
        service = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        in_flight, status_upd, err_upd, btn_upd = speakmate_app.begin_request("   ", False)
        self.assertFalse(in_flight)
        self.assertFalse(status_upd["visible"])
        self.assertTrue(err_upd["visible"])
        self.assertTrue(btn_upd["interactive"])

        history, chatbot_val, text_val, banner = speakmate_app.handle_user_message(
            "   ", [], service=service
        )
        self.assertEqual(history, [])
        self.assertEqual(chatbot_val, [])
        self.assertEqual(text_val, "   ")
        self.assertTrue(banner["visible"])
        self.assertEqual(len(fake_models.calls), 0)

    def test_begin_request_shows_thinking_and_blocks_duplicates(self) -> None:
        in_flight, status_upd, err_upd, btn_upd = speakmate_app.begin_request("Hello", False)
        self.assertTrue(in_flight)
        self.assertTrue(status_upd["visible"])
        self.assertIn("SpeakMate is thinking...", status_upd["value"])
        self.assertFalse(err_upd["visible"])
        self.assertFalse(btn_upd["interactive"])

        # Duplicate click while already in flight keeps request locked.
        in_flight_dup, _, _, btn_dup = speakmate_app.begin_request("Hello", True)
        self.assertTrue(in_flight_dup)
        self.assertFalse(btn_dup["interactive"])

    def test_context_retention_across_multiple_turns(self) -> None:
        fake_models = _FakeModels(
            responses=[
                "Nice to meet you, Aarav! What kind of music do you enjoy?",
                "You mentioned your name is Aarav!",
            ]
        )
        service = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )

        h1, c1, t1, b1 = speakmate_app.handle_user_message(
            "Hi, my name is Aarav.", [], service=service
        )
        self.assertEqual(len(h1), 2)
        self.assertEqual(h1, c1)
        self.assertEqual(t1, "")
        self.assertFalse(b1["visible"])

        h2, c2, t2, b2 = speakmate_app.handle_user_message(
            "What is my name?", h1, service=service
        )
        self.assertEqual(len(h2), 4)
        self.assertEqual(h2, c2)
        self.assertEqual(t2, "")
        self.assertFalse(b2["visible"])

        second_call_contents = fake_models.calls[1]["contents"]
        self.assertEqual([c.role for c in second_call_contents], ["user", "model", "user"])

    def test_failure_preserves_history_and_input_for_retry(self) -> None:
        err = errors.APIError(503, {"error": {"message": "busy"}}, None)
        fake_models = _FakeModels(
            side_effects=[err, err, "Great, let's practice! What is your favorite hobby?"]
        )
        service = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        initial_history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi! How are you?"},
        ]

        h_fail, c_fail, input_fail, banner_fail = speakmate_app.handle_user_message(
            "I want to practice interviews.", initial_history, service=service
        )
        self.assertEqual(h_fail, initial_history)
        self.assertEqual(c_fail, initial_history)
        self.assertEqual(input_fail, "I want to practice interviews.")
        self.assertTrue(banner_fail["visible"])
        self.assertIn("503", banner_fail["value"])

        # Student retries the preserved message and succeeds.
        h_ok, _, input_ok, banner_ok = speakmate_app.handle_user_message(
            input_fail, h_fail, service=service
        )
        self.assertEqual(len(h_ok), 4)
        self.assertEqual(input_ok, "")
        self.assertFalse(banner_ok["visible"])

    def test_duplicate_unanswered_user_message_prevented(self) -> None:
        fake_models = _FakeModels()
        service = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        pending_history = [{"role": "user", "content": "Hello"}]
        h, c, _, _ = speakmate_app.handle_user_message(
            "Hello", pending_history, service=service
        )
        self.assertEqual(h, pending_history)
        self.assertEqual(c, pending_history)
        self.assertEqual(len(fake_models.calls), 0)

    def test_reset_conversation_clears_all_state(self) -> None:
        h, c, t, audio, tr, meta, err, status, in_flight, send_btn, trans_btn, send_tr_btn = (
            speakmate_app.reset_conversation()
        )
        self.assertEqual(h, [])
        self.assertEqual(c, [])
        self.assertEqual(t, "")
        self.assertIsNone(audio)
        self.assertEqual(tr, "")
        self.assertEqual(meta, {})
        self.assertFalse(err["visible"])
        self.assertFalse(status["visible"])
        self.assertFalse(in_flight)
        self.assertTrue(send_btn["interactive"])
        self.assertTrue(trans_btn["interactive"])
        self.assertTrue(send_tr_btn["interactive"])

    def test_build_gemini_contents_maps_roles(self) -> None:
        contents = build_gemini_contents(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ],
            "How are you?",
        )
        self.assertEqual([c.role for c in contents], ["user", "model", "user"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
