"""Mocked unit tests for GeminiFeedbackService and SpeakMate AI feedback UI flow."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import httpx2
from google.genai import errors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from services.feedback_service import (  # noqa: E402
    FEEDBACK_MAX_OUTPUT_TOKENS,
    GeminiFeedbackService,
    StructuredTutorResponse,
    parse_structured_tutor_response,
)
from services.gemini_service import (  # noqa: E402
    GeminiConversationService,
    GeminiServiceError,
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


def _sample_feedback_payload(
    *,
    reply: str = "That sounds interesting! What did you enjoy most about your class?",
    with_errors: bool = True,
) -> dict:
    if with_errors:
        return {
            "conversation_reply": reply,
            "grammar_corrections": [
                {
                    "original": "I goed to library",
                    "corrected": "I went to the library",
                    "explanation": "'Go' is irregular in the past tense ('went'), and 'library' needs 'the'.",
                }
            ],
            "corrected_sentence": "Yesterday, I went to the library to study.",
            "vocabulary_suggestions": [
                {
                    "original_word": "good",
                    "suggested_word": "productive",
                    "meaning": "Achieving a lot of useful work.",
                    "example": "I had a productive study session at the library.",
                }
            ],
            "fluency_tips": ["Try connecting two short thoughts with 'because' or 'so'."],
            "personalized_exercise": "Describe yesterday's study session in two past-tense sentences.",
            "encouragement": "Great effort sharing your routine!",
        }
    return {
        "conversation_reply": reply,
        "grammar_corrections": [],
        "corrected_sentence": None,
        "vocabulary_suggestions": [],
        "fluency_tips": ["Keep speaking with this natural pace."],
        "personalized_exercise": None,
        "encouragement": "Your sentence was clear and accurate!",
    }


class TestFeedbackService(unittest.TestCase):
    def test_structured_feedback_parsing_and_one_combined_request(self) -> None:
        fake_models = _FakeModels(responses=[_sample_feedback_payload()])
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )

        result = fb_svc.generate_turn_feedback(
            "Yesterday I goed to library and it was good.",
            [],
            is_spoken=False,
        )

        # Must make exactly ONE combined API request per turn.
        self.assertEqual(len(fake_models.calls), 1)
        self.assertEqual(result.attempts_made, 1)
        self.assertEqual(result.model_used, "gemini-3.5-flash-lite")
        self.assertEqual(
            fake_models.calls[0]["config"].response_mime_type,
            "application/json",
        )
        self.assertEqual(
            fake_models.calls[0]["config"].response_schema,
            StructuredTutorResponse,
        )
        self.assertEqual(
            fake_models.calls[0]["config"].max_output_tokens,
            FEEDBACK_MAX_OUTPUT_TOKENS,
        )
        self.assertEqual(len(result.structured.grammar_corrections), 1)
        self.assertEqual(len(result.structured.vocabulary_suggestions), 1)
        self.assertFalse(result.speech_analysis.is_speech)

    def test_missing_or_malformed_json_handled_without_extra_api_call(self) -> None:
        # 1) Truncated JSON containing conversation_reply recovers gracefully without extra API call.
        truncated = SimpleNamespace(
            text='{"conversation_reply": "Nice! What do you study?", "grammar_corrections": [',
            parsed=None,
        )
        parsed, warning = parse_structured_tutor_response(truncated)
        self.assertEqual(parsed.conversation_reply, "Nice! What do you study?")
        self.assertEqual(parsed.grammar_corrections, [])
        self.assertTrue(warning)

        # 2) Plain non-JSON text falls back cleanly as reply with warning.
        plain = SimpleNamespace(text="Hello! What topic would you like to practice?", parsed=None)
        parsed_plain, warning_plain = parse_structured_tutor_response(plain)
        self.assertEqual(
            parsed_plain.conversation_reply,
            "Hello! What topic would you like to practice?",
        )
        self.assertTrue(warning_plain)

        # 3) Completely unreadable JSON raises GeminiServiceError without extra repair request.
        fake_models = _FakeModels(responses=[SimpleNamespace(text="{bad json without reply", parsed=None)])
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        with self.assertRaises(GeminiServiceError):
            fb_svc.generate_turn_feedback("Hello", [])
        self.assertEqual(len(fake_models.calls), 1)

    def test_no_error_grammar_response_renders_positive_message(self) -> None:
        fake_models = _FakeModels(responses=[_sample_feedback_payload(with_errors=False)])
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        result = fb_svc.generate_turn_feedback("I enjoy practicing English every morning.", [])
        self.assertEqual(result.structured.grammar_corrections, [])
        self.assertIsNone(result.structured.corrected_sentence)

        grammar_md = speakmate_app.render_grammar_markdown(
            result.structured,
            result.assessed_text,
            input_mode="typed",
        )
        self.assertIn("No grammar mistakes found", grammar_md)

    def test_api_timeout_and_fallback_on_combined_feedback(self) -> None:
        err_503 = errors.APIError(503, {"error": {"message": "busy"}}, None)
        fallback_resp = SimpleNamespace(
            text=json.dumps(_sample_feedback_payload(reply="Recovered! How was your day?")),
            parsed=None,
        )
        fake_models = _FakeModels(
            side_effects=[
                httpx2.ReadTimeout("primary read timeout"),
                fallback_resp,
                err_503,
                fallback_resp,
            ]
        )
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )

        r1 = fb_svc.generate_turn_feedback("Hello there.", [])
        self.assertEqual(r1.model_used, "gemini-3.1-flash-lite")
        self.assertEqual(r1.attempts_made, 2)

        r2 = fb_svc.generate_turn_feedback("How are you?", [])
        self.assertEqual(r2.model_used, "gemini-3.1-flash-lite")
        self.assertEqual(r2.attempts_made, 2)

    def test_caps_enforced_for_grammar_vocab_and_tips(self) -> None:
        oversized = {
            "conversation_reply": "Tell me more!",
            "grammar_corrections": [
                {"original": f"a{i}", "corrected": f"b{i}", "explanation": f"e{i}"}
                for i in range(5)
            ],
            "corrected_sentence": "Fixed.",
            "vocabulary_suggestions": [
                {
                    "original_word": f"w{i}",
                    "suggested_word": f"s{i}",
                    "meaning": f"m{i}",
                    "example": f"ex{i}",
                }
                for i in range(5)
            ],
            "fluency_tips": ["t1", "t2", "t3", "t4"],
            "personalized_exercise": "Practice once.",
            "encouragement": "Good job!",
        }
        parsed, _ = parse_structured_tutor_response(
            SimpleNamespace(text=json.dumps(oversized), parsed=None)
        )
        self.assertEqual(len(parsed.grammar_corrections), 3)
        self.assertEqual(len(parsed.vocabulary_suggestions), 3)
        self.assertEqual(len(parsed.fluency_tips), 2)

    def test_prompt_refinements_for_typed_input_and_separation_of_concerns(self) -> None:
        from services.feedback_service import (
            FEEDBACK_SYSTEM_INSTRUCTION,
            build_assessment_prompt_message,
        )

        self.assertIn("everyday", FEEDBACK_SYSTEM_INSTRUCTION)
        self.assertIn("every day", FEEDBACK_SYSTEM_INSTRUCTION)
        self.assertIn("separate from pronunciation", FEEDBACK_SYSTEM_INSTRUCTION)

        typed_prompt = build_assessment_prompt_message(
            "I study English every day.", is_spoken=False
        )
        self.assertIn("typed", typed_prompt.lower())
        self.assertIn("do not claim speech delivery", typed_prompt.lower())


class TestFeedbackUIFlowAndIsolation(unittest.TestCase):
    def test_spoken_turn_preserves_original_transcript_for_metrics_and_assesses_edited(self) -> None:
        fake_models = _FakeModels(responses=[_sample_feedback_payload(with_errors=False)])
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        speech_meta = {
            "original_transcript": "Um, I I want to practice English.",
            "duration_seconds": 6.0,
        }
        edited_transcript = "I want to practice English."

        (
            new_hist,
            chatbot_val,
            next_tr,
            next_audio,
            next_meta,
            fb_state,
            grammar_md,
            vocab_md,
            speech_group_upd,
            speech_md,
            improvement_md,
            err_upd,
        ) = speakmate_app.handle_turn_with_feedback(
            edited_transcript,
            [],
            is_spoken=True,
            speech_metadata=speech_meta,
            feedback_state={},
            feedback_service=fb_svc,
        )

        # Only conversation_reply stored in assistant chat history (never raw feedback JSON).
        self.assertEqual(len(new_hist), 2)
        self.assertEqual(new_hist, chatbot_val)
        self.assertEqual(new_hist[0]["content"], edited_transcript)
        self.assertEqual(
            new_hist[1]["content"],
            "That sounds interesting! What did you enjoy most about your class?",
        )
        self.assertNotIn("grammar_corrections", new_hist[1]["content"])

        self.assertEqual(next_tr, "")
        self.assertIsNone(next_audio)
        self.assertEqual(next_meta["original_transcript"], "Um, I I want to practice English.")
        self.assertEqual(next_meta["edited_transcript"], edited_transcript)
        self.assertFalse(err_upd["visible"])

        # Speech metrics computed from ORIGINAL transcript (7 words, 6s -> 70.0 WPM, 1 filler, 1 rep).
        self.assertTrue(speech_group_upd["visible"])
        self.assertEqual(fb_state["speech_analysis"]["word_count"], 7)
        self.assertEqual(fb_state["speech_analysis"]["estimated_wpm"], 70.0)
        self.assertEqual(fb_state["speech_analysis"]["filler_count"], 1)
        self.assertEqual(fb_state["speech_analysis"]["repetition_events"], 1)
        self.assertIn("70.0 WPM", speech_md)
        self.assertIn("transcription accuracy", speech_md.lower())

        # Assessed text is the edited transcript, with original shown separately.
        self.assertIn(edited_transcript, grammar_md)
        self.assertIn("Original transcript:", grammar_md)
        self.assertIn("Fluency Tips", improvement_md)
        self.assertIn("Encouragement", improvement_md)
        self.assertTrue(vocab_md)

    def test_typed_message_hides_and_clears_stale_speech_metrics(self) -> None:
        fake_models = _FakeModels(
            responses=[
                _sample_feedback_payload(with_errors=False),
                _sample_feedback_payload(with_errors=True),
            ]
        )
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )

        # Turn 1: spoken message populates speech metrics.
        res1 = speakmate_app.handle_turn_with_feedback(
            "I want to improve.",
            [],
            is_spoken=True,
            speech_metadata={"original_transcript": "Um I want to improve.", "duration_seconds": 4.0},
            feedback_state={},
            feedback_service=fb_svc,
        )
        self.assertTrue(res1[8]["visible"])
        self.assertTrue(res1[5]["speech_analysis"]["is_speech"])

        # Turn 2: typed message clears stale speech metrics and hides speech section.
        res2 = speakmate_app.handle_turn_with_feedback(
            "Yesterday I goed to library.",
            res1[0],
            is_spoken=False,
            speech_metadata={},
            feedback_state=res1[5],
            feedback_service=fb_svc,
        )
        self.assertFalse(res2[8]["visible"])
        self.assertEqual(res2[9], speakmate_app.EMPTY_SPEECH_MD)
        self.assertFalse(res2[5]["speech_analysis"]["is_speech"])
        self.assertEqual(res2[5]["input_mode"], "typed")

    def test_feedback_isolation_between_sessions_and_reset(self) -> None:
        fake_models = _FakeModels(
            responses=[
                _sample_feedback_payload(reply="Reply for session A", with_errors=True),
                _sample_feedback_payload(reply="Reply for session B", with_errors=False),
            ]
        )
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        sid_a = speakmate_app._new_session_id()
        sid_b = speakmate_app._new_session_id()

        res_a = speakmate_app.handle_turn_with_feedback(
            "Session A text", [], feedback_state={}, feedback_service=fb_svc
        )
        res_b = speakmate_app.handle_turn_with_feedback(
            "Session B text", [], feedback_state={}, feedback_service=fb_svc
        )

        self.assertEqual(res_a[5]["assessed_text"], "Session A text")
        self.assertEqual(res_b[5]["assessed_text"], "Session B text")
        self.assertEqual(len(res_a[5]["structured"]["grammar_corrections"]), 1)
        self.assertEqual(len(res_b[5]["structured"]["grammar_corrections"]), 0)

        # Resetting session A clears feedback & state without touching session B's state dict.
        reset_out = speakmate_app.reset_conversation_with_feedback(sid_a)
        self.assertEqual(reset_out[0], [])
        self.assertEqual(reset_out[6], {})
        self.assertEqual(reset_out[7], speakmate_app.EMPTY_GRAMMAR_MD)
        self.assertEqual(reset_out[8], speakmate_app.EMPTY_VOCAB_MD)
        self.assertFalse(reset_out[9]["visible"])
        self.assertEqual(reset_out[10], speakmate_app.EMPTY_SPEECH_MD)
        self.assertEqual(reset_out[11], speakmate_app.EMPTY_IMPROVEMENT_MD)
        self.assertEqual(res_b[5]["assessed_text"], "Session B text")
        self.assertEqual(speakmate_app._get_session_epoch(sid_b), 0)

    def test_html_escaping_prevents_raw_html_injection(self) -> None:
        payload = StructuredTutorResponse(
            conversation_reply="Thanks for sharing!",
            grammar_corrections=[],
            corrected_sentence=None,
            vocabulary_suggestions=[],
            fluency_tips=["Avoid <b>raw html</b> tags."],
            personalized_exercise="<img src=x onerror=alert(1)>",
            encouragement="Good job!",
        )
        grammar_md = speakmate_app.render_grammar_markdown(
            payload, "<script>alert(1)</script>", input_mode="typed"
        )
        tips_md = speakmate_app.render_improvement_markdown(payload)
        self.assertNotIn("<script>", grammar_md)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", grammar_md)
        self.assertNotIn("<img", tips_md)
        self.assertIn("&lt;img", tips_md)

    def test_stale_request_protection_on_feedback_steps(self) -> None:
        sid = speakmate_app._new_session_id()
        fb_svc = GeminiFeedbackService(
            settings=_dummy_settings(),
            client=_FakeClient(_FakeModels(responses=[_sample_feedback_payload()])),
        )
        busy, stale_epoch, _, _, _, _, _ = speakmate_app.begin_text_action(
            "Old text", False, sid
        )
        speakmate_app.reset_conversation_with_feedback(sid)

        res_text = speakmate_app.execute_text_with_feedback_step(
            "Old text", [], {}, busy, sid, stale_epoch, feedback_service=fb_svc
        )
        self.assertEqual(res_text, tuple(gr.skip() for _ in range(15)))

        res_speech = speakmate_app.execute_send_transcript_with_feedback_step(
            "Old transcript", [], {}, {}, busy, sid, stale_epoch, feedback_service=fb_svc
        )
        self.assertEqual(res_speech, tuple(gr.skip() for _ in range(17)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
