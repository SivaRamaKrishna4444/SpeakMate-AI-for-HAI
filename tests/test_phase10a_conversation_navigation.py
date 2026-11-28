"""Phase 10A tests: Conversation Navigation and History.

Covers:
1. Mode switch always starts a fresh conversation (never auto-restores).
2. Login / Register / Guest access always opens fresh Everyday Conversation.
3. Resume conversation loads correct mode, messages, and feedback.
4. New Conversation (reset) starts fresh without deleting saved chats.
5. Rename and delete conversation via DB service layer.
6. Shared personal/learning memory available in fresh chats (not mixed from other convs).
7. Confirm delete of active conversation starts fresh (not restores next saved).
8. Guest isolation: no cross-contamination with registered accounts.
9. All 121 previous test suites still pass (enforced by run_phase9b1_tests.py).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from data.database import SQLiteUserStore  # noqa: E402
from services.auth_service import AuthService  # noqa: E402
from services.learning_service import LearningService  # noqa: E402
from services.personal_memory_service import PersonalMemoryService  # noqa: E402
from utils.practice_modes import (  # noqa: E402
    DEFAULT_PRACTICE_MODE,
    PRACTICE_MODE_NAMES,
    get_opening_history,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class _FakeModels:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model})
        item = self.responses.pop(0) if self.responses else "Great, keep practising!"
        if isinstance(item, dict):
            return SimpleNamespace(text=json.dumps(item), parsed=None)
        return SimpleNamespace(text=str(item), parsed=None)


class _FakeClient:
    def __init__(self, models):
        self.models = models


def _fb_json(reply: str) -> dict:
    return {
        "conversation_reply": reply,
        "grammar_corrections": [],
        "corrected_sentence": "I practice English.",
        "vocabulary_suggestions": [],
        "fluency_tips": [],
        "personalized_exercise": None,
        "encouragement": "Well done!",
    }


def _make_services(tmp_dir: Path):
    """Return (store, auth_service, learning_service, pm_service) using a temp DB."""
    db_path = tmp_dir / "nav_test.db"
    store = SQLiteUserStore(db_path=db_path)
    auth = AuthService(user_store=store)
    pm = PersonalMemoryService(user_store=store, auth_service=auth)
    ls = LearningService(learning_store=store, auth_service=auth, personal_memory_service=pm)
    return store, auth, ls, pm


# ---------------------------------------------------------------------------
# 1. Mode switch starts fresh conversation
# ---------------------------------------------------------------------------

class TestModeSwitchStartsFresh(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)
        # Register a student and log in
        sid = speakmate_app._new_session_id()
        self._sid = sid
        session = self._auth.register_account(
            username="navuser",
            display_name="Nav User",
            password="Secure@123",
            confirm_password="Secure@123",
            session_id=sid,
        )
        self._token = session.token

    def tearDown(self):
        self._tmp.cleanup()

    def _save_a_turn(self, mode: str, user_text: str = "Hello there"):
        """Persist one minimal turn so the conversation has saved history."""
        from services.feedback_service import StructuredTutorResponse, TurnFeedbackResult
        from utils.text_analysis import SpeechAnalysisResult

        structured = StructuredTutorResponse.model_validate({
            "conversation_reply": "Hi! Nice to meet you.",
            "grammar_corrections": [],
            "corrected_sentence": user_text,
            "vocabulary_suggestions": [],
            "fluency_tips": [],
            "personalized_exercise": None,
            "encouragement": "Keep it up!",
        })
        turn_res = TurnFeedbackResult(
            structured=structured,
            speech_analysis=SpeechAnalysisResult(word_count=4, is_speech=False, assessed_text=user_text),
            assessed_text=user_text,
            input_mode="typed",
            original_transcript=None,
            model_used="test-model",
            attempts_made=1,
            practice_mode=mode,
            parse_warning="",
        )
        saved = self._ls.save_completed_turn(
            auth_token=self._token,
            session_id=self._sid,
            conversation_id=None,
            client_turn_id=speakmate_app._new_session_id(),
            practice_mode=mode,
            turn_result=turn_res,
            speech_metadata={},
        )
        return saved

    def test_mode_switch_starts_fresh_not_restores_saved_chat(self):
        """execute_guarded_mode_select must start fresh even when saved history exists."""
        target_mode = "Job Interview"
        # Save a turn in target mode so it has history
        self._save_a_turn(target_mode, "Tell me about yourself")

        result = speakmate_app.execute_guarded_mode_select(
            selected_mode=target_mode,
            active_mode=DEFAULT_PRACTICE_MODE,
            history=[{"role": "assistant", "content": "Hello!"}],
            transcript_text="",
            audio_input=None,
            session_id=self._sid,
            auth_token=self._token,
            message_text="",
            auth_service=self._auth,
            learning_service=self._ls,
        )
        # Result[0] = active_mode_state, result[6] = session_history, result[7] = chatbot
        self.assertEqual(len(result), len(speakmate_app.MODE_RESET_OUTPUT_KEYS))
        # Active mode should be the target mode
        self.assertEqual(result[0], target_mode)
        # History should be a fresh opening (1 assistant message), not the saved user turn
        fresh_hist = result[6]
        self.assertIsInstance(fresh_hist, list)
        self.assertGreater(len(fresh_hist), 0)
        # Fresh chat: no user message should appear (only the AI opening greeting)
        for msg in fresh_hist:
            self.assertEqual(msg.get("role"), "assistant",
                             f"Fresh mode should have only assistant opening, got: {msg}")

    def test_confirm_mode_switch_starts_fresh_not_restores(self):
        """execute_guarded_confirm_mode_switch must start fresh even with saved history."""
        target_mode = "Travel English"
        self._save_a_turn(target_mode, "I want to book a flight")

        result = speakmate_app.execute_guarded_confirm_mode_switch(
            pending_mode=target_mode,
            active_mode=DEFAULT_PRACTICE_MODE,
            session_id=self._sid,
            auth_token=self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        self.assertEqual(len(result), len(speakmate_app.MODE_RESET_OUTPUT_KEYS))
        self.assertEqual(result[0], target_mode)
        fresh_hist = result[6]
        self.assertIsInstance(fresh_hist, list)
        for msg in fresh_hist:
            self.assertEqual(msg.get("role"), "assistant")

    def test_same_mode_selection_does_not_start_fresh(self):
        """Selecting the already-active mode must skip (return mode-controls-only skips)."""
        result = speakmate_app.execute_guarded_mode_select(
            selected_mode=DEFAULT_PRACTICE_MODE,
            active_mode=DEFAULT_PRACTICE_MODE,
            history=[{"role": "assistant", "content": "Hi!"}, {"role": "user", "content": "Hey!"}],
            transcript_text="",
            audio_input=None,
            session_id=self._sid,
            auth_token=self._token,
            message_text="",
            auth_service=self._auth,
            learning_service=self._ls,
        )
        # active_mode_state should be preserved
        self.assertEqual(result[0], DEFAULT_PRACTICE_MODE)
        # History (index 6) should be gr.skip() — not changed
        self.assertEqual(result[6], gr.skip())

    def test_unsent_input_triggers_confirmation_prompt(self):
        """When unsent draft exists, mode switch must show the confirmation group, not switch."""
        result = speakmate_app.execute_guarded_mode_select(
            selected_mode="Travel English",
            active_mode=DEFAULT_PRACTICE_MODE,
            history=[{"role": "assistant", "content": "Hello!"}],
            transcript_text="",
            audio_input=None,
            session_id=self._sid,
            auth_token=self._token,
            message_text="unsent draft text here",
            auth_service=self._auth,
            learning_service=self._ls,
        )
        # pending_mode_state (index 1) should be "Travel English"
        self.assertEqual(result[1], "Travel English")
        # mode_switch_group (index 4) must be a dict with visible=True
        mode_switch_upd = result[4]
        self.assertIsInstance(mode_switch_upd, dict)
        self.assertTrue(mode_switch_upd.get("visible"), "mode_switch_group must be visible for unsent inputs")
        # History must NOT be changed (gr.skip)
        self.assertEqual(result[6], gr.skip())


# ---------------------------------------------------------------------------
# 2. Login / Register / Guest always starts fresh Everyday Conversation
# ---------------------------------------------------------------------------

class TestAuthTransitionStartsFreshMode(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)

    def tearDown(self):
        self._tmp.cleanup()

    def _save_turn_for_session(self, token: str, sid: str, mode: str, text: str = "Hi"):
        from services.feedback_service import StructuredTutorResponse, TurnFeedbackResult
        from utils.text_analysis import SpeechAnalysisResult
        structured = StructuredTutorResponse.model_validate({
            "conversation_reply": "Hello!",
            "grammar_corrections": [], "corrected_sentence": text,
            "vocabulary_suggestions": [], "fluency_tips": [],
            "personalized_exercise": None, "encouragement": "Good!",
        })
        turn_res = TurnFeedbackResult(
            structured=structured,
            speech_analysis=SpeechAnalysisResult(word_count=4, is_speech=False, assessed_text=text),
            assessed_text=text, input_mode="typed", original_transcript=None,
            model_used="test-model", attempts_made=1, practice_mode=mode, parse_warning="",
        )
        return self._ls.save_completed_turn(
            auth_token=token, session_id=sid, conversation_id=None,
            client_turn_id=speakmate_app._new_session_id(), practice_mode=mode,
            turn_result=turn_res, speech_metadata={},
        )

    def test_login_produces_fresh_everyday_conversation(self):
        """After login, the Practice tab must open fresh Everyday Conversation (not restore)."""
        # Create account and save history in Everyday Conversation
        sid1 = speakmate_app._new_session_id()
        session1 = self._auth.register_account(
            username="logintest", display_name="Login Test",
            password="Pass@word1", confirm_password="Pass@word1", session_id=sid1,
        )
        self._save_turn_for_session(session1.token, sid1, DEFAULT_PRACTICE_MODE, "Hello!")
        self._auth.revoke_session(session1.token)

        # Now log in fresh
        sid2 = speakmate_app._new_session_id()
        result = speakmate_app.handle_login_account(
            "logintest", "Pass@word1", sid2,
            auth_service=self._auth,
            learning_service=self._ls,
            personal_memory_service=self._pm,
        )
        # auth_transition_outputs has 12 auth fields then mode_reset_outputs (27 items) = 39 total
        # mode_reset starts at index 12; session_history is index 12+6=18
        auth_len = 12  # token, welcome_group, workspace_group, banner, err, status, 6 input clears
        mode_start = auth_len
        session_history_idx = mode_start + 6  # 6th item in MODE_RESET_OUTPUT_KEYS is session_history
        self.assertGreater(len(result), session_history_idx)

        fresh_hist = result[session_history_idx]
        self.assertIsInstance(fresh_hist, list, "session_history must be a list")
        self.assertGreater(len(fresh_hist), 0, "Fresh chat must have at least the AI greeting")
        # Verify only assistant messages (no persisted user message from previous session)
        user_msgs = [m for m in fresh_hist if m.get("role") == "user"]
        self.assertEqual(len(user_msgs), 0, "Fresh login must not restore old user messages")
        # Practice mode (index mode_start + 0) must be DEFAULT
        self.assertEqual(result[mode_start], DEFAULT_PRACTICE_MODE)

    def test_register_produces_fresh_everyday_conversation(self):
        """New account registration opens fresh Everyday Conversation."""
        sid = speakmate_app._new_session_id()
        result = speakmate_app.handle_register_account(
            "regtest", "Reg Test", "Secure@123", "Secure@123", sid,
            auth_service=self._auth,
            learning_service=self._ls,
            personal_memory_service=self._pm,
        )
        auth_len = 12
        mode_start = auth_len
        session_history_idx = mode_start + 6
        self.assertGreater(len(result), session_history_idx)
        fresh_hist = result[session_history_idx]
        self.assertIsInstance(fresh_hist, list)
        user_msgs = [m for m in fresh_hist if m.get("role") == "user"]
        self.assertEqual(len(user_msgs), 0)
        self.assertEqual(result[mode_start], DEFAULT_PRACTICE_MODE)

    def test_guest_access_produces_fresh_everyday_conversation(self):
        """Guest access always opens fresh Everyday Conversation."""
        sid = speakmate_app._new_session_id()
        result = speakmate_app.handle_continue_as_guest(
            sid,
            auth_service=self._auth,
            learning_service=self._ls,
            personal_memory_service=self._pm,
        )
        auth_len = 12
        mode_start = auth_len
        session_history_idx = mode_start + 6
        self.assertGreater(len(result), session_history_idx)
        fresh_hist = result[session_history_idx]
        self.assertIsInstance(fresh_hist, list)
        user_msgs = [m for m in fresh_hist if m.get("role") == "user"]
        self.assertEqual(len(user_msgs), 0)
        self.assertEqual(result[mode_start], DEFAULT_PRACTICE_MODE)


# ---------------------------------------------------------------------------
# 3. Resume conversation loads correct mode, messages, and feedback
# ---------------------------------------------------------------------------

class TestResumeConversation(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)
        self._sid = speakmate_app._new_session_id()
        session = self._auth.register_account(
            username="resumeuser", display_name="Resume User",
            password="Secure@123", confirm_password="Secure@123", session_id=self._sid,
        )
        self._token = session.token

    def tearDown(self):
        self._tmp.cleanup()

    def _save_turn(self, mode: str, user_text: str = "Let's talk"):
        from services.feedback_service import StructuredTutorResponse, TurnFeedbackResult
        from utils.text_analysis import SpeechAnalysisResult
        structured = StructuredTutorResponse.model_validate({
            "conversation_reply": "Sure, I'd love to!",
            "grammar_corrections": [], "corrected_sentence": user_text,
            "vocabulary_suggestions": [], "fluency_tips": [],
            "personalized_exercise": None, "encouragement": "Good!",
        })
        turn_res = TurnFeedbackResult(
            structured=structured,
            speech_analysis=SpeechAnalysisResult(word_count=4, is_speech=False, assessed_text=user_text),
            assessed_text=user_text, input_mode="typed", original_transcript=None,
            model_used="test-model", attempts_made=1, practice_mode=mode, parse_warning="",
        )
        return self._ls.save_completed_turn(
            auth_token=self._token, session_id=self._sid, conversation_id=None,
            client_turn_id=speakmate_app._new_session_id(), practice_mode=mode,
            turn_result=turn_res, speech_metadata={},
        )

    def test_resume_restores_correct_mode_and_messages(self):
        """Resume loads conversation with correct mode and history."""
        target_mode = "Travel English"
        saved = self._save_turn(target_mode, "I want to visit Tokyo")
        self.assertIsNotNone(saved)
        conv_id = saved.conversation_id

        result = speakmate_app.handle_resume_saved_conversation(
            conv_id, self._sid, self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        # Returns (*mode_reset_outputs, hist_status, hist_error) = 27 + 2 = 29 items
        self.assertEqual(len(result), len(speakmate_app.MODE_RESET_OUTPUT_KEYS) + 2)
        # Active mode must be "Travel English"
        self.assertEqual(result[0], target_mode)
        # History must include the saved user message
        hist = result[6]
        self.assertIsInstance(hist, list)
        user_msgs = [m for m in hist if m.get("role") == "user"]
        self.assertGreater(len(user_msgs), 0, "Resumed conversation must include user messages")
        # Check the user text was restored
        all_user_texts = " ".join(m.get("content", "") for m in user_msgs)
        self.assertIn("Tokyo", all_user_texts)
        # Status banner (index -2) should mention resumed/restored
        status_upd = result[-2]
        status_text = status_upd.get("value", "") if isinstance(status_upd, dict) else str(status_upd)
        self.assertTrue(
            "resumed" in status_text.lower() or "restored" in status_text.lower(),
            f"Status banner should say resumed/restored, got: {status_text!r}",
        )

    def test_resume_no_conversation_selected_returns_error(self):
        """Resume with no conversation selected returns error, not crash."""
        result = speakmate_app.handle_resume_saved_conversation(
            None, self._sid, self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        self.assertEqual(len(result), len(speakmate_app.MODE_RESET_OUTPUT_KEYS) + 2)
        # All mode outputs should be gr.skip()
        for i in range(len(speakmate_app.MODE_RESET_OUTPUT_KEYS)):
            self.assertEqual(result[i], gr.skip())
        # Error banner (index -1) should be visible
        err_upd = result[-1]
        err_visible = err_upd.get("visible", False) if isinstance(err_upd, dict) else False
        self.assertTrue(err_visible, "Error banner must be visible when no conversation is selected")

    def test_resume_with_unsent_input_returns_error(self):
        """Resume when unsent draft exists must refuse with an error, not data corruption."""
        target_mode = "Job Interview"
        saved = self._save_turn(target_mode, "What are your strengths?")
        result = speakmate_app.handle_resume_saved_conversation(
            saved.conversation_id, self._sid, self._token,
            message_text="I have unsent text",
            auth_service=self._auth,
            learning_service=self._ls,
        )
        # Mode outputs must all be gr.skip() — no reset
        for i in range(len(speakmate_app.MODE_RESET_OUTPUT_KEYS)):
            self.assertEqual(result[i], gr.skip())
        err_upd = result[-1]
        err_visible = err_upd.get("visible", False) if isinstance(err_upd, dict) else False
        self.assertTrue(err_visible)

    def test_resume_guest_returns_error(self):
        """Guests cannot resume saved conversations."""
        guest_sid = speakmate_app._new_session_id()
        guest_session = self._auth.start_guest_session(guest_sid)
        result = speakmate_app.handle_resume_saved_conversation(
            "fake-conv-id", guest_sid, guest_session.token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        for i in range(len(speakmate_app.MODE_RESET_OUTPUT_KEYS)):
            self.assertEqual(result[i], gr.skip())
        err_upd = result[-1]
        err_visible = err_upd.get("visible", False) if isinstance(err_upd, dict) else False
        self.assertTrue(err_visible, "Guests must get an error, not a crash")


# ---------------------------------------------------------------------------
# 4. New Conversation (execute_guarded_reset) starts fresh without deleting saved
# ---------------------------------------------------------------------------

class TestNewConversationButton(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)
        self._sid = speakmate_app._new_session_id()
        session = self._auth.register_account(
            username="newconvuser", display_name="New Conv User",
            password="Secure@123", confirm_password="Secure@123", session_id=self._sid,
        )
        self._token = session.token

    def tearDown(self):
        self._tmp.cleanup()

    def _save_a_turn(self, mode: str = DEFAULT_PRACTICE_MODE):
        from services.feedback_service import StructuredTutorResponse, TurnFeedbackResult
        from utils.text_analysis import SpeechAnalysisResult
        structured = StructuredTutorResponse.model_validate({
            "conversation_reply": "Tell me more!",
            "grammar_corrections": [], "corrected_sentence": "I practice English.",
            "vocabulary_suggestions": [], "fluency_tips": [],
            "personalized_exercise": None, "encouragement": "Keep going!",
        })
        turn_res = TurnFeedbackResult(
            structured=structured,
            speech_analysis=SpeechAnalysisResult(word_count=4, is_speech=False, assessed_text="I practice English."),
            assessed_text="I practice English.", input_mode="typed", original_transcript=None,
            model_used="test-model", attempts_made=1, practice_mode=mode, parse_warning="",
        )
        return self._ls.save_completed_turn(
            auth_token=self._token, session_id=self._sid, conversation_id=None,
            client_turn_id=speakmate_app._new_session_id(), practice_mode=mode,
            turn_result=turn_res, speech_metadata={},
        )

    def test_new_conversation_clears_chat_and_does_not_delete_saved_history(self):
        """execute_guarded_reset must start a fresh chat and preserve saved conversations."""
        saved = self._save_a_turn()
        self.assertIsNotNone(saved)
        conv_id = saved.conversation_id

        # Execute "Start New Conversation"
        result = speakmate_app.execute_guarded_reset(
            session_id=self._sid,
            active_mode=DEFAULT_PRACTICE_MODE,
            auth_token=self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        self.assertEqual(len(result), len(speakmate_app.MODE_RESET_OUTPUT_KEYS))
        # Active mode unchanged
        self.assertEqual(result[0], DEFAULT_PRACTICE_MODE)
        # History must be fresh (only AI opening, no user messages)
        fresh_hist = result[6]
        self.assertIsInstance(fresh_hist, list)
        user_msgs = [m for m in fresh_hist if m.get("role") == "user"]
        self.assertEqual(len(user_msgs), 0, "New conversation must not include old user messages")

        # Saved conversation must still exist in DB
        convs = self._ls.list_conversations(
            auth_token=self._token, session_id=self._sid
        )
        conv_ids = [c.conversation_id for c in convs]
        self.assertIn(conv_id, conv_ids, "Previously saved conversation must still exist after reset")

    def test_new_conversation_requires_active_session(self):
        """execute_guarded_reset with invalid auth must return all skips."""
        result = speakmate_app.execute_guarded_reset(
            session_id="bad-session",
            active_mode=DEFAULT_PRACTICE_MODE,
            auth_token="bad-token",
            auth_service=self._auth,
            learning_service=self._ls,
        )
        for item in result:
            self.assertEqual(item, gr.skip(), f"Expected gr.skip() for unauthenticated reset, got {item!r}")


# ---------------------------------------------------------------------------
# 5. Rename and delete conversation via service layer
# ---------------------------------------------------------------------------

class TestRenameAndDeleteConversation(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)
        self._sid = speakmate_app._new_session_id()
        session = self._auth.register_account(
            username="rendeluser", display_name="Rename Del",
            password="Secure@123", confirm_password="Secure@123", session_id=self._sid,
        )
        self._token = session.token

    def tearDown(self):
        self._tmp.cleanup()

    def _save_a_turn(self, mode: str = DEFAULT_PRACTICE_MODE, text: str = "Hello"):
        from services.feedback_service import StructuredTutorResponse, TurnFeedbackResult
        from utils.text_analysis import SpeechAnalysisResult
        structured = StructuredTutorResponse.model_validate({
            "conversation_reply": "Hi there!",
            "grammar_corrections": [], "corrected_sentence": text,
            "vocabulary_suggestions": [], "fluency_tips": [],
            "personalized_exercise": None, "encouragement": "Great!",
        })
        turn_res = TurnFeedbackResult(
            structured=structured,
            speech_analysis=SpeechAnalysisResult(word_count=4, is_speech=False, assessed_text=text),
            assessed_text=text, input_mode="typed", original_transcript=None,
            model_used="test-model", attempts_made=1, practice_mode=mode, parse_warning="",
        )
        return self._ls.save_completed_turn(
            auth_token=self._token, session_id=self._sid, conversation_id=None,
            client_turn_id=speakmate_app._new_session_id(), practice_mode=mode,
            turn_result=turn_res, speech_metadata={},
        )

    def test_rename_conversation_updates_title_in_db(self):
        """SQLiteUserStore.rename_conversation_for_user updates title in DB."""
        saved = self._save_a_turn(text="Tell me about your day.")
        conv_id = saved.conversation_id
        new_title = "My Renamed Chat"
        # Get user_id
        session = self._auth.get_active_session(self._token, self._sid)
        self._store.rename_conversation_for_user(session.user_id, conv_id, new_title)
        # Reload and verify
        summary, _ = self._store.get_conversation_for_user(session.user_id, conv_id)
        self.assertEqual(summary.title, new_title)

    def test_delete_conversation_removes_it_from_db(self):
        """delete_conversation removes the conversation and its turns."""
        saved = self._save_a_turn(text="Once upon a time")
        conv_id = saved.conversation_id

        # Verify it exists
        convs_before = self._ls.list_conversations(auth_token=self._token, session_id=self._sid)
        self.assertTrue(any(c.conversation_id == conv_id for c in convs_before))

        # Delete via service
        self._ls.delete_conversation(
            auth_token=self._token, session_id=self._sid, conversation_id=conv_id
        )

        # Verify it's gone
        convs_after = self._ls.list_conversations(auth_token=self._token, session_id=self._sid)
        self.assertFalse(any(c.conversation_id == conv_id for c in convs_after))

    def test_delete_active_conversation_starts_fresh(self):
        """handle_confirm_delete_conversation must start fresh when deleting the active conv."""
        saved = self._save_a_turn(text="Active conv text")
        conv_id = saved.conversation_id
        # Mark as active
        speakmate_app._set_active_conversation_id(self._token, DEFAULT_PRACTICE_MODE, conv_id)

        result = speakmate_app.handle_confirm_delete_conversation(
            conv_id,
            DEFAULT_PRACTICE_MODE,
            self._sid,
            self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        # Result = (*mode_reset, *progress_dashboard) = 27 + 11 = 38 items
        expected_len = len(speakmate_app.MODE_RESET_OUTPUT_KEYS) + 11
        self.assertEqual(len(result), expected_len)

        # Active mode is preserved
        self.assertEqual(result[0], DEFAULT_PRACTICE_MODE)
        # History (index 6) must be a fresh list (only AI greeting, no user messages)
        fresh_hist = result[6]
        self.assertIsInstance(fresh_hist, list)
        user_msgs = [m for m in fresh_hist if m.get("role") == "user"]
        self.assertEqual(len(user_msgs), 0, "Should show fresh chat after deleting active conversation")

    def test_delete_inactive_conversation_does_not_reset_chat(self):
        """Deleting a background conversation (not currently active) must not reset the chat."""
        active_saved = self._save_a_turn(text="Active turn")
        old_saved = self._save_a_turn(text="Old turn to delete")
        # Set active to the first conversation
        speakmate_app._set_active_conversation_id(self._token, DEFAULT_PRACTICE_MODE, active_saved.conversation_id)

        result = speakmate_app.handle_confirm_delete_conversation(
            old_saved.conversation_id,
            DEFAULT_PRACTICE_MODE,
            self._sid,
            self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        # Mode outputs should be gr.skip() — chat not reset
        for i in range(len(speakmate_app.MODE_RESET_OUTPUT_KEYS)):
            self.assertEqual(result[i], gr.skip(), f"Index {i} should be gr.skip() for inactive conv delete")


# ---------------------------------------------------------------------------
# 6. Shared memory available across fresh chats (not conversation-mixed)
# ---------------------------------------------------------------------------

class TestSharedMemoryAcrossChats(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)
        self._sid = speakmate_app._new_session_id()
        session = self._auth.register_account(
            username="memoryuser", display_name="Memory User",
            password="Secure@123", confirm_password="Secure@123", session_id=self._sid,
        )
        self._token = session.token

    def tearDown(self):
        self._tmp.cleanup()

    def test_approved_personal_memory_survives_across_fresh_chats(self):
        """Approved personal memory must be available after starting a new conversation."""
        # Add and approve a personal memory
        self._pm.add_or_update_manual_memory(
            auth_token=self._token,
            session_id=self._sid,
            category="preferred_name",
            fact_text="Tony",
        )
        # Verify memory is listed (auto-approved for manual entries)
        mems = self._pm.list_memories(self._token, self._sid, status="approved")
        pref_names = [m for m in mems if m.category == "preferred_name"]
        self.assertGreater(len(pref_names), 0, "Manual memory must be auto-approved")

        # Start a fresh conversation
        result = speakmate_app.execute_guarded_reset(
            session_id=self._sid,
            active_mode=DEFAULT_PRACTICE_MODE,
            auth_token=self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        # Memory must still exist after reset
        mems_after = self._pm.list_memories(self._token, self._sid, status="approved")
        pref_names_after = [m for m in mems_after if m.category == "preferred_name"]
        self.assertGreater(len(pref_names_after), 0, "Personal memory must survive a New Conversation")
        # Fresh chat starts with AI greeting
        fresh_hist = result[6]
        self.assertIsInstance(fresh_hist, list)

    def test_learning_memory_available_across_mode_switch(self):
        """LearningService shared memory prompt block is available after mode switch to fresh chat."""
        # This is a smoke test: build_bounded_memory_prompt_block must not throw after mode switch
        try:
            block = self._ls.build_bounded_memory_prompt_block(
                auth_token=self._token,
                session_id=self._sid,
                current_user_message="Tell me something new",
                practice_mode="Travel English",
                history=[],
            )
            self.assertIsInstance(block, str)
        except Exception as exc:
            self.fail(f"build_bounded_memory_prompt_block raised after mode switch: {exc}")


# ---------------------------------------------------------------------------
# 7. Guest isolation — no cross-contamination with registered accounts
# ---------------------------------------------------------------------------

class TestGuestIsolation(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_guest_list_conversations_returns_empty(self):
        """Guests have no saved conversations."""
        sid = speakmate_app._new_session_id()
        session = self._auth.start_guest_session(sid)
        convs = self._ls.list_conversations(auth_token=session.token, session_id=sid)
        self.assertEqual(convs, [])

    def test_guest_cannot_delete_conversations(self):
        """handle_confirm_delete_conversation for guest returns skips and error."""
        sid = speakmate_app._new_session_id()
        session = self._auth.start_guest_session(sid)
        result = speakmate_app.handle_confirm_delete_conversation(
            "fake-conv-id",
            DEFAULT_PRACTICE_MODE,
            sid,
            session.token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        # Mode outputs are skips; dashboard shows error
        for i in range(len(speakmate_app.MODE_RESET_OUTPUT_KEYS)):
            self.assertEqual(result[i], gr.skip())

    def test_registered_and_guest_sessions_are_independent(self):
        """Registered user data must never bleed into a guest session."""
        # Register user and store a memory
        reg_sid = speakmate_app._new_session_id()
        reg_session = self._auth.register_account(
            username="isolation", display_name="Iso User",
            password="Secure@123", confirm_password="Secure@123", session_id=reg_sid,
        )
        self._pm.add_or_update_manual_memory(
            auth_token=reg_session.token, session_id=reg_sid,
            category="preferred_name", fact_text="RegisteredTony",
        )

        # Guest session
        guest_sid = speakmate_app._new_session_id()
        guest_session = self._auth.start_guest_session(guest_sid)

        # Guest memories must be empty
        guest_mems = self._pm.list_memories(guest_session.token, guest_sid, status="approved")
        self.assertEqual(guest_mems, [], "Guest must not see registered user's memories")


# ---------------------------------------------------------------------------
# 8. Gradio output tuple sizes remain correct after Phase 10A edits
# ---------------------------------------------------------------------------

class TestOutputTupleSizes(unittest.TestCase):
    """Regression: all callbacks must return the right number of outputs."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)
        self._sid = speakmate_app._new_session_id()
        session = self._auth.register_account(
            username="tupleuser", display_name="Tuple User",
            password="Secure@123", confirm_password="Secure@123", session_id=self._sid,
        )
        self._token = session.token

    def tearDown(self):
        self._tmp.cleanup()

    def test_execute_guarded_mode_select_returns_correct_count(self):
        result = speakmate_app.execute_guarded_mode_select(
            selected_mode="Travel English",
            active_mode=DEFAULT_PRACTICE_MODE,
            history=[{"role": "assistant", "content": "Hi!"}],
            transcript_text="",
            audio_input=None,
            session_id=self._sid,
            auth_token=self._token,
            message_text="",
            auth_service=self._auth,
            learning_service=self._ls,
        )
        self.assertEqual(
            len(result), len(speakmate_app.MODE_RESET_OUTPUT_KEYS),
            f"execute_guarded_mode_select must return {len(speakmate_app.MODE_RESET_OUTPUT_KEYS)} items",
        )

    def test_execute_guarded_confirm_mode_switch_returns_correct_count(self):
        result = speakmate_app.execute_guarded_confirm_mode_switch(
            pending_mode="Job Interview",
            active_mode=DEFAULT_PRACTICE_MODE,
            session_id=self._sid,
            auth_token=self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        self.assertEqual(len(result), len(speakmate_app.MODE_RESET_OUTPUT_KEYS))

    def test_execute_guarded_reset_returns_correct_count(self):
        result = speakmate_app.execute_guarded_reset(
            session_id=self._sid,
            active_mode=DEFAULT_PRACTICE_MODE,
            auth_token=self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        self.assertEqual(len(result), len(speakmate_app.MODE_RESET_OUTPUT_KEYS))

    def test_cancel_mode_switch_returns_correct_count(self):
        result = speakmate_app.execute_guarded_cancel_mode_switch(
            active_mode=DEFAULT_PRACTICE_MODE,
            session_id=self._sid,
            auth_token=self._token,
            auth_service=self._auth,
        )
        self.assertEqual(len(result), len(speakmate_app.CANCEL_MODE_SWITCH_OUTPUT_KEYS))

    def test_handle_login_returns_correct_count(self):
        # Register first, then login fresh
        reg_sid = speakmate_app._new_session_id()
        reg_sess = self._auth.register_account(
            username="logincount", display_name="Login Count",
            password="Secure@123", confirm_password="Secure@123", session_id=reg_sid,
        )
        self._auth.revoke_session(reg_sess.token)
        # Create fresh session for login
        login_sid = speakmate_app._new_session_id()
        result = speakmate_app.handle_login_account(
            "logincount", "Secure@123", login_sid,
            auth_service=self._auth,
            learning_service=self._ls,
            personal_memory_service=self._pm,
        )
        # auth_transition_outputs = 12 auth + 27 mode_reset = 39
        expected_len = 12 + len(speakmate_app.MODE_RESET_OUTPUT_KEYS)
        self.assertEqual(len(result), expected_len)

    def test_handle_resume_saved_returns_correct_count(self):
        result = speakmate_app.handle_resume_saved_conversation(
            None,  # no conv selected
            self._sid, self._token,
            auth_service=self._auth,
            learning_service=self._ls,
        )
        expected_len = len(speakmate_app.MODE_RESET_OUTPUT_KEYS) + 2
        self.assertEqual(len(result), expected_len)


# ---------------------------------------------------------------------------
# 9. Conversation title generation is local (0 API calls)
# ---------------------------------------------------------------------------

class TestLocalTitleGeneration(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)
        self._sid = speakmate_app._new_session_id()
        session = self._auth.register_account(
            username="titleuser", display_name="Title User",
            password="Secure@123", confirm_password="Secure@123", session_id=self._sid,
        )
        self._token = session.token

    def tearDown(self):
        self._tmp.cleanup()

    def test_conversation_title_set_from_first_user_message_no_api_call(self):
        """save_completed_turn generates a local title from user text; no Gemini call needed."""
        from services.feedback_service import StructuredTutorResponse, TurnFeedbackResult
        from utils.text_analysis import SpeechAnalysisResult
        from services.learning_service import _make_conversation_title  # local helper

        user_text = "My favourite hobby is playing chess and I enjoy strategy games"
        title = _make_conversation_title(user_text, DEFAULT_PRACTICE_MODE)
        # Title must be non-empty and locally derived (a substring or truncation)
        self.assertIsInstance(title, str)
        self.assertGreater(len(title.strip()), 0, "Title must be non-empty")
        self.assertLessEqual(len(title), 120, "Title must be reasonably short (not raw truncation)")

        # Saving the turn must store a non-empty title in DB without API calls
        structured = StructuredTutorResponse.model_validate({
            "conversation_reply": "That sounds great!",
            "grammar_corrections": [], "corrected_sentence": user_text,
            "vocabulary_suggestions": [], "fluency_tips": [],
            "personalized_exercise": None, "encouragement": "Keep it up!",
        })
        turn_res = TurnFeedbackResult(
            structured=structured,
            speech_analysis=SpeechAnalysisResult(word_count=4, is_speech=False, assessed_text=user_text),
            assessed_text=user_text, input_mode="typed", original_transcript=None,
            model_used="test-model", attempts_made=1, practice_mode=DEFAULT_PRACTICE_MODE, parse_warning="",
        )
        saved = self._ls.save_completed_turn(
            auth_token=self._token, session_id=self._sid, conversation_id=None,
            client_turn_id=speakmate_app._new_session_id(), practice_mode=DEFAULT_PRACTICE_MODE,
            turn_result=turn_res, speech_metadata={},
        )
        self.assertIsNotNone(saved)
        # Load the conversation and verify title
        session = self._auth.get_active_session(self._token, self._sid)
        summary, _ = self._store.get_conversation_for_user(session.user_id, saved.conversation_id)
        self.assertGreater(len((summary.title or "").strip()), 0, "DB must store a non-empty title")


class TestPhase10ARenameSidebarStaleAndTTS(unittest.TestCase):
    """Verify UI rename handlers, ownership isolation, stale-response protection, and sidebar AST."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._tmp.name)
        self._store, self._auth, self._ls, self._pm = _make_services(self._tmp_path)
        self._sid = speakmate_app._new_session_id()
        session = self._auth.register_account(
            username="sidebaruser", display_name="Sidebar User",
            password="Secure@123", confirm_password="Secure@123", session_id=self._sid,
        )
        self._token = session.token

    def tearDown(self):
        self._tmp.cleanup()

    def _save_turn(self, mode: str = DEFAULT_PRACTICE_MODE, text: str = "I enjoy reading books"):
        from services.feedback_service import StructuredTutorResponse, TurnFeedbackResult
        from utils.text_analysis import SpeechAnalysisResult
        structured = StructuredTutorResponse.model_validate({
            "conversation_reply": "Books are wonderful!",
            "grammar_corrections": [], "corrected_sentence": text,
            "vocabulary_suggestions": [], "fluency_tips": [],
            "personalized_exercise": None, "encouragement": "Nice!",
        })
        turn_res = TurnFeedbackResult(
            structured=structured,
            speech_analysis=SpeechAnalysisResult(word_count=4, is_speech=False, assessed_text=text),
            assessed_text=text, input_mode="typed", original_transcript=None,
            model_used="test-model", attempts_made=1, practice_mode=mode, parse_warning="",
        )
        return self._ls.save_completed_turn(
            auth_token=self._token, session_id=self._sid, conversation_id=None,
            client_turn_id=speakmate_app._new_session_id(), practice_mode=mode,
            turn_result=turn_res, speech_metadata={},
        )

    def test_rename_ui_handlers_validation_and_ownership_isolation(self):
        saved = self._save_turn()
        cid = saved.conversation_id

        # Request rename pre-fills current title
        grp_upd, title_val, _, err_upd = speakmate_app.handle_request_rename_conversation(
            cid, self._sid, self._token, auth_service=self._auth, learning_service=self._ls
        )
        self.assertTrue(grp_upd["visible"])
        self.assertIn("reading books", title_val)
        self.assertFalse(err_upd["visible"])

        # Confirm rename updates title and refreshes dropdown
        res = speakmate_app.handle_confirm_rename_conversation(
            cid, "  Book Club Practice  ", self._sid, self._token,
            auth_service=self._auth, learning_service=self._ls,
        )
        self.assertEqual(len(res), 2 + len(speakmate_app.PROGRESS_DASHBOARD_OUTPUT_KEYS))
        self.assertFalse(res[0]["visible"])  # rename_conv_group hidden
        self.assertIn("Book Club Practice", res[2]["choices"][0][0])

        # Empty title is rejected cleanly without closing group
        bad = speakmate_app.handle_confirm_rename_conversation(
            cid, "   ", self._sid, self._token,
            auth_service=self._auth, learning_service=self._ls,
        )
        self.assertTrue(bad[0]["visible"])
        self.assertTrue(bad[2 + 7]["visible"])  # history_error_banner visible

        # Another user cannot rename this conversation
        other_sid = speakmate_app._new_session_id()
        other_sess = self._auth.register_account(
            username="otheruser10a", display_name="Other",
            password="Secure@123", confirm_password="Secure@123", session_id=other_sid,
        )
        denied = speakmate_app.handle_confirm_rename_conversation(
            cid, "Hacked Title", other_sid, other_sess.token,
            auth_service=self._auth, learning_service=self._ls,
        )
        self.assertTrue(denied[2 + 7]["visible"])

    def test_stale_response_discarded_after_rapid_mode_switch_or_new_chat(self):
        """In-flight response captured before mode switch/new chat must be discarded."""
        started, captured_epoch, *_ = speakmate_app.begin_guarded_text_action(
            "Hello there!", False, self._sid, self._token, auth_service=self._auth
        )
        self.assertTrue(started)

        # User clicks New Conversation or switches mode before Gemini responds -> epoch bumps
        reset_res = speakmate_app.execute_guarded_reset(
            self._sid, DEFAULT_PRACTICE_MODE, self._token,
            auth_service=self._auth, learning_service=self._ls,
        )
        self.assertEqual(len(reset_res), len(speakmate_app.MODE_RESET_OUTPUT_KEYS))

        stale_out = speakmate_app.execute_guarded_text_step(
            "Hello there!",
            [{"role": "assistant", "content": "Hi!"}],
            {},
            started,
            self._sid,
            captured_epoch,
            self._token,
            practice_mode=DEFAULT_PRACTICE_MODE,
            auth_service=self._auth,
            learning_service=self._ls,
            personal_memory_service=self._pm,
        )
        for item in stale_out:
            self.assertEqual(item, gr.skip())

    def test_build_app_sidebar_controls_tts_cancel_and_no_duplicate_nav(self):
        import ast

        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        build_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_app"
        )

        # Ensure no duplicated "Saved History & My Progress" tab or "Start New Conversation" button
        self.assertNotIn('gr.Tab("Saved History & My Progress")', source)
        self.assertNotIn('"Start New Conversation"', source)

        hooked: set[tuple[str, str]] = set()
        js_targets: set[str] = set()
        for node in ast.walk(build_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                fn_name = ""
                for kw in node.keywords:
                    if kw.arg == "fn" and isinstance(kw.value, ast.Name):
                        fn_name = kw.value.id
                    elif kw.arg == "js" and isinstance(kw.value, ast.Name):
                        js_targets.add(kw.value.id)
                if owner and fn_name:
                    hooked.add((owner, fn_name))

        self.assertIn(("nav_practice_button", "on_nav_practice"), hooked)
        self.assertIn(("nav_progress_button", "on_nav_progress"), hooked)
        self.assertIn(("nav_memory_button", "on_nav_memory"), hooked)
        self.assertIn(("rename_conversation_button", "on_request_rename_conv"), hooked)
        self.assertIn(("confirm_rename_conv_button", "on_confirm_rename_conv"), hooked)
        self.assertIn(("cancel_rename_conv_button", "on_cancel_rename_conv"), hooked)
        self.assertIn("CANCEL_ON_RESET_JS", js_targets)


if __name__ == "__main__":
    unittest.main()
