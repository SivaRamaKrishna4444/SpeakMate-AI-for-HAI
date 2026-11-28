"""Deterministic regression tests for Phase 9B.5 Memory Accuracy & Greeting Fixes."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from data.database import SQLiteUserStore  # noqa: E402
from services.auth_service import AuthService  # noqa: E402
from services.feedback_service import (  # noqa: E402
    FEEDBACK_SYSTEM_INSTRUCTION,
    GeminiFeedbackService,
)
from services.learning_service import LearningService  # noqa: E402
from services.personal_memory_service import (  # noqa: E402
    MEMORY_MODE_SMART_AUTO_SAVE,
    PersonalMemoryService,
    build_personalized_opening_message,
    is_temporary_activity_fact,
    is_temporary_activity_message,
    sanitize_personal_fact,
)
from utils.practice_modes import PRACTICE_MODE_NAMES  # noqa: E402


class _FakeModels:
    def __init__(self, responses=None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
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


def _fb_json(reply: str, candidates=None) -> dict:
    return {
        "conversation_reply": reply,
        "grammar_corrections": [],
        "corrected_sentence": None,
        "vocabulary_suggestions": [],
        "fluency_tips": ["Natural phrasing."],
        "personalized_exercise": None,
        "encouragement": "Good practice!",
        "personal_memory_candidates": candidates or [],
    }


class TestPhase9B5AccuracyAndGreetings(unittest.TestCase):
    def test_all_five_mode_greetings_clean_concise_and_never_insert_raw_memories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "greetings_clean.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )

            sid = speakmate_app._new_session_id()
            sess = auth.register_account(
                username="tony_9b5",
                display_name="Anthony",
                password="Password9B5!",
                confirm_password="Password9B5!",
                session_id=sid,
            )
            pm.add_or_update_manual_memory(sess.token, sid, category="preferred_name", fact_text="Tony", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="hobby", fact_text="playing chess", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="education", fact_text="BTech Computer Science", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="career_goal", fact_text="backend engineering", approve=True)
            # Even if legacy bad row sits in DB directly:
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO personal_memories (
                            memory_id, user_id, category, fact_text, normalized_key,
                            status, source_mode, source_turn_id, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "temp-walk", sess.user_id, "hobby", "Went for a walk this evening",
                            "hobby:went for a walk this evening", "approved", "Everyday Conversation",
                            "", "2026-11-28T00:00:00+00:00", "2026-11-28T00:00:00+00:00",
                        ),
                    )

            for is_ret in (False, True):
                for mode in PRACTICE_MODE_NAMES:
                    greeting = pm.get_personalized_opening_message(
                        auth_token=sess.token, session_id=sid, practice_mode=mode, is_returning=is_ret
                    )
                    self.assertIn("Tony", greeting)
                    self.assertNotIn("Anthony", greeting)
                    self.assertNotIn("Went for a walk", greeting)
                    self.assertNotIn("playing chess", greeting)
                    self.assertNotIn("BTech Computer Science", greeting)
                    self.assertNotIn("backend engineering", greeting)
                    self.assertNotIn("lately?", greeting)
            self.assertIn(
                "no real participants",
                build_personalized_opening_message(
                    "Group Discussion", approved_memories=[], display_name="Tony"
                ).lower(),
            )

            # Historical openings still preserved verbatim when restoring an earlier conversation
            fb_models = _FakeModels(responses=[_fb_json("Sounds peaceful! What did you notice?")])
            fb_svc = GeminiFeedbackService(settings=_dummy_settings(), client=_FakeClient(fb_models))
            fresh = speakmate_app.execute_guarded_reset(
                sid, "Everyday Conversation", sess.token, auth_service=auth, learning_service=learning
            )
            historical_open = fresh[6][0]["content"]
            b, ep, *_ = speakmate_app.begin_guarded_text_action(
                "I listened to music.", False, sid, sess.token, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "I listened to music.", fresh[6], {}, b, sid, ep, sess.token,
                feedback_service=fb_svc, practice_mode="Everyday Conversation",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            pm.add_or_update_manual_memory(sess.token, sid, category="preferred_name", fact_text="Toby", approve=True)
            sw_other = speakmate_app.execute_guarded_mode_select(
                "Travel English", "Everyday Conversation", fresh[6], "", None, sid, sess.token, "",
                auth_service=auth, learning_service=learning,
            )
            self.assertIn("Toby", sw_other[6][0]["content"])
            sw_back = speakmate_app.execute_guarded_mode_select(
                "Everyday Conversation", "Travel English", sw_other[6], "", None, sid, sess.token, "",
                auth_service=auth, learning_service=learning,
            )
            # Phase 10A: mode switch starts fresh; explicit resume preserves historical opening.
            self.assertEqual(len(sw_back[6]), 1)
            convs = learning.list_conversations(
                auth_token=sess.token, session_id=sid, practice_mode="Everyday Conversation"
            )
            resumed = speakmate_app.handle_resume_saved_conversation(
                convs[0].conversation_id, sid, sess.token,
                auth_service=auth, learning_service=learning,
            )
            self.assertEqual(resumed[6][0]["content"], historical_open)

    def test_temporary_activities_rejected_while_lasting_preferences_allowed_and_cleaned(self) -> None:
        # Unit validator checks
        self.assertTrue(is_temporary_activity_fact("hobby", "Went for a walk this evening"))
        self.assertTrue(is_temporary_activity_fact("interest", "I ate a sandwich"))
        self.assertIsNone(sanitize_personal_fact("hobby", "Went for a walk this evening"))
        self.assertIsNone(sanitize_personal_fact("interest", "ate a sandwich"))
        self.assertTrue(is_temporary_activity_message("I went for a walk today"))
        self.assertTrue(is_temporary_activity_message("I ate a sandwich"))
        self.assertFalse(is_temporary_activity_message("I enjoy walking"))
        self.assertFalse(is_temporary_activity_message("My favourite food is pizza"))

        self.assertEqual(sanitize_personal_fact("hobby", "enjoy walking"), ("hobby", "enjoy walking"))
        self.assertEqual(
            sanitize_personal_fact("interest", "favourite food is pizza"),
            ("interest", "favourite food is pizza"),
        )

        # Prompt instruction explicitly bans temporary events
        self.assertIn("went for a walk today", FEEDBACK_SYSTEM_INSTRUCTION.lower())
        self.assertIn("ate a sandwich", FEEDBACK_SYSTEM_INSTRUCTION.lower())

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "temp_vs_lasting.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )
            fb_models = _FakeModels(
                responses=[
                    _fb_json("Fresh air helps! Did you walk near a park?", candidates=[{"category": "hobby", "fact": "Went for a walk this evening"}]),
                    _fb_json("Fresh air helps! Was it breezy out?", candidates=[{"category": "hobby", "fact": "walking"}]),
                    _fb_json("Sandwiches make quick lunches! What filling did you pick?", candidates=[{"category": "interest", "fact": "ate a sandwich"}]),
                    _fb_json("Walking is a great habit! How far do you usually walk?", candidates=[{"category": "hobby", "fact": "enjoy walking"}]),
                    _fb_json("Pizza is hard to beat! What topping do you like best?", candidates=[{"category": "interest", "fact": "favourite food is pizza"}]),
                ]
            )
            fb_svc = GeminiFeedbackService(settings=_dummy_settings(), client=_FakeClient(fb_models))

            sid = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "act_u", "Sam", "ActPass123!", "ActPass123!", sid,
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            tok = str(reg[0])
            user_id = auth.get_active_session(tok, sid).user_id  # type: ignore[union-attr]
            pm.set_memory_mode(tok, sid, MEMORY_MODE_SMART_AUTO_SAVE)

            # Even in Smart Auto-Save, temporary episodes MUST NOT save (whether phrased temporary OR paraphrased!)
            for text in (
                "I went for a walk today.",
                "I went for a walk this evening.",
                "I ate a sandwich.",
            ):
                b, ep, *_ = speakmate_app.begin_guarded_text_action(text, False, sid, tok, auth_service=auth)
                out = speakmate_app.execute_guarded_text_step(
                    text, reg[12 + 6], {}, b, sid, ep, tok,
                    feedback_service=fb_svc, practice_mode="Everyday Conversation",
                    auth_service=auth, learning_service=learning, personal_memory_service=pm,
                )
                self.assertEqual(pm.list_memories(tok, sid), [])
                self.assertFalse(out[12]["visible"])  # No false auto-save notice

            # Lasting preferences in Smart Auto-Save ARE saved & notified!
            for text in ("I enjoy walking.", "My favourite food is pizza."):
                b, ep, *_ = speakmate_app.begin_guarded_text_action(text, False, sid, tok, auth_service=auth)
                out = speakmate_app.execute_guarded_text_step(
                    text, reg[12 + 6], {}, b, sid, ep, tok,
                    feedback_service=fb_svc, practice_mode="Everyday Conversation",
                    auth_service=auth, learning_service=learning, personal_memory_service=pm,
                )
                self.assertTrue(out[12]["visible"])

            self.assertEqual(
                {m.fact_text for m in pm.list_memories(tok, sid, status="approved")},
                {"enjoy walking", "favourite food is pizza"},
            )

            # Pre-existing legacy temporary activity row in SQLite is flagged in UI & removed by cleanup,
            # leaving valid lasting memories untouched!
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO personal_memories (
                            memory_id, user_id, category, fact_text, normalized_key,
                            status, source_mode, source_turn_id, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "old-temp-walk", user_id, "hobby", "Went for a walk this evening",
                            "hobby:went for a walk this evening", "approved", "Everyday Conversation",
                            "", "2026-11-28T00:00:00+00:00", "2026-11-28T00:00:00+00:00",
                        ),
                    )
            refreshed = speakmate_app.execute_refresh_memory_ui(
                tok, sid, auth_service=auth, personal_memory_service=pm
            )
            self.assertIn("Cleanup Available", refreshed[3])
            self.assertTrue(any("Flagged: Temporary/Invalid" in str(r[2]) for r in refreshed[4]))

            cleaned = speakmate_app.handle_clean_invalid_memories(
                tok, sid, auth_service=auth, personal_memory_service=pm
            )
            self.assertIn("Removed 1", cleaned[8]["value"])
            self.assertEqual(
                {m.fact_text for m in pm.list_memories(tok, sid)},
                {"enjoy walking", "favourite food is pizza"},
            )

    def test_casual_greetings_and_unrelated_turns_never_leak_education_hobbies_or_career(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "strict_rel.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )
            sid = speakmate_app._new_session_id()
            sess = auth.register_account(
                username="strict_u", display_name="Tony",
                password="StrictPass123!", confirm_password="StrictPass123!", session_id=sid,
            )
            pm.add_or_update_manual_memory(sess.token, sid, category="preferred_name", fact_text="Tony", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="hobby", fact_text="enjoy walking", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="education", fact_text="BTech Computer Science", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="career_goal", fact_text="backend engineering", approve=True)

            # Even with prior conversation history mentioning work, casual small talk & unrelated turns
            # MUST NOT retrieve hobby, education, or career goals!
            prior_hist = [
                {"role": "assistant", "content": "Hi Tony! Ready for practice?"},
                {"role": "user", "content": "I am preparing my software resume."},
                {"role": "assistant", "content": "What section are you focusing on?"},
            ]
            for casual_msg in ("Hi!", "Good morning, how are you?", "The weather is rainy outside today."):
                for mode in ("Everyday Conversation", "Job Interview", "Travel English"):
                    blk = learning.build_bounded_memory_prompt_block(
                        auth_token=sess.token,
                        session_id=sid,
                        current_user_message=casual_msg,
                        practice_mode=mode,
                        history=prior_hist,
                    )
                    self.assertNotIn("enjoy walking", blk)
                    self.assertNotIn("BTech Computer Science", blk)
                    self.assertNotIn("backend engineering", blk)

            # Relevant & explicit recall requests DO retrieve matching approved facts cleanly!
            walk_blk = learning.build_bounded_memory_prompt_block(
                auth_token=sess.token,
                session_id=sid,
                current_user_message="I love walking in the park after sunset.",
                practice_mode="Everyday Conversation",
                history=[],
            )
            self.assertIn("enjoy walking", walk_blk)
            self.assertNotIn("backend engineering", walk_blk)

            recall_blk = learning.build_bounded_memory_prompt_block(
                auth_token=sess.token,
                session_id=sid,
                current_user_message="What do you remember about me?",
                practice_mode="Everyday Conversation",
                history=[],
            )
            self.assertIn("Tony", recall_blk)
            self.assertIn("enjoy walking", recall_blk)
            self.assertIn("BTech Computer Science", recall_blk)
            self.assertIn("backend engineering", recall_blk)


if __name__ == "__main__":
    unittest.main(verbosity=2)
