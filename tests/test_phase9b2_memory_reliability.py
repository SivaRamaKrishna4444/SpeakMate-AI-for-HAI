"""Deterministic regression tests for Phase 9B.2 Personal Memory Reliability Fix."""

from __future__ import annotations

import ast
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
    GeminiFeedbackService,
    build_feedback_system_instruction,
)
from services.gemini_service import build_conversation_system_instruction  # noqa: E402
from services.learning_service import LearningService  # noqa: E402
from services.personal_memory_service import (  # noqa: E402
    PersonalMemoryService,
    build_personalized_opening_message,
    classify_recall_question,
    is_recall_question,
    parse_natural_memory_command,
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
        "fluency_tips": ["Keep practicing naturally."],
        "personalized_exercise": None,
        "encouragement": "Good question!",
        "personal_memory_candidates": candidates or [],
    }


class TestPhase9B2RecallQuestionsAndFiltering(unittest.TestCase):
    def test_recall_questions_never_parse_as_commands_or_create_candidates(self) -> None:
        recall_inputs = (
            ("Do you remember my name?", "preferred_name"),
            ("What do you remember about me?", "all"),
            ("Do you remember my hobbies?", "hobby"),
            ("What do I study?", "education"),
            ("What is my goal?", "goal"),
            ("Can you tell me what you know about me?", "all"),
        )
        for text, expected_target in recall_inputs:
            self.assertTrue(is_recall_question(text), msg=f"Should detect recall: {text}")
            self.assertEqual(classify_recall_question(text), expected_target)
            self.assertIsNone(
                parse_natural_memory_command(text),
                msg=f"Recall question must never parse as command: {text}",
            )

        # Vague/question-derived strings rejected by sanitizer
        for bad in ("my name", "about me", "hobbies?", "me", "something", "what do you remember?"):
            self.assertIsNone(sanitize_personal_fact("interest", bad))
            self.assertIsNone(sanitize_personal_fact("preferred_name", bad))

        # Explicit remember & forget commands still work cleanly
        rem = parse_natural_memory_command("Remember that I enjoy sketching")
        assert rem is not None
        self.assertEqual((rem.action, rem.fact_text), ("remember", "sketching"))

        rem_name = parse_natural_memory_command("Remember that my name is Tony")
        assert rem_name is not None
        self.assertEqual((rem_name.action, rem_name.category, rem_name.fact_text), ("remember", "preferred_name", "Tony"))

        # End-to-end turn: even if Gemini emits rogue candidates on a recall question, zero items created!
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "recall_no_cand.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )
            fb_models = _FakeModels(
                responses=[
                    _fb_json(
                        "Your preferred name is Tony!",
                        candidates=[{"category": "interest", "fact": "my name"}],
                    ),
                    _fb_json(
                        "You prefer Tony and study Computer Science.",
                        candidates=[{"category": "interest", "fact": "about me"}],
                    ),
                ]
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )

            sid = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "tony_u", "Anthony", "TonyPass123!", "TonyPass123!", sid,
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            tok = str(reg[0])
            pm.add_or_update_manual_memory(tok, sid, category="preferred_name", fact_text="Tony", approve=True)
            pm.add_or_update_manual_memory(tok, sid, category="education", fact_text="BTech Computer Science", approve=True)

            b1, ep1, *_ = speakmate_app.begin_guarded_text_action(
                "Do you remember my name?", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "Do you remember my name?", reg[12 + 6], {}, b1, sid, ep1, tok,
                feedback_service=fb_svc, practice_mode="Everyday Conversation",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            b2, ep2, *_ = speakmate_app.begin_guarded_text_action(
                "What do you remember about me?", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "What do you remember about me?", reg[12 + 6], {}, b2, sid, ep2, tok,
                feedback_service=fb_svc, practice_mode="Job Interview",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )

            # Strictly 1 API call per turn (2 total), no invalid records created, no pending banner!
            self.assertEqual(len(fb_models.calls), 2)
            self.assertIsNone(pm.get_pending_action(tok))
            facts = {m.fact_text for m in pm.list_memories(tok, sid)}
            self.assertEqual(facts, {"Tony", "BTech Computer Science"})

            # Prompt sent for recall questions grounded strictly in approved facts
            name_prompt = fb_models.calls[0]["contents"][-1].parts[0].text
            self.assertIn("Direct memory question target (Preferred Name)", name_prompt)
            self.assertIn("Tony", name_prompt)
            summary_prompt = fb_models.calls[1]["contents"][-1].parts[0].text
            self.assertIn("Direct memory summary request", summary_prompt)
            self.assertIn("Tony", summary_prompt)
            self.assertIn("BTech Computer Science", summary_prompt)

    def test_english_learning_goals_categorized_correctly_not_career_goal(self) -> None:
        # NL Remember statement for English fluency -> learning_preference
        cmd_eng = parse_natural_memory_command(
            "Remember that my goal is to improve my spoken English fluency"
        )
        assert cmd_eng is not None
        self.assertEqual(cmd_eng.category, "learning_preference")

        # Misclassified Gemini passive candidate -> corrected automatically to learning_preference
        self.assertEqual(
            sanitize_personal_fact("career_goal", "improve spoken English and pronunciation"),
            ("learning_preference", "improve spoken English and pronunciation"),
        )
        self.assertEqual(
            sanitize_personal_fact("career_goal", "speak English more confidently"),
            ("learning_preference", "speak English more confidently"),
        )
        # Actual career ambition stays career_goal
        self.assertEqual(
            sanitize_personal_fact("career_goal", "machine learning engineer"),
            ("career_goal", "machine learning engineer"),
        )


class TestPhase9B2GreetingsCleanupAndTravelSafety(unittest.TestCase):
    def test_greetings_natural_concise_and_ignore_invalid_db_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_invalid.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )

            sid = speakmate_app._new_session_id()
            sess = auth.register_account(
                username="tony_clean",
                display_name="Anthony",
                password="PassWord9B2!",
                confirm_password="PassWord9B2!",
                session_id=sid,
            )
            pm.add_or_update_manual_memory(sess.token, sid, category="preferred_name", fact_text="Tony", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="education", fact_text="BTech Computer Science", approve=True)
            # Simulate pre-existing buggy rows stored directly in SQLite by Phase 9B.1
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
                            "bad-1", sess.user_id, "interest", "about me", "interest:about me",
                            "approved", "Everyday Conversation", "", "2026-11-28T00:00:00+00:00", "2026-11-28T00:00:00+00:00",
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO personal_memories (
                            memory_id, user_id, category, fact_text, normalized_key,
                            status, source_mode, source_turn_id, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "bad-2", sess.user_id, "interest", "my name", "interest:my name",
                            "approved", "Everyday Conversation", "", "2026-11-28T00:00:00+00:00", "2026-11-28T00:00:00+00:00",
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO personal_memories (
                            memory_id, user_id, category, fact_text, normalized_key,
                            status, source_mode, source_turn_id, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "goal-eng", sess.user_id, "career_goal", "improve spoken English fluency",
                            "career_goal:improve spoken english fluency",
                            "approved", "Everyday Conversation", "", "2026-11-28T00:00:00+00:00", "2026-11-28T00:00:00+00:00",
                        ),
                    )

            # Even BEFORE manual cleanup, greetings across all 5 modes prioritize Tony,
            # ignore 'about me' / 'my name', avoid Travel 'trip connected to ...', and avoid 'Welcome...Welcome...'
            for mode in PRACTICE_MODE_NAMES:
                g = pm.get_personalized_opening_message(
                    auth_token=sess.token, session_id=sid, practice_mode=mode, is_returning=True
                )
                self.assertTrue(g.startswith("Welcome back, Tony!"))
                self.assertNotIn("Welcome back, Tony! Welcome", g)
                self.assertNotIn("about me", g.lower())
                self.assertNotIn("my name", g.lower())
                self.assertNotIn("trip connected to", g.lower())
                self.assertNotIn("Anthony", g)

            # Recall context BEFORE cleanup still excludes invalid rows
            block = learning.build_bounded_memory_prompt_block(
                auth_token=sess.token, session_id=sid, current_user_message="What do you remember about me?"
            )
            self.assertIn("Tony", block)
            self.assertIn("BTech Computer Science", block)
            self.assertNotIn("about me", block.lower().split("summar")[1] if "summar" in block.lower() else block.lower())

            # Safe cleanup removes ONLY invalid entries ('about me', 'my name'),
            # recategorizes English goal -> learning_preference, and preserves valid items!
            out = speakmate_app.handle_clean_invalid_memories(
                sess.token, sid, auth_service=auth, personal_memory_service=pm
            )
            self.assertIn("Removed 2 invalid", out[8]["value"])
            self.assertIn("corrected 1 English learning goal", out[8]["value"])
            kept = pm.list_memories(sess.token, sid)
            kept_pairs = {(m.category, m.fact_text, m.status) for m in kept}
            self.assertEqual(
                kept_pairs,
                {
                    ("preferred_name", "Tony", "approved"),
                    ("education", "BTech Computer Science", "approved"),
                    ("learning_preference", "improve spoken English fluency", "approved"),
                },
            )
            # Deleted invalid entries are tombstoned and will not auto-restore
            self.assertIsNone(
                pm.process_turn_memory_signals(
                    auth_token=sess.token,
                    session_id=sid,
                    user_text="Tell me something",
                    practice_mode="Everyday Conversation",
                    extracted_candidates=[("interest", "about me"), ("interest", "my name")],
                )
            )

    def test_recall_when_paused_or_empty_and_travel_fictional_passport_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "paused_recall.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )
            sid = speakmate_app._new_session_id()
            sess = auth.register_account(
                username="mira_u",
                display_name="Mira",
                password="MiraPass123!",
                confirm_password="MiraPass123!",
                session_id=sid,
            )
            pm.add_or_update_manual_memory(sess.token, sid, category="hobby", fact_text="painting", approve=False)  # Pending only!

            # Unapproved pending items must NOT appear in recall context
            ctx_pending = pm.build_recall_prompt_context(sess.token, sid, "What are my hobbies?")
            self.assertIn("No approved Hobby is saved", ctx_pending)
            self.assertNotIn("painting", ctx_pending.lower())

            # Paused memory produces paused directive cleanly
            pm.approve_all_pending(sess.token, sid)
            pm.set_enabled(sess.token, sid, False)
            ctx_paused = learning.build_bounded_memory_prompt_block(
                auth_token=sess.token, session_id=sid, current_user_message="What do you remember about me?"
            )
            self.assertIn("PAUSED", ctx_paused)
            self.assertNotIn("painting", ctx_paused.lower())

        # Travel English prompts explicitly instruct fictional rather than real passport details
        travel_fb = build_feedback_system_instruction("Travel English").lower()
        travel_conv = build_conversation_system_instruction("Travel English").lower()
        for prompt in (travel_fb, travel_conv):
            self.assertIn("real passport", prompt)
            self.assertIn("fictional", prompt)

        # AST check: clean_invalid_memories_button wired with my_memory_outputs (len 12)
        tree = ast.parse((PROJECT_ROOT / "app.py").read_text(encoding="utf-8"))
        build_fn = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_app"
        )
        hooked = set()
        for node in ast.walk(build_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                for kw in node.keywords:
                    if kw.arg == "fn" and isinstance(kw.value, ast.Name):
                        hooked.add((owner, kw.value.id))
        self.assertIn(("clean_invalid_memories_button", "on_clean_invalid_memories"), hooked)
        self.assertEqual(len(speakmate_app.MY_MEMORY_OUTPUT_KEYS), 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
