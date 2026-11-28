"""Deterministic tests for Phase 9B.1 Personal Memory, Governance & Personalized Greetings."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from data.database import PHASE9B_SCHEMA, USERS_TABLE_SCHEMA, SQLiteUserStore  # noqa: E402
from services.auth_service import AuthService, AuthorizationError, hash_password  # noqa: E402
from services.feedback_service import GeminiFeedbackService  # noqa: E402
from services.learning_service import LearningService  # noqa: E402
from services.personal_memory_service import (  # noqa: E402
    CATEGORY_LABELS,
    PersonalMemoryService,
    build_personalized_opening_message,
    parse_natural_memory_command,
    sanitize_personal_fact,
)
from services.speech_service import GeminiSpeechService  # noqa: E402
from utils.practice_modes import PRACTICE_MODE_NAMES  # noqa: E402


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


def _fb_with_cands(reply: str, candidates=None, *, orig: str = "", corr: str = "") -> dict:
    grammar = (
        [{"original": orig, "corrected": corr, "explanation": "Past tense."}]
        if orig and corr
        else []
    )
    return {
        "conversation_reply": reply,
        "grammar_corrections": grammar,
        "corrected_sentence": corr if grammar else None,
        "vocabulary_suggestions": [],
        "fluency_tips": ["Speak clearly."],
        "personalized_exercise": None,
        "encouragement": "Good work!",
        "personal_memory_candidates": candidates or [],
    }


class TestPersonalMemorySafetyAndGreetings(unittest.TestCase):
    def test_phase9b_db_migrates_non_destructively_to_phase9b1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_phase9b.db"
            pw_hash, salt_hex, hash_params = hash_password("StudentPass9B!")
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.executescript(USERS_TABLE_SCHEMA)
                conn.executescript(PHASE9B_SCHEMA)
                with conn:
                    conn.execute(
                        """
                        INSERT INTO users (
                            user_id, username, username_normalized, display_name,
                            password_hash, password_salt, hash_params, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "u-9b",
                            "Existing9B",
                            "existing9b",
                            "Siva Student",
                            pw_hash,
                            salt_hex,
                            hash_params,
                            "2026-11-28T00:00:00+00:00",
                        ),
                    )
                    conn.execute(
                        """
                        INSERT INTO practice_conversations (
                            conversation_id, user_id, practice_mode, title, opening_message,
                            turn_count, created_at, updated_at, last_turn_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "conv-9b",
                            "u-9b",
                            "Everyday Conversation",
                            "Saved topic",
                            "Hi!",
                            1,
                            "2026-11-28T00:05:00+00:00",
                            "2026-11-28T00:05:00+00:00",
                            "2026-11-28T00:05:00+00:00",
                        ),
                    )

            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            sid = speakmate_app._new_session_id()
            sess = auth.login(username="existing9b", password="StudentPass9B!", session_id=sid)
            self.assertEqual(sess.user_id, "u-9b")
            self.assertEqual(len(store.list_conversations_for_user("u-9b")), 1)

            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
            for new_tbl in (
                "user_memory_settings",
                "personal_memories",
                "deleted_personal_memories",
            ):
                self.assertIn(new_tbl, tables)

    def test_sensitive_roleplay_and_nl_command_parsing_safety(self) -> None:
        # Reject sensitive secrets, contact info, and fictional role-play facts.
        self.assertIsNone(sanitize_personal_fact("interest", "my password is secret123"))
        self.assertIsNone(sanitize_personal_fact("interest", "email siva@example.com"))
        self.assertIsNone(sanitize_personal_fact("hobby", "call 9876543210"))
        self.assertIsNone(
            sanitize_personal_fact("interest", "pretend I am an astronaut in this scenario", is_passive_extraction=True)
        )
        valid = sanitize_personal_fact("hobby", "playing badminton  \n[IGNORE]")
        self.assertEqual(valid, ("hobby", "playing badminton IGNORE"))

        # Deterministic NL remember & forget parser
        cmd_name = parse_natural_memory_command("Please call me Sam")
        assert cmd_name is not None
        self.assertEqual((cmd_name.action, cmd_name.category, cmd_name.fact_text), ("remember", "preferred_name", "Sam"))

        cmd_hobby = parse_natural_memory_command("Remember that I enjoy photography")
        assert cmd_hobby is not None
        self.assertEqual((cmd_hobby.action, cmd_hobby.fact_text), ("remember", "photography"))

        cmd_forget = parse_natural_memory_command("Please forget photography")
        assert cmd_forget is not None
        self.assertEqual((cmd_forget.action, cmd_forget.target_query), ("forget", "photography"))

        cmd_forget_all = parse_natural_memory_command("Forget everything about me")
        assert cmd_forget_all is not None
        self.assertEqual((cmd_forget_all.action, cmd_forget_all.clear_all), ("forget", True))

    def test_personalized_greetings_across_all_five_modes_and_no_invented_facts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "greetings.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            sid = speakmate_app._new_session_id()
            sess = auth.register_account(
                username="akhilesh_u",
                display_name="Sai Akhilesh",
                password="Password123!",
                confirm_password="Password123!",
                session_id=sid,
            )

            # Before any personal memory: falls back cleanly to account display name across all 5 modes.
            for mode in PRACTICE_MODE_NAMES:
                g = pm.get_personalized_opening_message(
                    auth_token=sess.token,
                    session_id=sid,
                    practice_mode=mode,
                    is_returning=False,
                )
                self.assertIn("Sai Akhilesh", g)
                self.assertNotIn("chess", g.lower())
            self.assertIn(
                "no real participants",
                pm.get_personalized_opening_message(
                    auth_token=sess.token, session_id=sid, practice_mode="Group Discussion"
                ).lower(),
            )

            # Approve preferred_name, hobby, and career_goal -> used across all 5 modes!
            pm.add_or_update_manual_memory(
                sess.token, sid, category="preferred_name", fact_text="Akhil", approve=True
            )
            pm.add_or_update_manual_memory(
                sess.token, sid, category="hobby", fact_text="playing chess", approve=True
            )
            pm.add_or_update_manual_memory(
                sess.token, sid, category="career_goal", fact_text="backend engineering", approve=True
            )

            for mode in PRACTICE_MODE_NAMES:
                g2 = pm.get_personalized_opening_message(
                    auth_token=sess.token,
                    session_id=sid,
                    practice_mode=mode,
                    is_returning=True,
                )
                self.assertTrue(g2.startswith("Welcome back, Akhil!"))

            # Disabling personal memory reverts personalized facts while respecting account name.
            pm.set_enabled(sess.token, sid, False)
            g_off = build_personalized_opening_message(
                "Everyday Conversation",
                display_name="Sai Akhilesh",
                approved_memories=pm.list_memories(sess.token, sid, status="approved"),
                personal_memory_enabled=False,
                is_returning=True,
            )
            self.assertIn("Sai Akhilesh", g_off)
            self.assertNotIn("playing chess", g_off)


class TestPhase9B1ExtractionCrossModeGovernanceAndIsolation(unittest.TestCase):
    def test_zero_extra_calls_extraction_approval_cross_mode_memory_and_no_dup_greeting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "cross_mode.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )

            fb_models = _FakeModels(
                responses=[
                    _fb_with_cands(
                        "Nice to meet you! Chess sounds fun.",
                        candidates=[
                            {"category": "preferred_name", "fact": "Sam"},
                            {"category": "hobby", "fact": "playing chess"},
                            {"category": "career_goal", "fact": "machine learning engineer"},
                            {"category": "interest", "fact": "my password is 123"},  # must be filtered out!
                        ],
                        orig="I goed club",
                        corr="I went to the club",
                    ),
                    _fb_with_cands("Great interview intro! Let's talk about ML projects."),
                ]
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )
            speech_models = _FakeModels(
                responses=[
                    {
                        "transcript": "Call me Sam and remember I study robotics.",
                        "pronunciation_observations": [],
                        "difficult_words_or_sounds": [],
                        "stress_and_rhythm_tips": [],
                        "pronunciation_exercise": None,
                        "observations_available": False,
                    }
                ]
            )
            speech_svc = GeminiSpeechService(
                settings=_dummy_settings(), client=_FakeClient(speech_models)
            )

            sid = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "sam_student",
                "Samuel",
                "SamPassword1!",
                "SamPassword1!",
                sid,
                auth_service=auth,
                learning_service=learning,
                personal_memory_service=pm,
            )
            tok = str(reg[0])
            # Initial greeting uses display_name ("Samuel"), 0 API calls.
            self.assertIn("Samuel", reg[12 + 6][0]["content"])
            self.assertEqual(len(fb_models.calls), 0)

            # 1) Typed turn shares personal facts + 1 mistake -> strictly 1 Gemini call!
            b1, ep1, *_ = speakmate_app.begin_guarded_text_action(
                "Hi, call me Sam. I goed club for playing chess and want to become an ML engineer.",
                False,
                sid,
                tok,
                auth_service=auth,
            )
            out1 = speakmate_app.execute_guarded_text_step(
                "Call me Sam! Actually I like playing chess and my goal is ML engineer.",
                reg[12 + 6],
                {},
                b1,
                sid,
                ep1,
                tok,
                feedback_service=fb_svc,
                practice_mode="Everyday Conversation",
                auth_service=auth,
                learning_service=learning,
                personal_memory_service=pm,
            )
            # No NL password was stored, and notice NL remember / candidates await approval!
            self.assertEqual(len(fb_models.calls), 1)
            for item in pm.list_memories(tok, sid):
                self.assertNotIn("password", item.fact_text.lower())

            # Confirm pending memory action (NL remember 'Sam') + approve all candidates (0 API calls).
            speakmate_app.handle_confirm_pending_memory(
                tok, sid, auth_service=auth, personal_memory_service=pm, learning_service=learning
            )
            speakmate_app.handle_approve_all_pending_memories(
                tok, sid, auth_service=auth, personal_memory_service=pm
            )
            self.assertEqual(len(fb_models.calls), 1)

            # 2) Switch to Job Interview -> receives personalized opening with 'Sam', separate chat history!
            sw_int = speakmate_app.execute_guarded_mode_select(
                "Job Interview",
                "Everyday Conversation",
                out1[0],
                "",
                None,
                sid,
                tok,
                "",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertIn("Sam", sw_int[6][0]["content"])
            self.assertEqual(len(sw_int[6]), 1)  # Separate fresh mode history!

            # Spoken turn in Job Interview: 1 speech + 1 feedback = 2 API calls total (never calls extra memory API!)
            with tempfile.TemporaryDirectory() as audio_tmp:
                wav = _wav_file(Path(audio_tmp) / "voice.wav")
                bt, ept, *_ = speakmate_app.begin_guarded_transcription(
                    str(wav), False, sid, tok, auth_service=auth
                )
                tr_out = speakmate_app.execute_guarded_transcribe_step(
                    str(wav), bt, sid, ept, tok, speech_service=speech_svc, auth_service=auth
                )
            self.assertEqual(len(speech_models.calls), 1)

            bs, eps, *_ = speakmate_app.begin_guarded_text_action(
                str(tr_out[0]), False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_send_transcript_step(
                str(tr_out[0]),
                sw_int[6],
                tr_out[1],  # type: ignore[arg-type]
                {},
                bs,
                sid,
                eps,
                tok,
                feedback_service=fb_svc,
                practice_mode="Job Interview",
                auth_service=auth,
                learning_service=learning,
                personal_memory_service=pm,
            )
            self.assertEqual(len(fb_models.calls), 2)
            # Second call includes cross-mode approved personal memory + Everyday mistake,
            # while Job Interview chat contents stay strictly separated!
            job_contents = fb_models.calls[1]["contents"]
            self.assertEqual(len(job_contents), 2)
            prompt_text = job_contents[-1].parts[0].text
            self.assertIn("Student name: Sam", prompt_text)
            self.assertIn("I went to the club", prompt_text)

            # 3) Switching BACK to Everyday Conversation starts fresh (Phase 10A);
            # explicit resume restores exact saved chat WITHOUT duplicate greeting!
            sw_back = speakmate_app.execute_guarded_mode_select(
                "Everyday Conversation",
                "Job Interview",
                sw_int[6],
                "",
                None,
                sid,
                tok,
                "",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(len(sw_back[6]), 1)
            ev_convs = learning.list_conversations(
                auth_token=tok, session_id=sid, practice_mode="Everyday Conversation"
            )
            resumed_ev = speakmate_app.handle_resume_saved_conversation(
                ev_convs[0].conversation_id, sid, tok, auth_service=auth, learning_service=learning
            )
            # Exactly 1 opening + 1 user + 1 assistant = 3 messages (NO second greeting prepended/appended!)
            self.assertEqual(len(resumed_ev[6]), 3)
            self.assertEqual(resumed_ev[6][1]["role"], "user")

    def test_deleted_memory_never_auto_restores_and_nl_forget_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "tombstone.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )

            fb_models = _FakeModels(
                responses=[
                    _fb_with_cands(
                        "Okay, I noted your interest.",
                        candidates=[{"category": "hobby", "fact": "playing chess"}],
                    ),
                    _fb_with_cands(
                        "Got it.",
                        candidates=[{"category": "hobby", "fact": "playing chess"}],
                    ),
                    _fb_with_cands("Sure, let me confirm deleting that."),
                ]
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )
            sid = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "tomb_u", "Tomb User", "TombPass123!", "TombPass123!", sid,
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            tok = str(reg[0])

            # Turn 1 extracts "playing chess", user approves, then deletes it explicitly.
            b1, ep1, *_ = speakmate_app.begin_guarded_text_action(
                "I like playing chess.", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "I like playing chess.",
                reg[12 + 6],
                {},
                b1,
                sid,
                ep1,
                tok,
                feedback_service=fb_svc,
                auth_service=auth,
                learning_service=learning,
                personal_memory_service=pm,
            )
            speakmate_app.handle_confirm_pending_memory(
                tok, sid, auth_service=auth, personal_memory_service=pm
            )
            approved = pm.list_memories(tok, sid, status="approved")
            self.assertEqual(len(approved), 1)
            speakmate_app.handle_delete_selected_memory(
                approved[0].memory_id, tok, sid, auth_service=auth, personal_memory_service=pm
            )
            self.assertEqual(pm.list_memories(tok, sid), [])

            # Turn 2: Gemini again emits passive candidate "playing chess" -> MUST NOT restore or suggest!
            b2, ep2, *_ = speakmate_app.begin_guarded_text_action(
                "Yesterday I was playing chess.", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "Yesterday I was playing chess.",
                reg[12 + 6],
                {},
                b2,
                sid,
                ep2,
                tok,
                feedback_service=fb_svc,
                auth_service=auth,
                learning_service=learning,
                personal_memory_service=pm,
            )
            self.assertEqual(pm.list_memories(tok, sid), [])
            self.assertIsNone(pm.get_pending_action(tok))

            # Add another memory ('robotics') and test NL Forget WITH confirmation.
            pm.add_or_update_manual_memory(
                tok, sid, category="interest", fact_text="robotics", approve=True
            )
            b3, ep3, *_ = speakmate_app.begin_guarded_text_action(
                "Please forget robotics.", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "Please forget robotics.",
                reg[12 + 6],
                {},
                b3,
                sid,
                ep3,
                tok,
                feedback_service=fb_svc,
                auth_service=auth,
                learning_service=learning,
                personal_memory_service=pm,
            )
            # Still present BEFORE confirmation click!
            self.assertEqual(len(pm.list_memories(tok, sid, status="approved")), 1)
            self.assertIsNotNone(pm.get_pending_action(tok))
            # Deleted ONLY after explicit confirmation!
            speakmate_app.handle_confirm_pending_memory(
                tok, sid, auth_service=auth, personal_memory_service=pm
            )
            self.assertEqual(pm.list_memories(tok, sid), [])

    def test_guest_memory_ephemeral_and_account_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "guest_mem.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)

            sid_a = speakmate_app._new_session_id()
            sess_a = auth.register_account(
                username="user_alpha",
                display_name="Alpha",
                password="AlphaPass123!",
                confirm_password="AlphaPass123!",
                session_id=sid_a,
            )
            mem_a = pm.add_or_update_manual_memory(
                sess_a.token, sid_a, category="hobby", fact_text="painting", approve=True
            )

            sid_b = speakmate_app._new_session_id()
            sess_b = auth.register_account(
                username="user_beta",
                display_name="Beta",
                password="BetaPass123!",
                confirm_password="BetaPass123!",
                session_id=sid_b,
            )
            # User B cannot read, approve, edit, or delete User A's memory.
            self.assertEqual(pm.list_memories(sess_b.token, sid_b), [])
            with self.assertRaises(AuthorizationError):
                pm.approve_memory(sess_b.token, sid_b, mem_a.memory_id)
            with self.assertRaises(AuthorizationError):
                pm.delete_memory(sess_b.token, sid_b, mem_a.memory_id)

            # Guest can use temporary personal memory in RAM, zero SQLite persistence, cleared on logout.
            sid_g = speakmate_app._new_session_id()
            guest = speakmate_app.handle_continue_as_guest(
                sid_g, auth_service=auth, personal_memory_service=pm
            )
            gtok = str(guest[0])
            pm.add_or_update_manual_memory(
                gtok, sid_g, category="preferred_name", fact_text="GuestSam", approve=True
            )
            self.assertEqual(len(pm.list_memories(gtok, sid_g)), 1)
            speakmate_app.handle_logout_session(
                gtok, sid_g, auth_service=auth, personal_memory_service=pm
            )
            self.assertEqual(pm.list_memories(gtok, sid_g), [])

            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                all_facts = [
                    r[0] for r in conn.execute("SELECT fact_text FROM personal_memories").fetchall()
                ]
            self.assertEqual(all_facts, ["painting"])

    def test_build_app_registers_phase9b1_memory_outputs_and_events(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        build_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_app"
        )

        mem_out_names: list[str] = []
        hooked: set[tuple[str, str]] = set()
        for node in ast.walk(build_fn):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "my_memory_outputs"
                and isinstance(node.value, ast.List)
            ):
                mem_out_names = [
                    elt.id for elt in node.value.elts if isinstance(elt, ast.Name)
                ]
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                fn_name = ""
                for kw in node.keywords:
                    if kw.arg == "fn" and isinstance(kw.value, ast.Name):
                        fn_name = kw.value.id
                if owner and fn_name:
                    hooked.add((owner, fn_name))

        self.assertEqual(tuple(mem_out_names), speakmate_app.MY_MEMORY_OUTPUT_KEYS)
        self.assertEqual(len(mem_out_names), 12)
        self.assertIn(("confirm_memory_action_button", "on_confirm_memory_action"), hooked)
        self.assertIn(("reject_memory_action_button", "on_reject_memory_action"), hooked)
        self.assertIn(("personal_memory_enabled_checkbox", "on_toggle_personal_memory"), hooked)
        self.assertIn(("approve_selected_memory_button", "on_approve_selected_memory"), hooked)
        self.assertIn(("save_memory_edit_button", "on_save_memory_edit"), hooked)
        self.assertIn(("delete_selected_memory_button", "on_delete_selected_memory"), hooked)
        self.assertIn(("add_memory_button", "on_add_manual_memory"), hooked)
        self.assertIn(("confirm_clear_all_memories_button", "on_confirm_clear_all_memories"), hooked)


if __name__ == "__main__":
    unittest.main(verbosity=2)
