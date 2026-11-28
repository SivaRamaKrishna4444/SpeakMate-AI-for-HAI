"""Deterministic regression tests for Phase 9B.3 Hybrid Memory & Conversation Refinement."""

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
from services.auth_service import AuthService, hash_password  # noqa: E402
from services.feedback_service import (  # noqa: E402
    FEEDBACK_SYSTEM_INSTRUCTION,
    GeminiFeedbackService,
)
from services.learning_service import LearningService  # noqa: E402
from services.personal_memory_service import (  # noqa: E402
    MEMORY_MODE_ASK_BEFORE_SAVING,
    MEMORY_MODE_LABELS,
    MEMORY_MODE_OFF,
    MEMORY_MODE_SMART_AUTO_SAVE,
    PersonalMemoryService,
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
        "fluency_tips": ["Nice clarity."],
        "personalized_exercise": None,
        "encouragement": "Keep it up!",
        "personal_memory_candidates": candidates or [],
    }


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


class TestPhase9B3HybridMemorySettings(unittest.TestCase):
    def test_schema_migration_and_persistent_three_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_9b1.db"
            pw_hash, salt_hex, hash_params = hash_password("StudentPass9B3!")
            # Build a Phase 9B.1 database WITHOUT `memory_mode` column on user_memory_settings.
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.executescript(USERS_TABLE_SCHEMA)
                conn.executescript(PHASE9B_SCHEMA)
                conn.executescript(
                    """
                    CREATE TABLE user_memory_settings (
                        user_id TEXT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
                        personal_memory_enabled INTEGER NOT NULL DEFAULT 1,
                        updated_at TEXT NOT NULL
                    );
                    CREATE TABLE personal_memories (
                        memory_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                        category TEXT NOT NULL,
                        fact_text TEXT NOT NULL,
                        normalized_key TEXT NOT NULL,
                        status TEXT NOT NULL,
                        source_mode TEXT NOT NULL DEFAULT '',
                        source_turn_id TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE (user_id, normalized_key)
                    );
                    CREATE TABLE deleted_personal_memories (
                        block_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                        normalized_key TEXT NOT NULL,
                        category TEXT NOT NULL,
                        fact_lower TEXT NOT NULL,
                        deleted_at TEXT NOT NULL,
                        UNIQUE (user_id, normalized_key)
                    );
                    """
                )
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
                            "u-1", "Tony9B1", "tony9b1", "Tony",
                            pw_hash, salt_hex, hash_params, "2026-11-28T00:00:00+00:00",
                        ),
                    )
                    conn.execute(
                        "INSERT INTO user_memory_settings (user_id, personal_memory_enabled, updated_at) VALUES (?, ?, ?)",
                        ("u-1", 1, "2026-11-28T00:00:00+00:00"),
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
                            "m-1", "u-1", "preferred_name", "Tony", "preferred_name:tony",
                            "approved", "manual", "", "2026-11-28T00:00:00+00:00", "2026-11-28T00:00:00+00:00",
                        ),
                    )

            # Initialize upgraded SQLiteUserStore -> non-destructive migration!
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            sid = speakmate_app._new_session_id()
            sess = auth.login(username="tony9b1", password="StudentPass9B3!", session_id=sid)

            # Existing memory preserved & migrated mode defaults to Ask Before Saving.
            self.assertEqual([m.fact_text for m in pm.list_memories(sess.token, sid)], ["Tony"])
            self.assertEqual(pm.get_memory_mode(sess.token, sid), MEMORY_MODE_ASK_BEFORE_SAVING)

            # Opt in explicitly to Smart Auto-Save via UI handler -> persists across restart.
            radio_val, *mem_outs = speakmate_app.handle_change_memory_mode(
                MEMORY_MODE_LABELS[MEMORY_MODE_SMART_AUTO_SAVE],
                sess.token,
                sid,
                auth_service=auth,
                personal_memory_service=pm,
            )
            self.assertEqual(radio_val, MEMORY_MODE_LABELS[MEMORY_MODE_SMART_AUTO_SAVE])
            self.assertTrue(mem_outs[2])  # checkbox synced True
            self.assertIn("Smart Auto-Save", mem_outs[8]["value"])

            # Fresh store/auth/pm simulating restart remembers Smart Auto-Save!
            store2 = SQLiteUserStore(db_path=db_path)
            auth2 = AuthService(user_store=store2)
            pm2 = PersonalMemoryService(user_store=store2, auth_service=auth2)
            sid2 = speakmate_app._new_session_id()
            sess2 = auth2.login(username="tony9b1", password="StudentPass9B3!", session_id=sid2)
            self.assertEqual(pm2.get_memory_mode(sess2.token, sid2), MEMORY_MODE_SMART_AUTO_SAVE)
            self.assertEqual(
                speakmate_app.handle_sync_memory_mode_radio(
                    sess2.token, sid2, auth_service=auth2, personal_memory_service=pm2
                ),
                MEMORY_MODE_LABELS[MEMORY_MODE_SMART_AUTO_SAVE],
            )

            # Switch to Personal Memory Off -> persists and disables memory without wiping records.
            radio_off, *off_outs = speakmate_app.handle_change_memory_mode(
                MEMORY_MODE_LABELS[MEMORY_MODE_OFF],
                sess2.token,
                sid2,
                auth_service=auth2,
                personal_memory_service=pm2,
            )
            self.assertEqual(radio_off, MEMORY_MODE_LABELS[MEMORY_MODE_OFF])
            self.assertFalse(off_outs[2])
            self.assertEqual(pm2.get_memory_mode(sess2.token, sid2), MEMORY_MODE_OFF)
            self.assertEqual(len(pm2.list_memories(sess2.token, sid2)), 1)

    def test_smart_auto_save_notice_exclusions_tombstones_and_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "hybrid.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )
            fb_models = _FakeModels(
                responses=[
                    _fb_json(
                        "Watercolor painting is very relaxing!",
                        candidates=[
                            {"category": "hobby", "fact": "watercolor painting"},
                            {"category": "interest", "fact": "my password is secret123"},
                        ],
                    ),
                    _fb_json(
                        "What are my hobbies? You mentioned watercolor painting!",
                        candidates=[{"category": "interest", "fact": "watercolor painting"}],
                    ),
                    _fb_json(
                        "Maybe trying tennis sounds fun!",
                        candidates=[{"category": "hobby", "fact": "maybe playing tennis"}],
                    ),
                    _fb_json(
                        "Sounds like a fun airport roleplay!",
                        candidates=[{"category": "interest", "fact": "airline pilot"}],
                    ),
                    _fb_json(
                        "Nice to meet you!",
                        candidates=[{"category": "preferred_name", "fact": "Alex"}],
                    ),
                    _fb_json(
                        "Great spoken goal!",
                        candidates=[{"category": "education", "fact": "data science"}],
                    ),
                ]
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )

            sid = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "hybrid_u", "Sammy", "PassWord9B3!", "PassWord9B3!", sid,
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            tok = str(reg[0])
            # Seed approved Preferred Name = Tony cleanly; default starts Ask Before Saving.
            pm.add_or_update_manual_memory(tok, sid, category="preferred_name", fact_text="Tony", approve=True)
            self.assertEqual(pm.get_memory_mode(tok, sid), MEMORY_MODE_ASK_BEFORE_SAVING)

            # Explicitly opt in to Smart Auto-Save
            pm.set_memory_mode(tok, sid, MEMORY_MODE_SMART_AUTO_SAVE)

            # 1) Clear, non-sensitive, non-conflicting fact -> auto-saved + non-blocking notice!
            b1, ep1, *_ = speakmate_app.begin_guarded_text_action(
                "I enjoy watercolor painting in the evenings.", False, sid, tok, auth_service=auth
            )
            out1 = speakmate_app.execute_guarded_text_step(
                "I enjoy watercolor painting in the evenings.",
                reg[12 + 6], {}, b1, sid, ep1, tok,
                feedback_service=fb_svc, practice_mode="Everyday Conversation",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            self.assertIsNone(pm.get_pending_action(tok))
            self.assertTrue(out1[12]["visible"])  # Non-blocking status_banner notification!
            self.assertIn("Saved to Personal Memory (Smart Auto-Save)", out1[12]["value"])
            self.assertIn("watercolor painting", out1[12]["value"])
            approved_facts = {m.fact_text for m in pm.list_memories(tok, sid, status="approved")}
            self.assertEqual(approved_facts, {"Tony", "watercolor painting"})

            # 2) Recall question -> ZERO auto-save, no notice, no pending action!
            b2, ep2, *_ = speakmate_app.begin_guarded_text_action(
                "What are my hobbies?", False, sid, tok, auth_service=auth
            )
            out2 = speakmate_app.execute_guarded_text_step(
                "What are my hobbies?",
                out1[0], {}, b2, sid, ep2, tok,
                feedback_service=fb_svc, practice_mode="Everyday Conversation",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            self.assertFalse(out2[12]["visible"])
            self.assertIsNone(pm.get_pending_action(tok))

            # 3) Uncertain statement -> NEVER auto-saved!
            b3, ep3, *_ = speakmate_app.begin_guarded_text_action(
                "Maybe I will try playing tennis someday.", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "Maybe I will try playing tennis someday.",
                out2[0], {}, b3, sid, ep3, tok,
                feedback_service=fb_svc, practice_mode="Everyday Conversation",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            self.assertNotIn(
                "maybe playing tennis",
                {m.fact_text.lower() for m in pm.list_memories(tok, sid)},
            )

            # 4) Role-play statement -> NEVER auto-saved!
            b4, ep4, *_ = speakmate_app.begin_guarded_text_action(
                "Pretend I am an airline pilot for this scenario.", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "Pretend I am an airline pilot for this scenario.",
                out2[0], {}, b4, sid, ep4, tok,
                feedback_service=fb_svc, practice_mode="Travel English",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            self.assertNotIn(
                "airline pilot",
                {m.fact_text.lower() for m in pm.list_memories(tok, sid)},
            )

            # 5) Conflicting Preferred Name ('Alex' vs 'Tony') -> REQUIRES confirmation even in Smart Auto-Save!
            b5, ep5, *_ = speakmate_app.begin_guarded_text_action(
                "Actually please call me Alex now.", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "Actually please call me Alex now.",
                out2[0], {}, b5, sid, ep5, tok,
                feedback_service=fb_svc, practice_mode="Everyday Conversation",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            pending_conflict = pm.get_pending_action(tok)
            self.assertIsNotNone(pending_conflict)
            assert pending_conflict is not None
            self.assertIn("Tony", pending_conflict.prompt_text)
            self.assertIn("Alex", pending_conflict.prompt_text)
            # Preferred name remains 'Tony' until confirmed!
            self.assertEqual(
                [m.fact_text for m in pm.list_memories(tok, sid, status="approved") if m.category == "preferred_name"],
                ["Tony"],
            )
            pm.reject_pending_action(tok, sid)

            # 6) Deletion (NL Forget) -> STILL requires confirmation in Smart Auto-Save & tombstone blocks re-save!
            water_id = next(
                m.memory_id for m in pm.list_memories(tok, sid) if m.fact_text == "watercolor painting"
            )
            pm.delete_memory(tok, sid, water_id)
            self.assertIsNone(
                pm.process_turn_memory_signals(
                    auth_token=tok,
                    session_id=sid,
                    user_text="I love watercolor painting",
                    practice_mode="Everyday Conversation",
                    extracted_candidates=[("hobby", "watercolor painting")],
                )
            )
            self.assertNotIn("watercolor painting", {m.fact_text for m in pm.list_memories(tok, sid)})

            # 7) Spoken turn auto-save -> shows status notice on result[14] cleanly, 1 feedback call.
            bt, ept, *_ = speakmate_app.begin_guarded_text_action(
                "I study data science at college.", False, sid, tok, auth_service=auth
            )
            with tempfile.TemporaryDirectory() as audio_tmp:
                _ = _wav_file(Path(audio_tmp) / "dummy.wav")
                spoken_out = speakmate_app.execute_guarded_send_transcript_step(
                    "I study data science at college.",
                    out2[0],
                    {"duration_seconds": 1.2, "original_transcript": "I study data science at college."},
                    {}, bt, sid, ept, tok,
                    feedback_service=fb_svc, practice_mode="Everyday Conversation",
                    auth_service=auth, learning_service=learning, personal_memory_service=pm,
                )
            self.assertTrue(spoken_out[14]["visible"])
            self.assertIn("data science", spoken_out[14]["value"])


class TestPhase9B3ConversationAndGuestIsolation(unittest.TestCase):
    def test_guest_hybrid_modes_natural_prompt_rules_and_no_dup_greeting_on_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "conv_refine.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )

            # Guest can opt into Smart Auto-Save ephemerally in RAM with 0 SQLite persistence.
            sid_g = speakmate_app._new_session_id()
            guest = speakmate_app.handle_continue_as_guest(
                sid_g, auth_service=auth, learning_service=learning, personal_memory_service=pm
            )
            gtok = str(guest[0])
            self.assertEqual(pm.get_memory_mode(gtok, sid_g), MEMORY_MODE_ASK_BEFORE_SAVING)
            pm.set_memory_mode(gtok, sid_g, MEMORY_MODE_SMART_AUTO_SAVE)
            pm.process_turn_memory_signals(
                auth_token=gtok,
                session_id=sid_g,
                user_text="My hobby is sketching.",
                practice_mode="Everyday Conversation",
                extracted_candidates=[("hobby", "sketching")],
            )
            self.assertEqual(
                [m.fact_text for m in pm.list_memories(gtok, sid_g, status="approved")],
                ["sketching"],
            )
            speakmate_app.handle_logout_session(gtok, sid_g, auth_service=auth, personal_memory_service=pm)
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM personal_memories").fetchone()[0], 0)

            # Registered account: saved conversation keeps OLD opening verbatim even after preferred_name changes!
            fb_models = _FakeModels(responses=[_fb_json("Great start! Why do you enjoy traveling?")])
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )
            sid = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "nat_u", "OriginalName", "NatPass123!", "NatPass123!", sid,
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            tok = str(reg[0])
            original_opening = reg[12 + 6][0]["content"]
            b1, ep1, *_ = speakmate_app.begin_guarded_text_action(
                "Hi, I went hiking yesterday.", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "Hi, I went hiking yesterday.", reg[12 + 6], {}, b1, sid, ep1, tok,
                feedback_service=fb_svc, practice_mode="Everyday Conversation",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            # Now approve a new preferred name 'Tony'
            pm.add_or_update_manual_memory(tok, sid, category="preferred_name", fact_text="Tony", approve=True)

            # Restoring previous Everyday Conversation MUST keep original_opening without duplicating greeting!
            sw_job = speakmate_app.execute_guarded_mode_select(
                "Job Interview", "Everyday Conversation", reg[12 + 6], "", None, sid, tok, "",
                auth_service=auth, learning_service=learning,
            )
            # Fresh Job Interview uses 'Tony' concisely with no consecutive 'Welcome...Welcome'
            self.assertTrue(sw_job[6][0]["content"].startswith("Welcome back, Tony!"))
            self.assertNotIn("Welcome back, Tony! Welcome", sw_job[6][0]["content"])

            sw_back = speakmate_app.execute_guarded_mode_select(
                "Everyday Conversation", "Job Interview", sw_job[6], "", None, sid, tok, "",
                auth_service=auth, learning_service=learning,
            )
            # Phase 10A: mode switch starts fresh; explicit resume restores previous chat without duplicate greeting.
            self.assertEqual(len(sw_back[6]), 1)
            convs = learning.list_conversations(
                auth_token=tok, session_id=sid, practice_mode="Everyday Conversation"
            )
            resumed = speakmate_app.handle_resume_saved_conversation(
                convs[0].conversation_id, sid, tok, auth_service=auth, learning_service=learning
            )
            self.assertEqual(len(resumed[6]), 3)
            self.assertEqual(resumed[6][0]["content"], original_opening)

            # Prompt instructions: use name occasionally (not every reply), answer recall FIRST even in Travel/Interview
            inst_low = FEEDBACK_SYSTEM_INSTRUCTION.lower()
            self.assertIn("not repeat their name in every reply", inst_low)
            self.assertIn("answer the personal question first", inst_low)
            self.assertIn("vary question angles", inst_low)

            recall_ctx = pm.build_recall_prompt_context(tok, sid, "What are my hobbies?").lower()
            self.assertIn("answer first", recall_ctx)
            self.assertIn("unknown/not saved", recall_ctx)

            # All 5 fresh greetings remain concise and consistent
            for mode in PRACTICE_MODE_NAMES:
                g = pm.get_personalized_opening_message(
                    auth_token=tok, session_id=sid, practice_mode=mode, is_returning=True
                )
                self.assertTrue(g.startswith("Welcome back, Tony!"))

        # AST check for Phase 9B.3 radio wiring while keeping my_memory_outputs at length 12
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
        self.assertIn(("memory_mode_radio", "on_change_memory_mode"), hooked)
        self.assertEqual(len(speakmate_app.MY_MEMORY_OUTPUT_KEYS), 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
