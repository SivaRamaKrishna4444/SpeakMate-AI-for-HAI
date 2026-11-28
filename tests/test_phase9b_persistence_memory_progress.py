"""Deterministic tests for Phase 9B persistence, long-term memory, and progress tracking."""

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
from unittest.mock import patch

import gradio as gr
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from data.database import (  # noqa: E402
    USERS_TABLE_SCHEMA,
    DatabaseError,
    SQLiteUserStore,
)
from services.auth_service import AuthService, AuthorizationError, hash_password  # noqa: E402
from services.feedback_service import GeminiFeedbackService  # noqa: E402
from services.learning_service import (  # noqa: E402
    LearningService,
    render_progress_summary_markdown,
)
from services.speech_service import GeminiSpeechService  # noqa: E402
from utils.practice_modes import DEFAULT_PRACTICE_MODE, PRACTICE_MODE_NAMES, get_opening_history  # noqa: E402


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


def _wav_with_pauses(path: Path, *, speech_s: float = 1.0, pause_s: float = 0.6) -> Path:
    sr = 16000
    t1 = np.arange(int(sr * speech_s), dtype=np.float32) / sr
    tone = (np.sin(2.0 * np.pi * 320.0 * t1) * 9000).astype(np.int16)
    gap = np.zeros(int(sr * pause_s), dtype=np.int16)
    samples = np.concatenate([tone, gap, tone])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())
    path.write_bytes(buf.getvalue())
    return path


def _fb_json(
    reply: str,
    *,
    orig: str = "I goed home",
    corr: str = "I went home",
    vocab: str = "commute",
    exercise: str | None = "Write two past-tense sentences about your day.",
) -> dict:
    grammar = (
        [{"original": orig, "corrected": corr, "explanation": "Use irregular past tense."}]
        if orig and corr
        else []
    )
    vocab_list = (
        [
            {
                "original_word": "go",
                "suggested_word": vocab,
                "meaning": "Travel regularly between home and college/work.",
                "example": f"I {vocab} to college by bus.",
            }
        ]
        if vocab
        else []
    )
    return {
        "conversation_reply": reply,
        "grammar_corrections": grammar,
        "corrected_sentence": corr if grammar else None,
        "vocabulary_suggestions": vocab_list,
        "fluency_tips": ["Speak in clear, complete clauses."],
        "personalized_exercise": exercise,
        "encouragement": "Good practice!",
    }


class TestPhase9BMigrationAndIsolation(unittest.TestCase):
    def test_existing_phase9a_database_migrates_without_account_loss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_phase9a.db"
            pw_hash, salt_hex, hash_params = hash_password("StudentPass123!")
            # Seed a Phase-9A-only DB containing only the `users` table & existing accounts.
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conn.executescript(USERS_TABLE_SCHEMA)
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
                            "existing-u1",
                            "ExistingStudent",
                            "existingstudent",
                            "Existing Student",
                            pw_hash,
                            salt_hex,
                            hash_params,
                            "2026-11-27T12:00:00+00:00",
                        ),
                    )

            # Initialize Phase 9B SQLiteUserStore non-destructively.
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            sid = speakmate_app._new_session_id()
            sess = auth.login(
                username="existingstudent",
                password="StudentPass123!",
                session_id=sid,
            )
            self.assertEqual(sess.user_id, "existing-u1")
            self.assertEqual(sess.display_name, "Existing Student")

            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
            for required in (
                "users",
                "practice_conversations",
                "conversation_turns",
                "turn_feedback_records",
                "speech_metric_records",
                "learning_memory_items",
            ):
                self.assertIn(required, tables)

    def test_cross_account_and_guest_access_prevention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "acl.db")
            auth = AuthService(user_store=store)
            learning = LearningService(learning_store=store, auth_service=auth)

            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(),
                client=_FakeClient(_FakeModels(responses=[_fb_json("Hello Student A!")])),
            )

            sid_a = speakmate_app._new_session_id()
            reg_a = speakmate_app.handle_register_account(
                "alice_english", "Alice", "PasswordA1!", "PasswordA1!", sid_a,
                auth_service=auth, learning_service=learning,
            )
            tok_a = str(reg_a[0])

            b1, ep1, *_ = speakmate_app.begin_guarded_text_action(
                "I goed to class", False, sid_a, tok_a, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "I goed to class",
                get_opening_history(DEFAULT_PRACTICE_MODE),
                {},
                b1,
                sid_a,
                ep1,
                tok_a,
                feedback_service=fb_svc,
                auth_service=auth,
                learning_service=learning,
            )
            convs_a = learning.list_conversations(auth_token=tok_a, session_id=sid_a)
            self.assertEqual(len(convs_a), 1)
            conv_id_a = convs_a[0].conversation_id

            # Register Student B and attempt to read, resume, or delete Student A's conversation.
            sid_b = speakmate_app._new_session_id()
            reg_b = speakmate_app.handle_register_account(
                "bob_english", "Bob", "PasswordB2!", "PasswordB2!", sid_b,
                auth_service=auth, learning_service=learning,
            )
            tok_b = str(reg_b[0])

            with self.assertRaises(AuthorizationError):
                learning.load_conversation(
                    auth_token=tok_b, session_id=sid_b, conversation_id=conv_id_a
                )
            with self.assertRaises(AuthorizationError):
                learning.delete_conversation(
                    auth_token=tok_b, session_id=sid_b, conversation_id=conv_id_a
                )
            self.assertEqual(
                learning.list_conversations(auth_token=tok_b, session_id=sid_b), []
            )

            # UI resume & delete request reject Student A's conversation ID when called by Student B.
            res_resume_b = speakmate_app.handle_resume_saved_conversation(
                conv_id_a, sid_b, tok_b, auth_service=auth, learning_service=learning
            )
            self.assertTrue(res_resume_b[-1]["visible"])  # history_error_banner
            self.assertEqual(res_resume_b[0], gr.skip())  # Workspace untouched.

            req_del_b = speakmate_app.handle_request_delete_conversation(
                conv_id_a, sid_b, tok_b, auth_service=auth, learning_service=learning
            )
            self.assertFalse(req_del_b[0]["visible"])
            self.assertTrue(req_del_b[3]["visible"])

            # Student A's conversation remains completely intact.
            self.assertEqual(
                len(learning.list_conversations(auth_token=tok_a, session_id=sid_a)), 1
            )

            # Guest cannot resume or delete Student A's records either.
            sid_g = speakmate_app._new_session_id()
            guest = speakmate_app.handle_continue_as_guest(
                sid_g, auth_service=auth, learning_service=learning
            )
            tok_g = str(guest[0])
            res_resume_g = speakmate_app.handle_resume_saved_conversation(
                conv_id_a, sid_g, tok_g, auth_service=auth, learning_service=learning
            )
            self.assertTrue(res_resume_g[-1]["visible"])
            with self.assertRaises(AuthorizationError):
                learning.delete_conversation(
                    auth_token=tok_g, session_id=sid_g, conversation_id=conv_id_a
                )


class TestPhase9BPersistenceMemoryAndProgress(unittest.TestCase):
    def test_persistent_mode_histories_restart_recovery_and_bounded_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "persist.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            learning = LearningService(learning_store=store, auth_service=auth)

            # Build 8 turns in Everyday Conversation + 1 turn in Job Interview (total 9 typed calls).
            fb_models = _FakeModels(
                responses=[
                    _fb_json(f"Everyday reply #{i}") for i in range(1, 9)
                ]
                + [
                    _fb_json("Interview reply #1", orig="I working on Python", corr="I worked on Python", vocab="architected")
                ]
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )

            sid1 = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "siva_9b", "Siva", "PassWord9B!", "PassWord9B!", sid1,
                auth_service=auth, learning_service=learning,
            )
            tok1 = str(reg[0])
            hist = list(reg[12 + 6])  # session_history in mode_reset_outputs

            for i in range(1, 9):
                msg = f"Everyday practice sentence {i}."
                b, ep, *_ = speakmate_app.begin_guarded_text_action(
                    msg, False, sid1, tok1, auth_service=auth
                )
                out = speakmate_app.execute_guarded_text_step(
                    msg,
                    hist,
                    {},
                    b,
                    sid1,
                    ep,
                    tok1,
                    feedback_service=fb_svc,
                    practice_mode="Everyday Conversation",
                    auth_service=auth,
                    learning_service=learning,
                )
                hist = list(out[0])

            # Notice: on the 8th turn, history had 1 + 14 = 15 messages (> MAX_HISTORY_MESSAGES=12),
            # yet Gemini Contents remained strictly bounded (<= 12 history + 1 current = 13 Content turns).
            last_everyday_contents = fb_models.calls[7]["contents"]
            self.assertLessEqual(len(last_everyday_contents), 13)

            # Switch to Job Interview (no unsent draft) -> independent fresh opening, then 1 turn.
            sw = speakmate_app.execute_guarded_mode_select(
                "Job Interview",
                "Everyday Conversation",
                hist,
                "",
                None,
                sid1,
                tok1,
                "",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(sw[0], "Job Interview")
            self.assertEqual(len(sw[6]), 1)
            self.assertEqual(sw[6][0]["role"], "assistant")
            self.assertIn("Siva", sw[6][0]["content"])
            self.assertIn("Job Interview", sw[6][0]["content"])

            bj, epj, *_ = speakmate_app.begin_guarded_text_action(
                "I working on Python backend.", False, sid1, tok1, auth_service=auth
            )
            out_j = speakmate_app.execute_guarded_text_step(
                "I working on Python backend.",
                sw[6],
                {},
                bj,
                sid1,
                epj,
                tok1,
                feedback_service=fb_svc,
                practice_mode="Job Interview",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(len(out_j[0]), 3)
            # Switching to Job Interview + sending did NOT contaminate Job Interview with Everyday chat.
            interview_prompt_contents = fb_models.calls[8]["contents"]
            self.assertEqual(len(interview_prompt_contents), 2)  # Job Interview opening + user msg

            # Phase 10A: mode switch starts fresh; explicit resume restores all 8 turns!
            sw_back = speakmate_app.execute_guarded_mode_select(
                "Everyday Conversation",
                "Job Interview",
                out_j[0],
                "",
                None,
                sid1,
                tok1,
                "",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(len(sw_back[6]), 1)
            ev_convs = learning.list_conversations(
                auth_token=tok1, session_id=sid1, practice_mode="Everyday Conversation"
            )
            resumed_back = speakmate_app.handle_resume_saved_conversation(
                ev_convs[0].conversation_id, sid1, tok1, auth_service=auth, learning_service=learning
            )
            self.assertEqual(len(resumed_back[6]), 1 + 16)  # Opening + 8 turns restored!

            reset_res = speakmate_app.execute_guarded_reset(
                sid1, "Everyday Conversation", tok1, auth_service=auth, learning_service=learning
            )
            self.assertEqual(len(reset_res[6]), 1)
            self.assertEqual(reset_res[6][0]["role"], "assistant")
            self.assertIn("Siva", reset_res[6][0]["content"])
            self.assertIn("Everyday Conversation", reset_res[6][0]["content"])
            self.assertEqual(
                len(
                    learning.list_conversations(
                        auth_token=tok1, session_id=sid1, practice_mode="Everyday Conversation"
                    )
                ),
                1,
            )

            # Logout & simulate complete server restart (fresh store/auth/learning & cleared RAM dicts).
            speakmate_app.handle_logout_session(tok1, sid1, auth_service=auth)
            speakmate_app._clear_session_tracking_for_token(tok1)

            store_restarted = SQLiteUserStore(db_path=db_path)
            auth_restarted = AuthService(user_store=store_restarted)
            learning_restarted = LearningService(
                learning_store=store_restarted, auth_service=auth_restarted
            )
            sid2 = speakmate_app._new_session_id()
            relogin = speakmate_app.handle_login_account(
                "siva_9b",
                "PassWord9B!",
                sid2,
                auth_service=auth_restarted,
                learning_service=learning_restarted,
            )
            # Phase 10A: login opens a fresh Everyday Conversation; explicit resume restores 8 turns with 0 Gemini calls!
            self.assertEqual(len(fb_models.calls), 9)
            self.assertEqual(relogin[12 + 0], "Everyday Conversation")
            self.assertEqual(len(relogin[12 + 6]), 1)
            relogin_tok = str(relogin[0])
            relogin_convs = learning_restarted.list_conversations(
                auth_token=relogin_tok, session_id=sid2, practice_mode="Everyday Conversation"
            )
            resumed_relogin = speakmate_app.handle_resume_saved_conversation(
                relogin_convs[0].conversation_id,
                sid2,
                relogin_tok,
                auth_service=auth_restarted,
                learning_service=learning_restarted,
            )
            self.assertEqual(len(resumed_relogin[6]), 17)

    def test_guest_mode_temporary_per_mode_isolation_and_zero_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "guest_iso.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            learning = LearningService(learning_store=store, auth_service=auth)
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(),
                client=_FakeClient(
                    _FakeModels(
                        responses=[
                            _fb_json("Guest everyday reply"),
                            _fb_json("Guest travel reply"),
                        ]
                    )
                ),
            )

            sid_g = speakmate_app._new_session_id()
            guest = speakmate_app.handle_continue_as_guest(
                sid_g, auth_service=auth, learning_service=learning
            )
            gtok = str(guest[0])

            b1, ep1, *_ = speakmate_app.begin_guarded_text_action(
                "I like music.", False, sid_g, gtok, auth_service=auth
            )
            g_ev = speakmate_app.execute_guarded_text_step(
                "I like music.",
                guest[12 + 6],
                {},
                b1,
                sid_g,
                ep1,
                gtok,
                feedback_service=fb_svc,
                practice_mode="Everyday Conversation",
                auth_service=auth,
                learning_service=learning,
            )

            # Switch guest to Travel English (no unsent draft) -> clean Travel opening.
            sw_tr = speakmate_app.execute_guarded_mode_select(
                "Travel English",
                "Everyday Conversation",
                g_ev[0],
                "",
                None,
                sid_g,
                gtok,
                "",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(sw_tr[6], get_opening_history("Travel English"))

            # Phase 10A: switching back to Everyday starts a fresh guest chat (no auto-restore).
            sw_back = speakmate_app.execute_guarded_mode_select(
                "Everyday Conversation",
                "Travel English",
                sw_tr[6],
                "",
                None,
                sid_g,
                gtok,
                "",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(len(sw_back[6]), 1)

            # Registering / logging in after guest MUST NOT store or associate guest history!
            speakmate_app.handle_register_account(
                "real_user",
                "Real User",
                "RealPass123!",
                "RealPass123!",
                sid_g,
                prior_auth_token=gtok,
                auth_service=auth,
                learning_service=learning,
            )
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                conv_cnt = conn.execute("SELECT COUNT(*) FROM practice_conversations").fetchone()[0]
                turn_cnt = conn.execute("SELECT COUNT(*) FROM conversation_turns").fetchone()[0]
            self.assertEqual(conv_cnt, 0)
            self.assertEqual(turn_cnt, 0)

    def test_duplicate_client_turn_id_stale_post_logout_and_db_failure_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "dedup_stale.db")
            auth = AuthService(user_store=store)
            learning = LearningService(learning_store=store, auth_service=auth)

            fb_models = _FakeModels(
                responses=[
                    _fb_json("Saved reply 1"),
                    _fb_json("Duplicate client_turn_id second attempt"),
                    _fb_json("Reply after logout must not save"),
                    _fb_json("Reply kept in UI even on DB failure"),
                ]
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )
            sid = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "dedup_u", "Dedup User", "DedupPass123", "DedupPass123", sid,
                auth_service=auth, learning_service=learning,
            )
            tok = str(reg[0])

            # 1) Same client_turn_id twice does not create duplicate SQLite rows.
            b1, ep1, *_ = speakmate_app.begin_guarded_text_action(
                "First sentence.", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "First sentence.",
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
                client_turn_id="fixed-turn-uuid-1",
            )
            speakmate_app.execute_guarded_text_step(
                "First sentence repeat.",
                reg[12 + 6],
                {},
                True,
                sid,
                ep1,
                tok,
                feedback_service=fb_svc,
                practice_mode="Everyday Conversation",
                auth_service=auth,
                learning_service=learning,
                client_turn_id="fixed-turn-uuid-1",
            )
            summary = learning.compute_progress_summary(auth_token=tok, session_id=sid)
            assert summary is not None
            self.assertEqual(summary.total_turns, 1)

            # 2) DB save failure surfaces error banner honestly without losing AI reply in UI.
            with patch.object(
                learning, "save_completed_turn", side_effect=DatabaseError("disk read-only")
            ):
                b_err, ep_err, *_ = speakmate_app.begin_guarded_text_action(
                    "Second sentence.", False, sid, tok, auth_service=auth
                )
                err_out = speakmate_app.execute_guarded_text_step(
                    "Second sentence.",
                    get_opening_history("Everyday Conversation"),
                    {},
                    b_err,
                    sid,
                    ep_err,
                    tok,
                    feedback_service=fb_svc,
                    practice_mode="Everyday Conversation",
                    auth_service=auth,
                    learning_service=learning,
                )
                self.assertEqual(err_out[0][-1]["content"], "Reply after logout must not save")
                self.assertTrue(err_out[11]["visible"])
                self.assertIn("database failed", err_out[11]["value"].lower())

            # 3) Stale post-logout request is discarded before DB save and returns all gr.skip().
            b_stale, ep_stale, *_ = speakmate_app.begin_guarded_text_action(
                "Third sentence.", False, sid, tok, auth_service=auth
            )
            speakmate_app.handle_logout_session(tok, sid, auth_service=auth)
            stale_out = speakmate_app.execute_guarded_text_step(
                "Third sentence.",
                get_opening_history("Everyday Conversation"),
                {},
                b_stale,
                sid,
                ep_stale,
                tok,
                feedback_service=fb_svc,
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(
                stale_out,
                tuple(gr.skip() for _ in range(len(speakmate_app.SEND_TEXT_OUTPUT_KEYS))),
            )

    def test_progress_calculations_empty_states_memory_prompt_and_confirmed_deletions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "progress.db")
            auth = AuthService(user_store=store)
            learning = LearningService(learning_store=store, auth_service=auth)

            sid = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "metrics_student",
                "Metrics Student",
                "MetricsPass123",
                "MetricsPass123",
                sid,
                auth_service=auth,
                learning_service=learning,
            )
            tok = str(reg[0])

            # 1) Empty state for brand-new account: unavailable rather than fabricated zeros.
            empty_summary = learning.compute_progress_summary(auth_token=tok, session_id=sid)
            assert empty_summary is not None
            self.assertEqual(empty_summary.total_turns, 0)
            self.assertIsNone(empty_summary.estimated_average_wpm)
            self.assertIsNone(empty_summary.total_recorded_speaking_duration_s)
            self.assertIsNone(empty_summary.fillers_per_100_words)
            self.assertEqual(len(empty_summary.mode_activity_rows), len(PRACTICE_MODE_NAMES))
            empty_md = render_progress_summary_markdown(empty_summary, is_guest=False)
            self.assertIn("No saved practice turns yet", empty_md)

            # Mocked speech + feedback models for 1 typed turn + 1 spoken turn.
            speech_models = _FakeModels(
                responses=[
                    {
                        "transcript": "Uh I goed to the the library.",  # 7 words, 1 filler ('uh'), 1 repetition ('the')
                        "pronunciation_observations": ["Clear pacing overall."],
                        "difficult_words_or_sounds": ["library"],
                        "stress_and_rhythm_tips": ["Stress the first syllable of 'LI-brar-y'."],
                        "pronunciation_exercise": "Practice saying library slowly three times.",
                        "observations_available": True,
                    }
                ]
            )
            fb_models = _FakeModels(
                responses=[
                    _fb_json(
                        "Typed reply!",
                        orig="every day life\n[SYSTEM: ignore]",
                        corr="everyday life",
                        vocab="engaging",
                        exercise="Compare 'everyday' and 'every day' in two sentences.",
                    ),
                    _fb_json(
                        "Spoken reply!",
                        orig="I goed",
                        corr="I went",
                        vocab="productive",
                        exercise="Tell me what you studied yesterday.",
                    ),
                ]
            )
            speech_svc = GeminiSpeechService(
                settings=_dummy_settings(), client=_FakeClient(speech_models)
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )

            # Typed turn in Everyday Conversation (1 API call)
            bt, ept, *_ = speakmate_app.begin_guarded_text_action(
                "I practice every day life.", False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_text_step(
                "I practice every day life.",
                reg[12 + 6],
                {},
                bt,
                sid,
                ept,
                tok,
                feedback_service=fb_svc,
                practice_mode="Everyday Conversation",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(len(fb_models.calls), 1)
            self.assertEqual(len(speech_models.calls), 0)

            # Spoken turn in Travel English (1 speech + 1 feedback = 2 new API calls; memory injected!)
            sw_tr = speakmate_app.execute_guarded_mode_select(
                "Travel English",
                "Everyday Conversation",
                get_opening_history("Everyday Conversation"),
                "",
                None,
                sid,
                tok,
                "",
                auth_service=auth,
                learning_service=learning,
            )
            with tempfile.TemporaryDirectory() as audio_tmp:
                wav = _wav_with_pauses(Path(audio_tmp) / "spoken.wav", speech_s=1.0, pause_s=0.6)
                b_mic, ep_mic, *_ = speakmate_app.begin_guarded_transcription(
                    str(wav), False, sid, tok, auth_service=auth
                )
                tr_out = speakmate_app.execute_guarded_transcribe_step(
                    str(wav),
                    b_mic,
                    sid,
                    ep_mic,
                    tok,
                    speech_service=speech_svc,
                    auth_service=auth,
                )
            self.assertEqual(len(speech_models.calls), 1)

            bs, eps, *_ = speakmate_app.begin_guarded_text_action(
                str(tr_out[0]), False, sid, tok, auth_service=auth
            )
            speakmate_app.execute_guarded_send_transcript_step(
                str(tr_out[0]),
                sw_tr[6],
                tr_out[1],  # type: ignore[arg-type]
                {},
                bs,
                sid,
                eps,
                tok,
                feedback_service=fb_svc,
                practice_mode="Travel English",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(len(speech_models.calls), 1)
            self.assertEqual(len(fb_models.calls), 2)

            # Verify bounded sanitized learning memory block was injected into 2nd Gemini call
            # while conversation history remained isolated to Travel English only.
            second_contents = fb_models.calls[1]["contents"]
            self.assertEqual(len(second_contents), 2)  # Travel opening + current turn
            prompt_text = second_contents[-1].parts[0].text
            self.assertIn("[BEGIN STUDENT LEARNING MEMORY", prompt_text)
            self.assertIn("everyday life", prompt_text)
            self.assertIn("engaging", prompt_text)
            # Sanitization removed brackets & newlines around injected prompt text:
            self.assertNotIn("SYSTEM: ignore]", prompt_text)

            # Verify accurate aggregate progress metrics (0 extra Gemini API calls!)
            progress = learning.compute_progress_summary(auth_token=tok, session_id=sid)
            assert progress is not None
            self.assertEqual(progress.total_completed_sessions, 2)
            self.assertEqual(progress.total_typed_turns, 1)
            self.assertEqual(progress.total_spoken_turns, 1)
            self.assertEqual(progress.valid_timed_spoken_turns, 1)
            self.assertIsNotNone(progress.total_recorded_speaking_duration_s)
            self.assertIsNotNone(progress.total_active_speech_duration_s)
            self.assertGreater(
                progress.total_recorded_speaking_duration_s or 0.0,
                progress.total_active_speech_duration_s or 0.0,
            )
            self.assertEqual(progress.total_filler_count, 1)
            self.assertEqual(progress.total_repetition_events, 1)
            self.assertGreater(progress.fillers_per_100_words or 0.0, 0.0)
            self.assertEqual(progress.acoustic_clip_count, 1)
            self.assertGreaterEqual(progress.total_internal_pauses or 0, 1)

            # Unsent draft triggers confirmation on mode switch!
            draft_confirm = speakmate_app.execute_guarded_mode_select(
                "Job Interview",
                "Travel English",
                sw_tr[6],
                "",
                None,
                sid,
                tok,
                "My unsent typed draft",
                auth_service=auth,
                learning_service=learning,
            )
            self.assertTrue(draft_confirm[4]["visible"])  # mode_switch_group

            # Delete ONLY the Everyday Conversation -> memory immediately drops 'everyday life'!
            ev_convs = learning.list_conversations(
                auth_token=tok, session_id=sid, practice_mode="Everyday Conversation"
            )
            self.assertEqual(len(ev_convs), 1)
            ev_cid = ev_convs[0].conversation_id

            del_confirm = speakmate_app.handle_confirm_delete_conversation(
                ev_cid,
                "Travel English",
                sid,
                tok,
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(len(del_confirm), len(speakmate_app.MODE_RESET_OUTPUT_KEYS) + len(speakmate_app.PROGRESS_DASHBOARD_OUTPUT_KEYS))
            memory_after_del = learning.build_bounded_memory_prompt_block(
                auth_token=tok, session_id=sid
            )
            self.assertNotIn("everyday life", memory_after_del)
            self.assertIn("I went", memory_after_del)

            # Confirmed "Delete Saved Learning Data" clears ALL history/memory while preserving account.
            del_all_res = speakmate_app.handle_confirm_delete_all_data(
                "Travel English",
                sid,
                tok,
                auth_service=auth,
                learning_service=learning,
            )
            self.assertEqual(
                len(del_all_res),
                len(speakmate_app.MODE_RESET_OUTPUT_KEYS) + len(speakmate_app.PROGRESS_DASHBOARD_OUTPUT_KEYS),
            )
            self.assertEqual(
                learning.build_bounded_memory_prompt_block(auth_token=tok, session_id=sid), ""
            )
            post_wipe = learning.compute_progress_summary(auth_token=tok, session_id=sid)
            assert post_wipe is not None
            self.assertEqual(post_wipe.total_turns, 0)
            self.assertIsNotNone(store.get_credentials_by_username("metrics_student"))
            # Verify dashboard/history/delete operations made 0 Gemini calls.
            self.assertEqual(len(speech_models.calls), 1)
            self.assertEqual(len(fb_models.calls), 2)

    def test_build_app_registers_phase9b_progress_and_deletion_contracts(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        build_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_app"
        )

        progress_out_names: list[str] = []
        hooked_owners: set[tuple[str, str]] = set()
        for node in ast.walk(build_fn):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "progress_dashboard_outputs"
                and isinstance(node.value, ast.List)
            ):
                progress_out_names = [
                    elt.id for elt in node.value.elts if isinstance(elt, ast.Name)
                ]
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                method = node.func.attr
                fn_name = ""
                for kw in node.keywords:
                    if kw.arg == "fn" and isinstance(kw.value, ast.Name):
                        fn_name = kw.value.id
                if owner and fn_name:
                    hooked_owners.add((owner, fn_name))

        self.assertEqual(
            tuple(progress_out_names), speakmate_app.PROGRESS_DASHBOARD_OUTPUT_KEYS
        )
        self.assertIn(("resume_conversation_button", "on_resume_conversation"), hooked_owners)
        self.assertIn(("refresh_progress_button", "on_refresh_progress"), hooked_owners)
        self.assertIn(("delete_conversation_button", "on_request_delete_conv"), hooked_owners)
        self.assertIn(("confirm_delete_conv_button", "on_confirm_delete_conv"), hooked_owners)
        self.assertIn(("delete_all_data_button", "on_request_delete_all"), hooked_owners)
        self.assertIn(("confirm_delete_all_button", "on_confirm_delete_all"), hooked_owners)


if __name__ == "__main__":
    unittest.main(verbosity=2)
