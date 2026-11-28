"""Deterministic unit and integration tests for Phase 9A accounts, guest mode, and DB foundation."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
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
from config import Settings, resolve_database_path  # noqa: E402
from data.database import (  # noqa: E402
    DuplicateUsernameError,
    SQLiteUserStore,
    UserProfile,
)
from services.auth_service import (  # noqa: E402
    SCRYPT_DKLEN,
    SCRYPT_N,
    SCRYPT_P,
    SCRYPT_R,
    AuthService,
    AuthValidationError,
    AuthorizationError,
    DuplicateAccountError,
    InvalidCredentialsError,
    LoginThrottledError,
    LoginThrottler,
    hash_password,
    verify_password,
)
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
        "grammar_corrections": [],
        "corrected_sentence": "I practiced English today.",
        "vocabulary_suggestions": [],
        "fluency_tips": ["Keep speaking clearly."],
        "personalized_exercise": "Practice daily greetings.",
        "encouragement": "Good effort!",
    }


class TestDatabaseFoundation(unittest.TestCase):
    def test_database_initialization_and_configurable_env_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_db = Path(tmp) / "nested" / "test_students.db"
            with patch.dict(os.environ, {"SPEAKMATE_DB_PATH": str(custom_db)}, clear=False):
                resolved = resolve_database_path()
                self.assertEqual(Path(resolved), custom_db)
                store = SQLiteUserStore()
                self.assertTrue(custom_db.exists())
                # Idempotent second initialization must succeed cleanly.
                store.initialize()

                with contextlib.closing(sqlite3.connect(custom_db)) as conn:
                    cols = [
                        row[1]
                        for row in conn.execute("PRAGMA table_info(users)").fetchall()
                    ]
                self.assertEqual(
                    cols,
                    [
                        "user_id",
                        "username",
                        "username_normalized",
                        "display_name",
                        "password_hash",
                        "password_salt",
                        "hash_params",
                        "created_at",
                    ],
                )

    def test_parameterized_queries_resist_sql_injection_strings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "sqli.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            sid = speakmate_app._new_session_id()

            sess = auth.register_account(
                username="siva_01",
                display_name="Siva R",
                password="SafePassword123",
                confirm_password="SafePassword123",
                session_id=sid,
            )
            self.assertTrue(sess.is_authenticated)

            # SQLi payload in login must be safely treated as literal username and fail.
            with self.assertRaises(InvalidCredentialsError):
                auth.login(
                    username="siva_01' OR '1'='1",
                    password="wrongpassword",
                    session_id=sid,
                )
            # Users table remains intact.
            self.assertIsNotNone(store.get_profile_by_user_id(sess.user_id or ""))


class TestAuthSecurityAndThrottling(unittest.TestCase):
    def test_scrypt_hashing_random_salt_and_constant_time_verification(self) -> None:
        h1, s1, p1 = hash_password("StrongPass99!")
        h2, s2, p2 = hash_password("StrongPass99!")
        self.assertNotEqual(s1, s2)
        self.assertNotEqual(h1, h2)
        self.assertIn(f"n={SCRYPT_N}", p1)
        self.assertIn(f"r={SCRYPT_R}", p1)
        self.assertIn(f"p={SCRYPT_P}", p1)
        self.assertIn(f"dklen={SCRYPT_DKLEN}", p1)
        self.assertEqual(p1, p2)
        self.assertTrue(verify_password("StrongPass99!", h1, s1, p1))
        self.assertFalse(verify_password("WrongPass99!", h1, s1, p1))
        self.assertFalse(verify_password("StrongPass99!", h1, s1, "invalid:params"))

    def test_registration_duplicate_username_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "accounts.db")
            auth = AuthService(user_store=store)
            sid = speakmate_app._new_session_id()

            # Password confirmation mismatch rejected.
            with self.assertRaises(AuthValidationError):
                auth.register_account(
                    username="akhilesh",
                    display_name="Sai Akhilesh",
                    password="Password123!",
                    confirm_password="Different123!",
                    session_id=sid,
                )

            # Successful account creation stores hash & salt (never plaintext).
            sess = auth.register_account(
                username="Akhilesh",
                display_name="Sai Akhilesh",
                password="Password123!",
                confirm_password="Password123!",
                session_id=sid,
            )
            self.assertTrue(sess.is_authenticated)
            self.assertIsNotNone(sess.user_id)
            self.assertNotIn("Password123!", repr(sess))

            cred_row = store.get_credentials_by_username("akhilesh")
            self.assertIsNotNone(cred_row)
            assert cred_row is not None
            self.assertNotEqual(cred_row.password_hash, "Password123!")
            self.assertNotIn("Password123!", cred_row.password_hash)
            self.assertNotIn("Password123!", repr(cred_row))
            self.assertTrue(cred_row.password_salt)
            self.assertTrue(cred_row.created_at)

            # Public profile omits password hash and salt.
            profile = store.get_profile_by_user_id(cred_row.user_id)
            self.assertIsInstance(profile, UserProfile)
            self.assertFalse(hasattr(profile, "password_hash"))
            self.assertFalse(hasattr(profile, "password_salt"))

            # Duplicate username rejected case-insensitively at both service & DB levels.
            with self.assertRaises(DuplicateAccountError):
                auth.register_account(
                    username="akhilesh",
                    display_name="Duplicate",
                    password="AnotherPassword1!",
                    confirm_password="AnotherPassword1!",
                    session_id=sid,
                )
            with self.assertRaises(DuplicateUsernameError):
                store.create_user(
                    user_id="id-2",
                    username="AKHILESH",
                    username_normalized="akhilesh",
                    display_name="Dup",
                    password_hash="abc",
                    password_salt="def",
                    hash_params="scrypt:n=16384:r=8:p=1:dklen=64",
                    created_at="2026-11-28T00:00:00Z",
                )

    def test_login_incorrect_password_and_throttling(self) -> None:
        clock = [100.0]

        def fake_now() -> float:
            return clock[0]

        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "throttle.db")
            throttler = LoginThrottler(
                max_attempts=3,
                window_seconds=300.0,
                lockout_seconds=30.0,
                time_fn=fake_now,
            )
            auth = AuthService(user_store=store, throttler=throttler, time_fn=fake_now)
            sid = speakmate_app._new_session_id()
            auth.register_account(
                username="vishal",
                display_name="Vishal",
                password="ValidPassword88",
                confirm_password="ValidPassword88",
                session_id=sid,
            )

            for _ in range(3):
                with self.assertRaises(InvalidCredentialsError):
                    auth.login(username="vishal", password="WrongPassword!", session_id=sid)

            # 4th attempt is throttled even with the right password until lockout expires.
            with self.assertRaises(LoginThrottledError):
                auth.login(username="vishal", password="ValidPassword88", session_id=sid)

            clock[0] += 35.0
            sess = auth.login(
                username="VISHAL", password="ValidPassword88", session_id=sid
            )
            self.assertEqual(sess.display_name, "Vishal")

    def test_user_isolation_and_unauthorized_access_prevention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "iso.db")
            auth = AuthService(user_store=store)
            sid1 = speakmate_app._new_session_id()
            sid2 = speakmate_app._new_session_id()

            sess_a = auth.register_account(
                username="student_a",
                display_name="Student A",
                password="PasswordAAA1",
                confirm_password="PasswordAAA1",
                session_id=sid1,
            )
            sess_b = auth.register_account(
                username="student_b",
                display_name="Student B",
                password="PasswordBBB2",
                confirm_password="PasswordBBB2",
                session_id=sid2,
            )
            guest_sess = auth.start_guest_session(speakmate_app._new_session_id())

            # Authorized own-profile access works.
            profile_a = auth.authorize_user_access(
                sess_a.token, sess_a.user_id, session_id=sid1
            )
            self.assertEqual(profile_a.username, "student_a")

            # Student A cannot access Student B's ID even with a valid token.
            with self.assertRaises(AuthorizationError):
                auth.authorize_user_access(sess_a.token, sess_b.user_id, session_id=sid1)

            # Reusing Student A's token inside another Gradio session_id fails.
            with self.assertRaises(AuthorizationError):
                auth.authorize_user_access(sess_a.token, sess_a.user_id, session_id=sid2)

            # Guest & unauthenticated/forged tokens cannot access account data.
            with self.assertRaises(AuthorizationError):
                auth.authorize_user_access(
                    guest_sess.token, sess_a.user_id, session_id=guest_sess.session_id
                )
            with self.assertRaises(AuthorizationError):
                auth.authorize_user_access("forged-token", sess_a.user_id, session_id=sid1)
            with self.assertRaises(AuthorizationError):
                auth.authorize_user_access(None, sess_a.user_id, session_id=sid1)


class TestPhase9AUIFlowsAndContracts(unittest.TestCase):
    def _auth_env(self, tmp: str):
        store = SQLiteUserStore(db_path=Path(tmp) / "ui_flow.db")
        auth = AuthService(user_store=store)
        return store, auth

    def _map_auth(self, result: tuple) -> dict[str, object]:
        self.assertEqual(len(result), len(speakmate_app.AUTH_TRANSITION_OUTPUT_KEYS))
        return dict(zip(speakmate_app.AUTH_TRANSITION_OUTPUT_KEYS, result, strict=True))

    def test_login_register_guest_logout_clears_state_and_passwords(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store, auth = self._auth_env(tmp)
            sid = speakmate_app._new_session_id()

            # 1) Registration clears password fields and enters workspace cleanly.
            reg_res = self._map_auth(
                speakmate_app.handle_register_account(
                    "jayprakash",
                    "Jay <Prakash>",
                    "MySecretPass1",
                    "MySecretPass1",
                    sid,
                    auth_service=auth,
                )
            )
            token1 = reg_res["auth_token_state"]
            self.assertTrue(isinstance(token1, str) and len(token1) >= 20)
            self.assertFalse(reg_res["auth_welcome_group"]["visible"])
            self.assertTrue(reg_res["practice_workspace_group"]["visible"])
            self.assertIn("Jay &lt;Prakash&gt;", str(reg_res["account_banner_md"]))
            self.assertEqual(reg_res["reg_password_input"], "")
            self.assertEqual(reg_res["reg_confirm_password_input"], "")
            self.assertEqual(reg_res["login_password_input"], "")

            # 2) Failed login keeps auth screen, preserves nothing sensitive, clears password inputs.
            bad_login = self._map_auth(
                speakmate_app.handle_login_account(
                    "jayprakash", "WrongPass99", sid, auth_service=auth
                )
            )
            self.assertEqual(bad_login["auth_token_state"], gr.skip())
            self.assertTrue(bad_login["auth_error_banner"]["visible"])
            self.assertEqual(bad_login["login_password_input"], "")
            self.assertEqual(bad_login["reg_password_input"], "")
            self.assertEqual(bad_login["reg_confirm_password_input"], "")

            # 3) Logout revokes server token, bumps epoch, clears all panels & TTS payload.
            logout_res = self._map_auth(
                speakmate_app.handle_logout_session(str(token1), sid, auth_service=auth)
            )
            self.assertEqual(logout_res["auth_token_state"], "")
            self.assertTrue(logout_res["auth_welcome_group"]["visible"])
            self.assertFalse(logout_res["practice_workspace_group"]["visible"])
            self.assertEqual(logout_res["account_banner_md"], "")
            self.assertEqual(logout_res["feedback_state"], {})
            self.assertEqual(logout_res["speech_metadata_state"], {})
            self.assertIsNone(logout_res["audio_input"])
            self.assertEqual(logout_res["transcript_input"], "")
            self.assertEqual(logout_res["grammar_feedback_md"], speakmate_app.EMPTY_GRAMMAR_MD)
            tts_after_logout = speech_playback.parse_tts_payload(
                str(logout_res["tts_payload_box"])
            )
            self.assertFalse(tts_after_logout["should_play"])
            self.assertEqual(tts_after_logout["text"], "")
            self.assertGreater(tts_after_logout["epoch"], 0)
            self.assertIsNone(auth.get_active_session(str(token1), sid))

            # 4) Guest session uses zero DB rows and cannot contaminate subsequent login.
            guest_res = self._map_auth(
                speakmate_app.handle_continue_as_guest(sid, auth_service=auth)
            )
            guest_token = str(guest_res["auth_token_state"])
            self.assertIn("Guest Mode", str(guest_res["account_banner_md"]))
            self.assertIsNotNone(auth.get_active_session(guest_token, sid))
            self.assertIsNone(store.get_credentials_by_username("guest"))

            # Switching directly or after logout into real account resets history cleanly.
            login_res = self._map_auth(
                speakmate_app.handle_login_account(
                    "jayprakash",
                    "MySecretPass1",
                    sid,
                    prior_auth_token=guest_token,
                    auth_service=auth,
                )
            )
            self.assertIsNone(auth.get_active_session(guest_token, sid))
            self.assertEqual(len(login_res["session_history"]), 1)
            self.assertEqual(login_res["session_history"][0]["role"], "assistant")
            self.assertIn("Jay Prakash", login_res["session_history"][0]["content"])
            self.assertIn("Everyday Conversation", login_res["session_history"][0]["content"])

    def test_unauthenticated_and_post_logout_stale_requests_blocked_with_zero_api_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, auth = self._auth_env(tmp)
            speech_models = _FakeModels(responses=[{"transcript": "Hello there."}])
            fb_models = _FakeModels(responses=[_fb_json("Welcome to SpeakMate AI!")])
            speech_svc = GeminiSpeechService(
                settings=_dummy_settings(), client=_FakeClient(speech_models)
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )
            sid = speakmate_app._new_session_id()

            # Unauthenticated / forged / None tokens make ZERO Gemini calls.
            for bad_tok in ("", None, "forged-token"):
                b_txt = speakmate_app.begin_guarded_text_action(
                    "Hello", False, sid, bad_tok, auth_service=auth
                )
                self.assertFalse(b_txt[0])
                self.assertTrue(b_txt[3]["visible"])

                out_txt = speakmate_app.execute_guarded_text_step(
                    "Hello",
                    [],
                    {},
                    True,
                    sid,
                    speakmate_app._get_session_epoch(sid),
                    bad_tok,
                    feedback_service=fb_svc,
                    auth_service=auth,
                )
                self.assertEqual(len(out_txt), len(speakmate_app.SEND_TEXT_OUTPUT_KEYS))
                self.assertTrue(out_txt[11]["visible"])
                self.assertEqual(out_txt[-1], gr.skip())

                out_tr = speakmate_app.execute_guarded_transcribe_step(
                    "dummy.wav",
                    True,
                    sid,
                    speakmate_app._get_session_epoch(sid),
                    bad_tok,
                    speech_service=speech_svc,
                    auth_service=auth,
                )
                self.assertEqual(len(out_tr), len(speakmate_app.TRANSCRIBE_OUTPUT_KEYS))
                self.assertTrue(out_tr[2]["visible"])

            self.assertEqual(len(speech_models.calls), 0)
            self.assertEqual(len(fb_models.calls), 0)

            # In-flight request captured before logout is discarded cleanly after logout.
            guest = speakmate_app.handle_continue_as_guest(sid, auth_service=auth)
            guest_tok = str(guest[0])
            busy, stale_ep, *_ = speakmate_app.begin_guarded_text_action(
                "I went home.", False, sid, guest_tok, auth_service=auth
            )
            self.assertTrue(busy)
            speakmate_app.handle_logout_session(guest_tok, sid, auth_service=auth)

            stale_reply = speakmate_app.execute_guarded_text_step(
                "I went home.",
                get_opening_history(DEFAULT_PRACTICE_MODE),
                {},
                busy,
                sid,
                stale_ep,
                guest_tok,
                feedback_service=fb_svc,
                auth_service=auth,
            )
            self.assertEqual(
                stale_reply,
                tuple(gr.skip() for _ in range(len(speakmate_app.SEND_TEXT_OUTPUT_KEYS))),
            )
            self.assertEqual(len(fb_models.calls), 0)

    def test_guest_and_authenticated_practice_preserve_exact_api_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, auth = self._auth_env(tmp)
            speech_models = _FakeModels(
                responses=[
                    {
                        "transcript": "I enjoy learning English.",
                        "pronunciation_observations": ["Clear articulation."],
                        "difficult_words_or_sounds": [],
                        "stress_and_rhythm_tips": [],
                        "pronunciation_exercise": None,
                        "observations_available": True,
                    }
                ]
            )
            fb_models = _FakeModels(
                responses=[
                    _fb_json("Awesome! Why do you enjoy learning English?"),
                    _fb_json("Nice goal for interviews!"),
                ]
            )
            speech_svc = GeminiSpeechService(
                settings=_dummy_settings(), client=_FakeClient(speech_models)
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )
            sid = speakmate_app._new_session_id()

            # Register (0 API calls) -> typed turn (1 API call).
            reg = self._map_auth(
                speakmate_app.handle_register_account(
                    "siva_rk",
                    "Siva",
                    "StrongPass123",
                    "StrongPass123",
                    sid,
                    auth_service=auth,
                )
            )
            self.assertEqual(len(speech_models.calls), 0)
            self.assertEqual(len(fb_models.calls), 0)
            tok = str(reg["auth_token_state"])

            b1, ep1, *_ = speakmate_app.begin_guarded_text_action(
                "Hello tutor!", False, sid, tok, auth_service=auth
            )
            t_res = speakmate_app.execute_guarded_text_step(
                "Hello tutor!",
                reg["session_history"],  # type: ignore[arg-type]
                {},
                b1,
                sid,
                ep1,
                tok,
                feedback_service=fb_svc,
                practice_mode="Everyday Conversation",
                auth_service=auth,
            )
            self.assertEqual(len(fb_models.calls), 1)
            self.assertEqual(len(speech_models.calls), 0)
            tts1 = speech_playback.parse_tts_payload(str(t_res[-1]))
            self.assertTrue(tts1["should_play"])

            # Guest mode spoken turn: 1 speech + 1 feedback = 2 new API calls.
            sid_guest = speakmate_app._new_session_id()
            guest = self._map_auth(
                speakmate_app.handle_continue_as_guest(sid_guest, auth_service=auth)
            )
            gtok = str(guest["auth_token_state"])
            with tempfile.TemporaryDirectory() as audio_tmp:
                wav = _wav_file(Path(audio_tmp) / "guest.wav")
                bt, ept, *_ = speakmate_app.begin_guarded_transcription(
                    str(wav), False, sid_guest, gtok, auth_service=auth
                )
                tr_out = speakmate_app.execute_guarded_transcribe_step(
                    str(wav),
                    bt,
                    sid_guest,
                    ept,
                    gtok,
                    speech_service=speech_svc,
                    auth_service=auth,
                )
            self.assertEqual(len(speech_models.calls), 1)

            bs, eps, *_ = speakmate_app.begin_guarded_text_action(
                str(tr_out[0]), False, sid_guest, gtok, auth_service=auth
            )
            sp_out = speakmate_app.execute_guarded_send_transcript_step(
                str(tr_out[0]),
                guest["session_history"],  # type: ignore[arg-type]
                tr_out[1],  # type: ignore[arg-type]
                {},
                bs,
                sid_guest,
                eps,
                gtok,
                feedback_service=fb_svc,
                practice_mode="Job Interview",
                auth_service=auth,
            )
            self.assertEqual(len(speech_models.calls), 1)
            self.assertEqual(len(fb_models.calls), 2)
            tts2 = speech_playback.parse_tts_payload(str(sp_out[-1]))
            self.assertEqual(tts2["text"], "Nice goal for interviews!")

    def test_build_app_registers_phase9a_auth_events_and_outputs(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        build_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_app"
        )

        auth_out_names: list[str] = []
        auth_events: list[tuple[str, str, str, str]] = []
        for node in ast.walk(build_fn):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "auth_transition_outputs"
                and isinstance(node.value, ast.List)
            ):
                for elt in node.value.elts:
                    if isinstance(elt, ast.Name):
                        auth_out_names.append(elt.id)
                    elif (
                        isinstance(elt, ast.Starred)
                        and isinstance(elt.value, ast.Name)
                        and elt.value.id == "mode_reset_outputs"
                    ):
                        auth_out_names.extend(speakmate_app.MODE_RESET_OUTPUT_KEYS)

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                method = node.func.attr
                fn_name = ""
                out_name = ""
                for kw in node.keywords:
                    if kw.arg == "fn" and isinstance(kw.value, ast.Name):
                        fn_name = kw.value.id
                    elif kw.arg == "outputs" and isinstance(kw.value, ast.Name):
                        out_name = kw.value.id
                if owner in {
                    "login_button",
                    "login_password_input",
                    "register_button",
                    "reg_confirm_password_input",
                    "guest_button",
                    "logout_button",
                }:
                    auth_events.append((owner, method, fn_name, out_name))

        self.assertEqual(tuple(auth_out_names), speakmate_app.AUTH_TRANSITION_OUTPUT_KEYS)
        self.assertEqual(len(auth_out_names), 39)
        expected = {
            ("login_button", "click", "on_login", "auth_transition_outputs"),
            ("login_password_input", "submit", "on_login", "auth_transition_outputs"),
            ("register_button", "click", "on_register", "auth_transition_outputs"),
            ("reg_confirm_password_input", "submit", "on_register", "auth_transition_outputs"),
            ("guest_button", "click", "on_guest_access", "auth_transition_outputs"),
            ("logout_button", "click", "on_logout", "auth_transition_outputs"),
        }
        self.assertTrue(expected.issubset(set(auth_events)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
