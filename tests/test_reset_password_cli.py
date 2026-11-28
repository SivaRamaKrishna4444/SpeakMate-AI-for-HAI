"""Focused tests for the local developer password-reset CLI (scripts/reset_password.py)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.database import SQLiteUserStore  # noqa: E402
from scripts.reset_password import run_reset_cli  # noqa: E402
from services.auth_service import AuthService  # noqa: E402
from services.feedback_service import (  # noqa: E402
    StructuredTutorResponse,
    TurnFeedbackResult,
)
from services.learning_service import LearningService  # noqa: E402
from services.personal_memory_service import PersonalMemoryService  # noqa: E402
from utils.text_analysis import analyze_typed_message  # noqa: E402


class TestResetPasswordCLI(unittest.TestCase):
    def _seed_temp_db(self, tmp_dir: Path) -> tuple[Path, AuthService, SQLiteUserStore, dict[str, str]]:
        db_path = tmp_dir / "reset_cli_test.db"
        store = SQLiteUserStore(db_path=db_path)
        auth = AuthService(user_store=store)
        pm = PersonalMemoryService(user_store=store, auth_service=auth)
        ls = LearningService(learning_store=store, auth_service=auth, personal_memory_service=pm)

        s1 = auth.register_account(
            username="first_test1",
            display_name="First Tester",
            password="OldPass123!",
            confirm_password="OldPass123!",
            session_id="sid1",
        )
        s2 = auth.register_account(
            username="second_user",
            display_name="Second Tester",
            password="OtherPass123!",
            confirm_password="OtherPass123!",
            session_id="sid2",
        )
        # Seed memory and conversation/progress for first_test1
        pm.add_or_update_manual_memory(
            s1.token,
            s1.session_id,
            category="preferred_name",
            fact_text="Stark",
            approve=True,
        )
        turn_res = TurnFeedbackResult(
            structured=StructuredTutorResponse(
                conversation_reply="That is great!",
                corrected_sentence="I enjoy practicing English.",
                encouragement="Good job!",
            ),
            speech_analysis=analyze_typed_message("I enjoy practicing English."),
            assessed_text="I enjoy practicing English.",
            input_mode="typed",
            original_transcript=None,
            model_used="mock",
            attempts_made=1,
        )
        ls.save_completed_turn(
            auth_token=s1.token,
            session_id=s1.session_id,
            conversation_id=None,
            client_turn_id="turn-1",
            practice_mode="Everyday Conversation",
            turn_result=turn_res,
            opening_message="Hello!",
        )
        return db_path, auth, store, {
            "u1_id": s1.user_id or "",
            "u1_token": s1.token,
            "u2_token": s2.token,
        }

    def test_list_accounts_hides_sensitive_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path, _auth, store, ids = self._seed_temp_db(Path(tmp))
            creds = store.get_credentials_by_user_id(ids["u1_id"])
            assert creds is not None
            out: list[str] = []
            err: list[str] = []
            rc = run_reset_cli(
                ["--db", str(db_path), "--list"],
                out_fn=out.append,
                err_fn=err.append,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(err, [])
            joined = "\n".join(out)
            self.assertIn("first_test1", joined)
            self.assertIn("First Tester", joined)
            self.assertIn("second_user", joined)
            self.assertNotIn(creds.password_hash, joined)
            self.assertNotIn(creds.password_salt, joined)
            self.assertNotIn(ids["u1_token"], joined)
            self.assertNotIn("OldPass123!", joined)

    def test_cancel_validation_and_unknown_username_make_no_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path, auth, _store, _ids = self._seed_temp_db(Path(tmp))

            # Unknown username
            err: list[str] = []
            rc_unknown = run_reset_cli(
                ["--db", str(db_path), "--username", "nobody_here"],
                out_fn=lambda _m: None,
                err_fn=err.append,
            )
            self.assertEqual(rc_unknown, 1)
            self.assertTrue(any("not found" in m.lower() for m in err))

            # Mismatched passwords
            err.clear()
            pw_iter = iter(["NewPass123!", "Mismatch123!"])
            rc_mismatch = run_reset_cli(
                ["--db", str(db_path), "--username", "first_test1"],
                getpass_fn=lambda _p: next(pw_iter),
                out_fn=lambda _m: None,
                err_fn=err.append,
            )
            self.assertEqual(rc_mismatch, 1)
            self.assertTrue(any("match" in m.lower() for m in err))

            # Cancelled confirmation
            out: list[str] = []
            pw_iter2 = iter(["NewPass123!", "NewPass123!"])
            rc_cancel = run_reset_cli(
                ["--db", str(db_path), "--username", "first_test1"],
                input_fn=lambda _p: "NO",
                getpass_fn=lambda _p: next(pw_iter2),
                out_fn=out.append,
                err_fn=lambda _m: None,
            )
            self.assertEqual(rc_cancel, 1)
            self.assertTrue(any("cancelled" in m.lower() for m in out))

            # Original password still works
            login = auth.login(username="first_test1", password="OldPass123!", session_id="sid-check")
            self.assertTrue(login.is_authenticated)

    def test_confirmed_reset_updates_scrypt_revokes_sessions_and_preserves_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path, auth, store, ids = self._seed_temp_db(Path(tmp))
            old_creds = store.get_credentials_by_user_id(ids["u1_id"])
            assert old_creds is not None

            prompts = iter(["first_test1", "RESET"])
            secrets_in = iter(["FreshPass456!", "FreshPass456!"])
            out: list[str] = []
            err: list[str] = []

            rc = run_reset_cli(
                ["--db", str(db_path)],
                input_fn=lambda _p: next(prompts),
                getpass_fn=lambda _p: next(secrets_in),
                out_fn=out.append,
                err_fn=err.append,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(err, [])

            new_creds = store.get_credentials_by_user_id(ids["u1_id"])
            assert new_creds is not None
            self.assertNotEqual(new_creds.password_hash, old_creds.password_hash)
            self.assertNotEqual(new_creds.password_salt, old_creds.password_salt)
            self.assertTrue(new_creds.hash_params.startswith("scrypt:"))

            # Never leak secrets in CLI output
            joined = "\n".join(out)
            self.assertNotIn("FreshPass456!", joined)
            self.assertNotIn(new_creds.password_hash, joined)
            self.assertNotIn(new_creds.password_salt, joined)
            self.assertNotIn(ids["u1_token"], joined)

            # Old persistent session revoked; second user's session remains active
            auth2 = AuthService(user_store=store)
            self.assertIsNone(auth2.resolve_cookie_session(ids["u1_token"]))
            self.assertIsNotNone(auth2.resolve_cookie_session(ids["u2_token"]))

            # New password logs in; user_id, username, display_name, memory, conversation, progress preserved
            relogin = auth2.login(username="first_test1", password="FreshPass456!", session_id="sid-relogin")
            self.assertEqual(relogin.user_id, ids["u1_id"])
            self.assertEqual(relogin.username, "first_test1")
            self.assertEqual(relogin.display_name, "First Tester")

            pm2 = PersonalMemoryService(user_store=store, auth_service=auth2)
            ls2 = LearningService(learning_store=store, auth_service=auth2, personal_memory_service=pm2)
            mems = pm2.list_memories(relogin.token, relogin.session_id)
            self.assertTrue(any(m.category == "preferred_name" and m.fact_text == "Stark" for m in mems))
            convs = ls2.list_conversations(auth_token=relogin.token, session_id=relogin.session_id)
            self.assertEqual(len(convs), 1)
            prog = ls2.compute_progress_summary(auth_token=relogin.token, session_id=relogin.session_id)
            self.assertEqual(prog.total_turns, 1)


if __name__ == "__main__":
    unittest.main()
