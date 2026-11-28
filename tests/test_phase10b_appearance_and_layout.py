"""Phase 10B tests: Professional UI, responsive layout, and local Appearance Settings."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from data.database import SQLiteUserStore  # noqa: E402
from services.auth_service import AuthService  # noqa: E402
from services.feedback_service import StructuredTutorResponse, TurnFeedbackResult  # noqa: E402
from services.learning_service import (  # noqa: E402
    LearningService,
    ProgressSummary,
    render_progress_summary_markdown,
)
from services.personal_memory_service import PersonalMemoryService  # noqa: E402
from utils.appearance import (  # noqa: E402
    ACCENT_CHOICES,
    ACCENT_PRESETS,
    APPEARANCE_STORAGE_KEY,
    APPLY_APPEARANCE_JS,
    CLEAR_AUTH_COOKIE_JS,
    DEFAULT_ACCENT,
    DEFAULT_FONT,
    DEFAULT_TEXT_SIZE_PX,
    DEFAULT_THEME,
    FONT_CHOICES,
    FONT_PRESETS,
    INIT_APPEARANCE_JS,
    MAX_TEXT_SIZE_PX,
    MIN_TEXT_SIZE_PX,
    RESET_APPEARANCE_JS,
    SET_AUTH_COOKIE_JS,
    SPEAKMATE_CSS,
    THEME_CHOICES,
    build_appearance_config_json,
    resolve_appearance_defaults,
)
from utils.text_analysis import SpeechAnalysisResult  # noqa: E402


class TestAppearanceModule(unittest.TestCase):
    def test_presets_counts_and_zero_external_downloads(self) -> None:
        self.assertEqual(THEME_CHOICES, ("Light", "Dark", "Soft", "System"))
        self.assertEqual(len(ACCENT_CHOICES), 6)
        self.assertEqual(len(FONT_CHOICES), 4)
        self.assertEqual(DEFAULT_THEME, "Light")
        self.assertEqual(DEFAULT_ACCENT, "Ocean Blue")
        self.assertEqual(DEFAULT_FONT, "Clean Sans")
        self.assertEqual(DEFAULT_TEXT_SIZE_PX, 16)
        self.assertEqual(MIN_TEXT_SIZE_PX, 14)
        self.assertEqual(MAX_TEXT_SIZE_PX, 20)

        for accent_vals in ACCENT_PRESETS.values():
            self.assertEqual(len(accent_vals), 3)
            self.assertTrue(accent_vals[0].startswith("#"))

        for font_stack in FONT_PRESETS.values():
            self.assertNotIn("http://", font_stack.lower())
            self.assertNotIn("https://", font_stack.lower())

        css_low = SPEAKMATE_CSS.lower()
        self.assertNotIn("http://", css_low)
        self.assertNotIn("https://", css_low)
        self.assertNotIn("@import", css_low)

    def test_config_json_and_defaults_helper(self) -> None:
        parsed = json.loads(build_appearance_config_json())
        self.assertEqual(parsed["storageKey"], APPEARANCE_STORAGE_KEY)
        self.assertEqual(parsed["defaults"]["theme"], "Light")
        self.assertEqual(parsed["defaults"]["accent"], "Ocean Blue")
        self.assertEqual(parsed["defaults"]["font"], "Clean Sans")
        self.assertEqual(parsed["defaults"]["textSize"], 16)
        self.assertEqual(len(parsed["accents"]), 6)
        self.assertEqual(len(parsed["fonts"]), 4)

        defaults = resolve_appearance_defaults()
        self.assertEqual(defaults[:4], ("Light", "Ocean Blue", "Clean Sans", 16))
        self.assertIn("Light theme", defaults[4])

    def test_css_responsive_rules_and_js_localstorage(self) -> None:
        self.assertIn("@media (max-width: 960px)", SPEAKMATE_CSS)
        self.assertIn("#speakmate-sidebar", SPEAKMATE_CSS)
        self.assertIn("#speakmate-main-chat", SPEAKMATE_CSS)
        self.assertIn("#speakmate-feedback-panel", SPEAKMATE_CSS)
        self.assertIn("#speakmate-auth-shell", SPEAKMATE_CSS)
        self.assertIn('[data-sm-theme="dark"]', SPEAKMATE_CSS)
        self.assertIn('[data-sm-theme="soft"]', SPEAKMATE_CSS)

        self.assertIn("localStorage.getItem", INIT_APPEARANCE_JS)
        self.assertIn("localStorage.setItem", APPLY_APPEARANCE_JS)
        self.assertIn("localStorage.removeItem", RESET_APPEARANCE_JS)

        # Global Gradio theme tokens & dark-mode dropdown/table/bubble contrast
        for token in (
            "--body-background-fill",
            "--input-background-fill",
            "--body-text-color",
            "--color-accent",
            "--button-primary-background-fill",
            "ul.options",
            ".chatbot .message.user",
            ".chatbot .message.bot",
            "thead th",
            ".sm-kpi-grid",
            ".sm-chart-card",
            ".sm-feedback-card",
            "#speakmate-history-list",
        ):
            self.assertIn(token, SPEAKMATE_CSS)

        # localStorage must never store credentials or session tokens
        for js_blob in (INIT_APPEARANCE_JS, APPLY_APPEARANCE_JS, RESET_APPEARANCE_JS):
            self.assertNotIn("speakmate_session", js_blob)
            self.assertNotIn("auth_token", js_blob)
            self.assertNotIn("password", js_blob)


class TestAppPhase10BLayoutAndWiring(unittest.TestCase):
    def test_build_app_and_main_phase10b_contracts(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)

        # Collapsed privacy & advanced voice accordions; accessible recording & stop controls
        self.assertIn('gr.Accordion("Privacy & Data Notice", open=False)', source)
        self.assertIn('gr.Accordion("Advanced Voice & Playback Settings", open=False)', source)
        self.assertIn('elem_id="speakmate-sidebar"', source)
        self.assertIn('elem_id="speakmate-main-chat"', source)
        self.assertIn('elem_id="speakmate-feedback-panel"', source)
        self.assertIn('elem_id="speakmate-auth-shell"', source)
        self.assertIn('fill_width=True', source)
        self.assertIn('css=SPEAKMATE_CSS', source)
        self.assertIn('gr.Tab("Settings", id="settings")', source)

        # Ensure stop_speaking_button and audio_input are NOT inside Advanced Voice accordion
        adv_idx = source.index('gr.Accordion("Advanced Voice & Playback Settings", open=False)')
        stop_idx = source.index('stop_speaking_button = gr.Button(')
        audio_idx = source.index('audio_input = gr.Audio(')
        self.assertLess(stop_idx, adv_idx)
        self.assertGreater(audio_idx, adv_idx)

        # Cookie auth endpoints & security attributes
        self.assertIn("/speakmate-auth/set-cookie", source)
        self.assertIn("/speakmate-auth/clear-cookie", source)
        self.assertIn("httponly=True", source)
        self.assertIn('samesite="lax"', source)
        self.assertIn("secure=is_https_request(request)", source)
        self.assertIn("SET_AUTH_COOKIE_JS", source)
        self.assertIn("CLEAR_AUTH_COOKIE_JS", source)

        build_fn = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "build_app"
        )
        hooked: set[tuple[str, str]] = set()
        js_names: set[str] = set()
        for node in ast.walk(build_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                fn_name = ""
                for kw in node.keywords:
                    if kw.arg == "fn" and isinstance(kw.value, ast.Name):
                        fn_name = kw.value.id
                    elif kw.arg == "js" and isinstance(kw.value, ast.Name):
                        js_names.add(kw.value.id)
                if owner and fn_name:
                    hooked.add((owner, fn_name))

        self.assertIn(("nav_settings_button", "on_nav_settings"), hooked)
        self.assertIn(("reset_appearance_button", "resolve_appearance_defaults"), hooked)
        self.assertIn(("recent_history_radio", "on_resume_conversation"), hooked)
        self.assertIn("INIT_APPEARANCE_JS", js_names)
        self.assertIn("APPLY_APPEARANCE_JS", js_names)
        self.assertIn("RESET_APPEARANCE_JS", js_names)


class TestPersistentCookieAuthAndProgressCards(unittest.TestCase):
    def test_cookie_restore_across_refresh_logout_revocation_and_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "auth_refresh.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )

            sid1 = speakmate_app._new_session_id()
            sess = auth.register_account(
                username="refresh_user",
                display_name="Refresh User",
                password="Password123!",
                confirm_password="Password123!",
                session_id=sid1,
            )

            # Single-use cookie exchange code works once and fails on replay
            code = speakmate_app.issue_cookie_exchange_for_token(
                sess.token, sid1, auth_service=auth
            )
            self.assertTrue(code)
            self.assertEqual(auth.consume_cookie_exchange_code(code), sess.token)
            self.assertIsNone(auth.consume_cookie_exchange_code(code))

            # Guest sessions cannot issue exchange codes
            gsid = speakmate_app._new_session_id()
            gsess = auth.start_guest_session(gsid)
            self.assertEqual(
                speakmate_app.issue_cookie_exchange_for_token(
                    gsess.token, gsid, auth_service=auth
                ),
                "",
            )

            # Save a turn in Travel English and record active context
            turn_res = TurnFeedbackResult(
                structured=StructuredTutorResponse.model_validate(
                    {
                        "conversation_reply": "Where are you flying?",
                        "grammar_corrections": [],
                        "corrected_sentence": "I want to book a ticket.",
                        "vocabulary_suggestions": [],
                        "fluency_tips": [],
                        "personalized_exercise": None,
                        "encouragement": "Good!",
                    }
                ),
                speech_analysis=SpeechAnalysisResult(
                    is_speech=False, assessed_text="I want to book a ticket.", word_count=6
                ),
                assessed_text="I want to book a ticket.",
                input_mode="typed",
                original_transcript=None,
                model_used="test-model",
                attempts_made=1,
                practice_mode="Travel English",
                parse_warning="",
            )
            saved = learning.save_completed_turn(
                auth_token=sess.token,
                session_id=sid1,
                conversation_id=None,
                client_turn_id="t-refresh-1",
                practice_mode="Travel English",
                turn_result=turn_res,
            )
            auth.update_active_context(
                sess.token,
                active_mode="Travel English",
                active_conversation_id=saved.conversation_id,
            )

            # Simulate browser refresh / server restart with new session_id & cookie token
            store2 = SQLiteUserStore(db_path=db_path)
            auth2 = AuthService(user_store=store2)
            pm2 = PersonalMemoryService(user_store=store2, auth_service=auth2)
            learning2 = LearningService(
                learning_store=store2, auth_service=auth2, personal_memory_service=pm2
            )
            sid2 = speakmate_app._new_session_id()
            restored = speakmate_app.handle_restore_session_on_load(
                sid2,
                sess.token,
                auth_service=auth2,
                learning_service=learning2,
                personal_memory_service=pm2,
            )
            self.assertEqual(restored[0], sess.token)
            self.assertFalse(restored[1]["visible"])  # auth_welcome_group hidden
            self.assertTrue(restored[2]["visible"])   # practice_workspace_group visible
            self.assertEqual(restored[12 + 0], "Travel English")
            self.assertEqual(len(restored[12 + 6]), 3)  # opening + 1 turn restored

            # Logout revokes persistent session; subsequent refresh does NOT restore
            speakmate_app.handle_logout_session(
                sess.token, sid2, auth_service=auth2, personal_memory_service=pm2
            )
            after_logout = speakmate_app.handle_restore_session_on_load(
                speakmate_app._new_session_id(),
                sess.token,
                auth_service=auth2,
                learning_service=learning2,
                personal_memory_service=pm2,
            )
            self.assertEqual(after_logout[0], gr.skip())

            # Expired session is rejected
            sid3 = speakmate_app._new_session_id()
            sess3 = auth2.login(
                username="refresh_user", password="Password123!", session_id=sid3
            )
            past_iso = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
            store2.update_persistent_session(
                auth2._hash_token(sess3.token), expires_at=past_iso
            )
            expired_out = speakmate_app.handle_restore_session_on_load(
                speakmate_app._new_session_id(),
                sess3.token,
                auth_service=auth2,
                learning_service=learning2,
                personal_memory_service=pm2,
            )
            self.assertEqual(expired_out[0], gr.skip())

    def test_progress_summary_renders_kpi_cards_and_activity_chart(self) -> None:
        summary = ProgressSummary(
            total_completed_sessions=2,
            total_typed_turns=3,
            total_spoken_turns=1,
            total_turns=4,
            total_spoken_words=24,
            valid_timed_spoken_turns=1,
            total_recorded_speaking_duration_s=12.5,
            total_active_speech_duration_s=10.2,
            estimated_average_wpm=115.2,
            total_filler_count=1,
            total_repetition_events=0,
            total_additional_repeated_words=0,
            fillers_per_100_words=4.2,
            acoustic_clip_count=1,
            total_internal_pauses=2,
            avg_internal_pauses_per_clip=2.0,
            avg_internal_pause_duration_s=0.65,
            longest_internal_pause_s=0.8,
            mode_activity_rows=[["Everyday Conversation", 2, 3, 1, 4, "2026-11-28"]],
            spoken_trend_rows=[],
            grammar_pattern_rows=[],
            vocab_rows=[],
            recent_exercises=["Use past tense verbs consistently."],
            recent_conversations=[],
        )
        rendered = render_progress_summary_markdown(summary, is_guest=False)
        self.assertIn("sm-kpi-grid", rendered)
        self.assertIn("sm-kpi-card", rendered)
        self.assertIn("sm-chart-card", rendered)
        self.assertIn("sm-chart-fill", rendered)


if __name__ == "__main__":
    unittest.main()
