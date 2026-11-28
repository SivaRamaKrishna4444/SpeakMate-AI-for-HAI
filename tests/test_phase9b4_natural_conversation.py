"""Deterministic regression tests for Phase 9B.4 Natural Conversation Controller."""

from __future__ import annotations

import json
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
    PersonalMemoryService,
    strip_direct_address_name,
    text_contains_student_name,
)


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


def _fb_json(reply: str) -> dict:
    return {
        "conversation_reply": reply,
        "grammar_corrections": [],
        "corrected_sentence": None,
        "vocabulary_suggestions": [],
        "fluency_tips": ["Clear sentence structure."],
        "personalized_exercise": None,
        "encouragement": "Keep going!",
        "personal_memory_candidates": [],
    }


class TestPhase9B4NaturalConversation(unittest.TestCase):
    def test_five_consecutive_name_heavy_replies_capped_across_ui_db_and_tts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "name_cap.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )

            # Reproduces bug: Gemini echoes preferred name 'Tony' in all 5 consecutive replies!
            fb_models = _FakeModels(
                responses=[
                    _fb_json("That sounds delicious, Tony! What kind of coffee did you order?"),
                    _fb_json("Tony, morning traffic can be exhausting. Did you get to class on time?"),
                    _fb_json("Nice choice, Tony! Have you tried cooking pasta at home too?"),
                    _fb_json("Got it, Tony. What did you enjoy most after lunch?"),
                    _fb_json("Sounds relaxing, Tony! Which chapter did you finish?"),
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
            pm.add_or_update_manual_memory(
                tok, sid, category="preferred_name", fact_text="Tony", approve=True
            )

            # Fresh chat opening greets with preferred name 'Tony' cleanly
            fresh = speakmate_app.execute_guarded_reset(
                sid, "Everyday Conversation", tok,
                auth_service=auth, learning_service=learning,
            )
            hist = list(fresh[6])
            self.assertIn("Tony", hist[0]["content"])

            # Turns 1..3 (typed), Turn 4 (spoken), Turn 5 (typed)
            user_turns = [
                ("I stopped for iced coffee this morning.", False),
                ("Traffic was slow, Tony mentioned it took forty minutes.", False),
                ("I had tomato pasta for lunch.", False),
                ("After lunch I read in the campus library.", True),
                ("I finished two chapters before dinner.", False),
            ]
            replies: list[str] = []
            tts_texts: list[str] = []

            for idx, (msg, is_spoken) in enumerate(user_turns):
                b, ep, *_ = speakmate_app.begin_guarded_text_action(
                    msg, False, sid, tok, auth_service=auth
                )
                if not is_spoken:
                    out = speakmate_app.execute_guarded_text_step(
                        msg, hist, {}, b, sid, ep, tok,
                        feedback_service=fb_svc,
                        practice_mode="Everyday Conversation",
                        auth_service=auth,
                        learning_service=learning,
                        personal_memory_service=pm,
                    )
                    tts_raw = json.loads(out[17])
                else:
                    out = speakmate_app.execute_guarded_send_transcript_step(
                        msg, hist,
                        {"duration_seconds": 2.0, "original_transcript": msg},
                        {}, b, sid, ep, tok,
                        feedback_service=fb_svc,
                        practice_mode="Everyday Conversation",
                        auth_service=auth,
                        learning_service=learning,
                        personal_memory_service=pm,
                    )
                    tts_raw = json.loads(out[19])

                hist = list(out[0])
                # UI display matches session_history & TTS playback verbatim
                self.assertEqual(out[1][-1]["content"], hist[-1]["content"])
                self.assertEqual(tts_raw["text"], hist[-1]["content"])
                # Original student message preserved untouched (even when mentioning 'Tony')
                self.assertEqual(hist[-2]["content"], msg)
                replies.append(hist[-1]["content"])
                tts_texts.append(tts_raw["text"])

            # Turns 1..4 stripped direct-address 'Tony' cleanly with intact grammar;
            # at most 1 of the 5 consecutive normal replies contains 'Tony'!
            name_hits = [text_contains_student_name(r, ["Tony"]) for r in replies]
            self.assertEqual(name_hits, [False, False, False, False, True])
            self.assertLessEqual(sum(name_hits), 1)
            self.assertEqual(replies[0], "That sounds delicious! What kind of coffee did you order?")
            self.assertEqual(replies[1], "Morning traffic can be exhausting. Did you get to class on time?")
            self.assertEqual(replies[2], "Nice choice! Have you tried cooking pasta at home too?")
            self.assertEqual(replies[3], "Got it. What did you enjoy most after lunch?")
            self.assertEqual(replies[4], "Sounds relaxing, Tony! Which chapter did you finish?")

            # Saved SQLite turns contain exact controlled replies (matching chat & TTS!)
            convs = store.list_conversations_for_user(
                auth.get_active_session(tok, sid).user_id, practice_mode="Everyday Conversation"  # type: ignore[arg-type]
            )
            _, saved_turns = store.get_conversation_for_user(
                auth.get_active_session(tok, sid).user_id, convs[0].conversation_id  # type: ignore[arg-type]
            )
            self.assertEqual([t.assistant_reply for t in saved_turns], replies)
            self.assertEqual(tts_texts, replies)
            # Prompt directives told Gemini NOT to address by name on turns 1..4
            for i in range(4):
                p_text = fb_models.calls[i]["contents"][-1].parts[0].text
                self.assertIn("Do NOT address or greet the student by name", p_text)

    def test_recall_exemption_and_factual_name_grammar_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "exempt.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )
            fb_models = _FakeModels(
                responses=[
                    _fb_json("Yes, your preferred name is Tony. Where are you flying today?")
                ]
            )
            fb_svc = GeminiFeedbackService(
                settings=_dummy_settings(), client=_FakeClient(fb_models)
            )
            sid = speakmate_app._new_session_id()
            reg = speakmate_app.handle_register_account(
                "ex_u", "Anthony", "ExPass123!", "ExPass123!", sid,
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            tok = str(reg[0])
            pm.add_or_update_manual_memory(tok, sid, category="preferred_name", fact_text="Tony", approve=True)

            # Even immediately after a greeting mentioning Tony, direct recall keeps 'Tony'!
            fresh = speakmate_app.execute_guarded_reset(
                sid, "Travel English", tok,
                auth_service=auth, learning_service=learning,
            )
            b, ep, *_ = speakmate_app.begin_guarded_text_action(
                "Do you remember my name?", False, sid, tok, auth_service=auth
            )
            out = speakmate_app.execute_guarded_text_step(
                "Do you remember my name?", fresh[6], {}, b, sid, ep, tok,
                feedback_service=fb_svc, practice_mode="Travel English",
                auth_service=auth, learning_service=learning, personal_memory_service=pm,
            )
            self.assertEqual(
                out[0][-1]["content"],
                "Yes, your preferred name is Tony. Where are you flying today?",
            )

        # Meaningful, possessive & multi-occurrence checks
        self.assertEqual(
            strip_direct_address_name("Tony's project sounds practical.", ["Tony"], allow_one=False),
            "Tony's project sounds practical.",
        )
        self.assertEqual(
            strip_direct_address_name("Your preferred name is Tony.", ["Tony"], allow_one=False),
            "Your preferred name is Tony.",
        )
        self.assertEqual(
            strip_direct_address_name("Hi Tony! Nice work, Tony!", ["Tony"], allow_one=True),
            "Hi Tony! Nice work!",
        )

    def test_topic_relevance_filtering_and_natural_conversation_prompt_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteUserStore(db_path=Path(tmp) / "relevance.db")
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            learning = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )
            sid = speakmate_app._new_session_id()
            sess = auth.register_account(
                username="rel_u", display_name="Tony",
                password="RelPass123!", confirm_password="RelPass123!", session_id=sid,
            )
            pm.add_or_update_manual_memory(sess.token, sid, category="preferred_name", fact_text="Tony", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="hobby", fact_text="playing chess", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="education", fact_text="BTech Computer Science", approve=True)
            pm.add_or_update_manual_memory(sess.token, sid, category="career_goal", fact_text="machine learning engineer", approve=True)

            # Unrelated casual message -> DO NOT push hobby, education, or career goal!
            casual_block = learning.build_bounded_memory_prompt_block(
                auth_token=sess.token,
                session_id=sid,
                current_user_message="I bought groceries and cooked pasta for dinner.",
                practice_mode="Everyday Conversation",
                history=[{"role": "assistant", "content": "Hi Tony! How was your day?"}],
            )
            self.assertNotIn("playing chess", casual_block)
            self.assertNotIn("BTech Computer Science", casual_block)
            self.assertNotIn("machine learning engineer", casual_block)

            # Topic-relevant chess message -> includes chess hobby, still excludes unrelated career goal!
            chess_block = learning.build_bounded_memory_prompt_block(
                auth_token=sess.token,
                session_id=sid,
                current_user_message="I played an intense chess match yesterday.",
                practice_mode="Everyday Conversation",
                history=[{"role": "assistant", "content": "Hi Tony! How was your day?"}],
            )
            self.assertIn("playing chess", chess_block)
            self.assertNotIn("machine learning engineer", chess_block)

            # Job Interview mode -> includes relevant education & career goal, skips chess hobby!
            interview_block = learning.build_bounded_memory_prompt_block(
                auth_token=sess.token,
                session_id=sid,
                current_user_message="I worked on a Python analytics app last semester.",
                practice_mode="Job Interview",
                history=[],
            )
            self.assertIn("BTech Computer Science", interview_block)
            self.assertIn("machine learning engineer", interview_block)
            self.assertNotIn("playing chess", interview_block)

            # Prompt instructions reinforce natural tone & avoiding stock praise / forced questions
            low_inst = FEEDBACK_SYSTEM_INSTRUCTION.lower()
            self.assertIn("avoid repeating stock praise", low_inst)
            self.assertIn("skip forced questions", low_inst)
            self.assertIn("only when directly relevant", low_inst)


if __name__ == "__main__":
    unittest.main(verbosity=2)
