"""Gradio web interface for SpeakMate AI (text + speech + feedback + acoustic fluency)."""

from __future__ import annotations


import os

import html
import logging
import threading
import uuid
import weakref
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gradio as gr
from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from api.routes import create_api_router, is_https_request

from config import ConfigurationError, load_settings
from data.database import DatabaseError, SQLiteUserStore, SavedTurnRecord
from services.auth_service import (
    AuthError,
    AuthService,
    AuthSession,
    AuthorizationError,
    LoginThrottledError,
)
from services.feedback_service import (
    GeminiFeedbackService,
    StructuredTutorResponse,
    TurnFeedbackResult,
)
from services.gemini_service import GeminiConversationService, GeminiServiceError
from services.learning_service import (
    LearningService,
    build_conversation_selector_choices,
    render_progress_summary_markdown,
)
from services.personal_memory_service import (
    CATEGORY_LABELS,
    MEMORY_MODE_ASK_BEFORE_SAVING,
    MEMORY_MODE_LABELS,
    MEMORY_MODES,
    PERSONAL_MEMORY_CATEGORIES,
    PersonalMemoryService,
    normalize_category,
    normalize_memory_mode,
)
from services.speech_service import (
    AUDIO_OVERALL_DEADLINE_S,
    AUDIO_PER_ATTEMPT_TIMEOUT_MS,
    UNAVAILABLE_PRONUNCIATION_MSG,
    GeminiSpeechService,
    SpeechServiceError,
)
from utils.acoustic_analysis import ACOUSTIC_APPROXIMATION_DISCLAIMER
from utils.appearance import (
    ACCENT_CHOICES,
    APPLY_APPEARANCE_JS,
    CLEAR_AUTH_COOKIE_JS,
    DEFAULT_ACCENT,
    DEFAULT_APPEARANCE_STATUS_MD,
    DEFAULT_FONT,
    DEFAULT_TEXT_SIZE_PX,
    DEFAULT_THEME,
    FONT_CHOICES,
    INIT_APPEARANCE_JS,
    MAX_TEXT_SIZE_PX,
    MIN_TEXT_SIZE_PX,
    RESET_APPEARANCE_JS,
    SET_AUTH_COOKIE_JS,
    SPEAKMATE_CSS,
    TEXT_SIZE_STEP_PX,
    THEME_CHOICES,
    resolve_appearance_defaults,
)

AUTH_COOKIE_NAME = "speakmate_session"
from utils.practice_modes import (
    DEFAULT_PRACTICE_MODE,
    PRACTICE_MODE_NAMES,
    PRACTICE_MODES,
    get_opening_history,
    get_practice_mode,
)
from utils.speech_playback import (
    AUTO_SPEAK_JS,
    CANCEL_ON_RESET_JS,
    COLLECT_VOICES_JS,
    DEFAULT_SPEECH_RATE,
    DEFAULT_TTS_STATUS_MD,
    DEFAULT_VOICE_CHOICE,
    INIT_AND_COLLECT_VOICES_JS,
    MAX_SPEECH_RATE,
    MIN_SPEECH_RATE,
    REPLAY_LATEST_JS,
    SPEECH_RATE_STEP,
    STOP_FOR_RECORDING_JS,
    STOP_SPEAKING_JS,
    build_tts_payload,
    empty_tts_payload,
    resolve_voice_dropdown_update,
)
from utils.text_analysis import SpeechAnalysisResult

APP_TITLE = "SpeakMate AI"
APP_DESCRIPTION = (
    "Practice everyday spoken English with a supportive AI conversation tutor. "
    "Record your voice or type a message below—SpeakMate AI remembers your conversation "
    "within this session, asks follow-up questions, and provides structured English feedback."
)
PRIVACY_NOTICE = (
    "**Privacy Notice:** During active practice, your current mode's bounded messages, "
    "submitted text/transcripts, recorded speech clips (for transcription), and—when enabled—"
    "a concise bounded summary of approved personal memory and learning patterns are sent to "
    "Google Gemini (never passwords or unapproved sensitive data). For registered accounts, "
    "SpeakMate AI stores credentials using salted `scrypt` hashes along with mode-specific "
    "conversations, structured feedback, speech/acoustic metrics, derived learning memory, and "
    "approved personal memories in a local SQLite database; you can view, edit, disable, or "
    "permanently delete saved data anytime in **My Memory** and **Saved History & My Progress**. "
    "Guest sessions keep temporary history and personal memory in active session RAM only and "
    "never write them to SQLite. Raw audio recordings are never permanently saved."
)

EMPTY_GRAMMAR_MD = "_Submit a spoken or typed message to see grammar feedback._"
EMPTY_VOCAB_MD = "_Submit a spoken or typed message to see vocabulary suggestions._"
EMPTY_SPEECH_MD = "_Record and send a voice message to view speech measurements._"
EMPTY_IMPROVEMENT_MD = "_Submit a spoken or typed message to see fluency tips and exercises._"
EMPTY_PRONUNCIATION_FLUENCY_MD = (
    "_Record and send a voice message to view pronunciation and acoustic fluency analysis._"
)

MODE_RESET_OUTPUT_KEYS: tuple[str, ...] = (
    "active_mode_state",
    "pending_mode_state",
    "mode_dropdown",
    "mode_info_md",
    "mode_switch_group",
    "mode_switch_prompt_md",
    "session_history",
    "chatbot",
    "message_input",
    "audio_input",
    "transcript_input",
    "speech_metadata_state",
    "feedback_state",
    "grammar_feedback_md",
    "vocab_feedback_md",
    "speech_metrics_group",
    "speech_metrics_md",
    "improvement_feedback_md",
    "pronunciation_fluency_group",
    "pronunciation_fluency_md",
    "error_banner",
    "status_banner",
    "in_flight_state",
    "send_button",
    "transcribe_button",
    "send_transcript_button",
    "tts_payload_box",
)

CANCEL_MODE_SWITCH_OUTPUT_KEYS: tuple[str, ...] = (
    "active_mode_state",
    "pending_mode_state",
    "mode_dropdown",
    "mode_switch_group",
    "mode_switch_prompt_md",
)

BEGIN_ACTION_OUTPUT_KEYS: tuple[str, ...] = (
    "in_flight_state",
    "captured_epoch_state",
    "status_banner",
    "error_banner",
    "send_button",
    "transcribe_button",
    "send_transcript_button",
)

TRANSCRIBE_OUTPUT_KEYS: tuple[str, ...] = (
    "transcript_input",
    "speech_metadata_state",
    "error_banner",
    "status_banner",
    "in_flight_state",
    "send_button",
    "transcribe_button",
    "send_transcript_button",
)

CLEAR_RECORDING_OUTPUT_KEYS: tuple[str, ...] = (
    "audio_input",
    "transcript_input",
    "speech_metadata_state",
    "pronunciation_fluency_group",
    "pronunciation_fluency_md",
    "error_banner",
    "status_banner",
)

SEND_TEXT_OUTPUT_KEYS: tuple[str, ...] = (
    "session_history",
    "chatbot",
    "message_input",
    "feedback_state",
    "grammar_feedback_md",
    "vocab_feedback_md",
    "speech_metrics_group",
    "speech_metrics_md",
    "improvement_feedback_md",
    "pronunciation_fluency_group",
    "pronunciation_fluency_md",
    "error_banner",
    "status_banner",
    "in_flight_state",
    "send_button",
    "transcribe_button",
    "send_transcript_button",
    "tts_payload_box",
)

SEND_TRANSCRIPT_OUTPUT_KEYS: tuple[str, ...] = (
    "session_history",
    "chatbot",
    "transcript_input",
    "audio_input",
    "speech_metadata_state",
    "feedback_state",
    "grammar_feedback_md",
    "vocab_feedback_md",
    "speech_metrics_group",
    "speech_metrics_md",
    "improvement_feedback_md",
    "pronunciation_fluency_group",
    "pronunciation_fluency_md",
    "error_banner",
    "status_banner",
    "in_flight_state",
    "send_button",
    "transcribe_button",
    "send_transcript_button",
    "tts_payload_box",
)

VOICE_REFRESH_OUTPUT_KEYS: tuple[str, ...] = (
    "voice_dropdown",
    "playback_status_md",
)

AUTH_TRANSITION_OUTPUT_KEYS: tuple[str, ...] = (
    "auth_token_state",
    "auth_welcome_group",
    "practice_workspace_group",
    "account_banner_md",
    "auth_error_banner",
    "auth_status_banner",
    "login_username_input",
    "login_password_input",
    "reg_username_input",
    "reg_display_name_input",
    "reg_password_input",
    "reg_confirm_password_input",
    *MODE_RESET_OUTPUT_KEYS,
)

PROGRESS_DASHBOARD_OUTPUT_KEYS: tuple[str, ...] = (
    "saved_conversations_dropdown",
    "progress_overview_md",
    "mode_activity_table",
    "spoken_trends_table",
    "grammar_patterns_table",
    "vocab_suggestions_table",
    "history_status_banner",
    "history_error_banner",
    "delete_conv_confirm_group",
    "delete_conv_prompt_md",
    "delete_all_confirm_group",
)

MY_MEMORY_OUTPUT_KEYS: tuple[str, ...] = (
    "memory_confirm_group",
    "memory_confirm_prompt_md",
    "personal_memory_enabled_checkbox",
    "my_memory_overview_md",
    "my_memories_table",
    "memory_selector_dropdown",
    "edit_memory_category_dropdown",
    "edit_memory_text_input",
    "memory_status_banner",
    "memory_error_banner",
    "clear_all_memories_confirm_group",
    "add_memory_text_input",
)

logger = logging.getLogger("speakmate.gemini")

_CACHED_CONVERSATION_SERVICE: GeminiConversationService | None = None
_CACHED_SPEECH_SERVICE: GeminiSpeechService | None = None
_CACHED_FEEDBACK_SERVICE: GeminiFeedbackService | None = None
_CACHED_AUTH_SERVICE: AuthService | None = None
_CACHED_LEARNING_SERVICE: LearningService | None = None
_CACHED_PERSONAL_MEMORY_SERVICE: PersonalMemoryService | None = None
_PERSONAL_MEMORY_BY_AUTH: weakref.WeakKeyDictionary[AuthService, PersonalMemoryService] = (
    weakref.WeakKeyDictionary()
)

# Lightweight per-session server maps (never holding raw credentials or cross-user state).
_SESSION_EPOCH_LOCK = threading.Lock()
_SESSION_EPOCHS: dict[str, int] = {}
_ACTIVE_MODE_CONVERSATIONS: dict[tuple[str, str], str] = {}
_GUEST_MODE_HISTORIES: dict[str, dict[str, list[dict[str, str]]]] = {}
_PENDING_TURN_IDS: dict[tuple[str, int], str] = {}


def _configure_logging() -> None:
    """Configure concise console logging for request performance without secrets."""
    gemini_logger = logging.getLogger("speakmate.gemini")
    if not gemini_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        gemini_logger.addHandler(handler)
    gemini_logger.setLevel(logging.INFO)
    gemini_logger.propagate = False


def _escape_md_text(value: str | None) -> str:
    """Escape HTML characters so user/AI text never executes as raw HTML."""
    return html.escape((value or "").strip(), quote=True)


def render_mode_info_markdown(mode_name: str | None) -> str:
    """Render concise description and scenario guidance for the active practice mode."""
    mode = get_practice_mode(mode_name)
    return (
        f"**Active Mode:** {_escape_md_text(mode.name)}  \n"
        f"**Scenario:** {_escape_md_text(mode.scenario_info)}  \n"
        f"**Feedback Focus:** {_escape_md_text(mode.feedback_focus)}"
    )


def has_active_session_data(
    history: list[dict[str, str]] | None,
    transcript_text: str | None = "",
    audio_input: Any = None,
) -> bool:
    """Return True if the session has student turns or un-sent speech inputs."""
    has_user_turn = any(
        str(entry.get("role", "")).strip().lower() == "user"
        for entry in (history or ())
    )
    has_transcript = bool((transcript_text or "").strip())
    has_audio = audio_input is not None and (
        not isinstance(audio_input, str) or bool(audio_input.strip())
    )
    return has_user_turn or has_transcript or has_audio


def _new_session_id() -> str:
    """Generate an isolated per-session identifier and initialize its reset epoch."""
    session_id = uuid.uuid4().hex
    with _SESSION_EPOCH_LOCK:
        _SESSION_EPOCHS[session_id] = 0
    return session_id


def _get_session_epoch(session_id: str) -> int:
    """Return the current reset epoch for a session."""
    if not session_id:
        return 0
    with _SESSION_EPOCH_LOCK:
        return _SESSION_EPOCHS.get(session_id, 0)


def _bump_session_epoch(session_id: str) -> int:
    """Increment the session epoch so older in-flight requests cannot repopulate state."""
    if not session_id:
        return 0
    with _SESSION_EPOCH_LOCK:
        next_epoch = _SESSION_EPOCHS.get(session_id, 0) + 1
        _SESSION_EPOCHS[session_id] = next_epoch
        return next_epoch


def _format_error_banner(message: str) -> dict[str, Any]:
    """Return a Gradio update dict for displaying or hiding the error banner."""
    if message:
        return gr.update(value=f"**Error:** {_escape_md_text(message)}", visible=True)
    return gr.update(value="", visible=False)


def _format_status_banner(message: str) -> dict[str, Any]:
    """Return a Gradio update dict for displaying or hiding the status banner."""
    if message:
        return gr.update(value=f"*{_escape_md_text(message)}*", visible=True)
    return gr.update(value="", visible=False)


def _get_services(
    conversation_service: GeminiConversationService | None = None,
    speech_service: GeminiSpeechService | None = None,
    feedback_service: GeminiFeedbackService | None = None,
) -> tuple[GeminiConversationService, GeminiSpeechService]:
    """Return provided services or reuse cached services with independent clients."""
    global _CACHED_CONVERSATION_SERVICE, _CACHED_SPEECH_SERVICE

    conv = conversation_service
    if conv is None:
        if feedback_service is not None:
            conv = feedback_service.conversation_service
        else:
            if _CACHED_CONVERSATION_SERVICE is None:
                settings = load_settings(require_api_key=True, require_model=True)
                _CACHED_CONVERSATION_SERVICE = GeminiConversationService(settings=settings)
            conv = _CACHED_CONVERSATION_SERVICE

    speech = speech_service
    if speech is None:
        if _CACHED_SPEECH_SERVICE is None:
            _CACHED_SPEECH_SERVICE = GeminiSpeechService(
                settings=conv.settings,
                timeout_ms=AUDIO_PER_ATTEMPT_TIMEOUT_MS,
                overall_deadline_s=AUDIO_OVERALL_DEADLINE_S,
            )
        speech = _CACHED_SPEECH_SERVICE

    return conv, speech


def _get_feedback_service(
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
) -> GeminiFeedbackService:
    """Return provided or cached GeminiFeedbackService reusing the conversation client."""
    global _CACHED_FEEDBACK_SERVICE
    if feedback_service is not None:
        return feedback_service
    if conversation_service is not None:
        return GeminiFeedbackService(conversation_service=conversation_service)
    if _CACHED_FEEDBACK_SERVICE is None:
        conv, _ = _get_services()
        _CACHED_FEEDBACK_SERVICE = GeminiFeedbackService(conversation_service=conv)
    return _CACHED_FEEDBACK_SERVICE


def _get_service(
    service: GeminiConversationService | None = None,
) -> GeminiConversationService:
    """Return the provided conversation service or reuse the cached singleton."""
    conv, _ = _get_services(conversation_service=service)
    return conv


def _get_auth_service(auth_service: AuthService | None = None) -> AuthService:
    """Return provided AuthService or initialize SQLite-backed singleton without API keys."""
    global _CACHED_AUTH_SERVICE
    if auth_service is not None:
        return auth_service
    if _CACHED_AUTH_SERVICE is None:
        settings = load_settings(require_api_key=False, require_model=False)
        user_store = SQLiteUserStore(db_path=settings.database_path)
        _CACHED_AUTH_SERVICE = AuthService(user_store=user_store)
    return _CACHED_AUTH_SERVICE


def _get_personal_memory_service(
    personal_memory_service: PersonalMemoryService | None = None,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
) -> PersonalMemoryService:
    """Return provided or auth-scoped PersonalMemoryService (0 API calls)."""
    global _CACHED_PERSONAL_MEMORY_SERVICE
    if personal_memory_service is not None:
        return personal_memory_service
    if (
        learning_service is not None
        and getattr(learning_service, "_personal_memory", None) is not None
    ):
        return learning_service._personal_memory  # type: ignore[return-value]
    if auth_service is not None:
        existing = _PERSONAL_MEMORY_BY_AUTH.get(auth_service)
        if existing is None:
            existing = PersonalMemoryService(
                user_store=auth_service.user_store,  # type: ignore[arg-type]
                auth_service=auth_service,
            )
            _PERSONAL_MEMORY_BY_AUTH[auth_service] = existing
        return existing
    if _CACHED_PERSONAL_MEMORY_SERVICE is None:
        active_auth = _get_auth_service()
        _CACHED_PERSONAL_MEMORY_SERVICE = PersonalMemoryService(
            user_store=active_auth.user_store,  # type: ignore[arg-type]
            auth_service=active_auth,
        )
    return _CACHED_PERSONAL_MEMORY_SERVICE


def _get_learning_service(
    learning_service: LearningService | None = None,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> LearningService:
    """Return provided LearningService or reuse singleton sharing auth & personal memory."""
    global _CACHED_LEARNING_SERVICE
    if learning_service is not None:
        if getattr(learning_service, "_personal_memory", None) is None:
            learning_service._personal_memory = _get_personal_memory_service(
                personal_memory_service,
                auth_service or getattr(learning_service, "_auth", None),
            )
        return learning_service
    if auth_service is not None:
        store = auth_service.user_store
        pm = _get_personal_memory_service(personal_memory_service, auth_service)
        return LearningService(
            learning_store=store,  # type: ignore[arg-type]
            auth_service=auth_service,
            personal_memory_service=pm,
        )
    if _CACHED_LEARNING_SERVICE is None:
        active_auth = _get_auth_service()
        pm = _get_personal_memory_service(personal_memory_service, active_auth)
        _CACHED_LEARNING_SERVICE = LearningService(
            learning_store=active_auth.user_store,  # type: ignore[arg-type]
            auth_service=active_auth,
            personal_memory_service=pm,
        )
    return _CACHED_LEARNING_SERVICE


def _clear_session_tracking_for_token(auth_token: str | None) -> None:
    """Erase temporary server-RAM conversation pointers and guest histories for token."""
    cleaned = (auth_token or "").strip()
    if not cleaned:
        return
    with _SESSION_EPOCH_LOCK:
        for key in [k for k in _ACTIVE_MODE_CONVERSATIONS if k[0] == cleaned]:
            _ACTIVE_MODE_CONVERSATIONS.pop(key, None)
        _GUEST_MODE_HISTORIES.pop(cleaned, None)


def _get_active_conversation_id(auth_token: str | None, mode_name: str) -> str:
    cleaned = (auth_token or "").strip()
    if not cleaned:
        return ""
    resolved = get_practice_mode(mode_name).name
    with _SESSION_EPOCH_LOCK:
        return _ACTIVE_MODE_CONVERSATIONS.get((cleaned, resolved), "")


def _set_active_conversation_id(
    auth_token: str | None, mode_name: str, conversation_id: str | None
) -> None:
    cleaned = (auth_token or "").strip()
    if not cleaned:
        return
    resolved = get_practice_mode(mode_name).name
    cid = (conversation_id or "").strip()
    with _SESSION_EPOCH_LOCK:
        if cid:
            _ACTIVE_MODE_CONVERSATIONS[(cleaned, resolved)] = cid
        else:
            _ACTIVE_MODE_CONVERSATIONS.pop((cleaned, resolved), None)


def _clear_active_conversation_reference(auth_token: str | None, conversation_id: str) -> None:
    cleaned = (auth_token or "").strip()
    target = (conversation_id or "").strip()
    if not cleaned or not target:
        return
    with _SESSION_EPOCH_LOCK:
        for key, val in list(_ACTIVE_MODE_CONVERSATIONS.items()):
            if key[0] == cleaned and val == target:
                _ACTIVE_MODE_CONVERSATIONS.pop(key, None)


def _allocate_pending_turn_id(session_id: str, epoch: int) -> str:
    turn_id = uuid.uuid4().hex
    with _SESSION_EPOCH_LOCK:
        _PENDING_TURN_IDS[(session_id, epoch)] = turn_id
    return turn_id


def _pop_pending_turn_id(session_id: str, epoch: int) -> str:
    with _SESSION_EPOCH_LOCK:
        return _PENDING_TURN_IDS.pop((session_id, epoch), "") or uuid.uuid4().hex


def _button_interactivity_updates(
    *, interactive: bool
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return interactivity updates for Send, Transcribe Audio, and Send Transcript."""
    upd = gr.update(interactive=interactive)
    return upd, upd, upd


def render_grammar_markdown(
    structured: StructuredTutorResponse,
    assessed_text: str,
    *,
    input_mode: str = "typed",
    original_transcript: str | None = None,
) -> str:
    """Render grammar feedback safely using escaped user/AI text."""
    source_label = (
        "Assessed transcript (reviewed/submitted)"
        if input_mode == "spoken"
        else "Assessed typed message"
    )
    lines = [f"**{source_label}:** {_escape_md_text(assessed_text)}"]
    if (
        input_mode == "spoken"
        and original_transcript
        and original_transcript.strip() != assessed_text.strip()
    ):
        lines.append(
            f"**Original transcript:** {_escape_md_text(original_transcript)}"
        )

    if structured.corrected_sentence:
        lines.append(
            f"**Corrected sentence:** {_escape_md_text(structured.corrected_sentence)}"
        )

    if not structured.grammar_corrections:
        lines.append("No grammar mistakes found—great job!")
    else:
        lines.append("**Corrections:**")
        for idx, item in enumerate(structured.grammar_corrections, start=1):
            lines.append(
                f"{idx}. **Original:** {_escape_md_text(item.original)}  \n"
                f"   **Corrected:** {_escape_md_text(item.corrected)}  \n"
                f"   **Explanation:** {_escape_md_text(item.explanation)}"
            )
    return "\n\n".join(lines)


def render_vocabulary_markdown(structured: StructuredTutorResponse) -> str:
    """Render vocabulary suggestions safely using escaped text."""
    if not structured.vocabulary_suggestions:
        return "Your word choices fit this message well—no vocabulary upgrades needed."

    lines: list[str] = []
    for idx, item in enumerate(structured.vocabulary_suggestions, start=1):
        lines.append(
            f"{idx}. **{_escape_md_text(item.original_word)}** -> "
            f"**{_escape_md_text(item.suggested_word)}**  \n"
            f"   *Meaning:* {_escape_md_text(item.meaning)}  \n"
            f"   *Example:* {_escape_md_text(item.example)}"
        )
    return "\n\n".join(lines)


def render_speech_measurements_markdown(
    analysis: SpeechAnalysisResult,
    *,
    original_transcript: str | None = None,
) -> str:
    """Render deterministic local speech metrics safely for spoken turns."""
    duration_str = (
        f"{analysis.duration_seconds:.2f} s"
        if analysis.duration_seconds is not None
        else "N/A"
    )
    wpm_str = (
        f"{analysis.estimated_wpm:.1f} WPM (estimated over entire recording duration)"
        if analysis.estimated_wpm is not None
        else "N/A"
    )

    if analysis.filler_frequencies:
        breakdown = ", ".join(
            f"{_escape_md_text(word)}: {count}"
            for word, count in sorted(analysis.filler_frequencies.items())
        )
        filler_str = f"{analysis.filler_count} ({breakdown})"
    else:
        filler_str = f"{analysis.filler_count}"

    if analysis.repetition_events > 0:
        rep_words = ", ".join(_escape_md_text(w) for w in analysis.repeated_words)
        rep_str = (
            f"{analysis.repetition_events} repetition event(s), "
            f"{analysis.additional_repeated_word_count} additional repeated word(s) "
            f"[{rep_words}] (detected repetitions; some may be intentional)"
        )
    else:
        rep_str = "0 repetition events (detected repetitions)"

    lines = [
        f"- **Measured original transcript:** {_escape_md_text(original_transcript or analysis.assessed_text)}",
        f"- **Word count:** {analysis.word_count}",
        f"- **Recording duration:** {duration_str}",
        f"- **Estimated speaking speed:** {wpm_str}",
        f"- **Detected filler count:** {filler_str}",
        f"- **Detected repetition count:** {rep_str}",
        f"*{_escape_md_text(analysis.accuracy_note)}*",
    ]
    return "\n".join(lines)


def render_improvement_markdown(
    structured: StructuredTutorResponse,
    *,
    parse_warning: str = "",
) -> str:
    """Render fluency tips, personalized exercise, and encouragement safely."""
    lines: list[str] = []
    if parse_warning:
        lines.append(f"*Note: {_escape_md_text(parse_warning)}*")

    if structured.fluency_tips:
        lines.append("**Fluency Tips:**")
        for tip in structured.fluency_tips:
            lines.append(f"- {_escape_md_text(tip)}")
    else:
        lines.append("**Fluency Tips:** Keep speaking in clear, steady sentences.")

    if structured.personalized_exercise:
        lines.append(
            f"**Practice Exercise:** {_escape_md_text(structured.personalized_exercise)}"
        )

    if structured.encouragement:
        lines.append(
            f"**Encouragement:** {_escape_md_text(structured.encouragement)}"
        )
    return "\n\n".join(lines)


def render_pronunciation_fluency_markdown(
    speech_metadata: dict[str, Any] | None,
    speech_analysis_dict: dict[str, Any] | None = None,
) -> str:
    """Render the Pronunciation & Acoustic Fluency dashboard safely from cached state."""
    meta = dict(speech_metadata or {})
    acoustic = dict(meta.get("acoustic_analysis") or {})
    pron = dict(meta.get("pronunciation") or {})
    sa = dict(speech_analysis_dict or {})

    orig_transcript = str(meta.get("original_transcript") or "").strip()
    edited_transcript = str(meta.get("edited_transcript") or "").strip()

    lines: list[str] = [f"*{_escape_md_text(ACOUSTIC_APPROXIMATION_DISCLAIMER)}*"]

    if orig_transcript:
        lines.append(
            f"**Based on original audio recording** "
            f"(Original transcript: {_escape_md_text(orig_transcript)})"
        )
        if edited_transcript and edited_transcript != orig_transcript:
            lines.append(
                "*Note: Grammar and vocabulary above reflect your edited text; "
                "acoustic and pronunciation notes below reflect the original audio.*"
            )

    wpm_val = sa.get("estimated_wpm")
    wpm_str = (
        f"{wpm_val:.1f} WPM (estimated over entire recording duration)"
        if isinstance(wpm_val, (int, float))
        else "N/A"
    )

    lines.append("**Acoustic Fluency Measurements (Local):**")
    if acoustic.get("available"):
        rec_dur = acoustic.get("recording_duration_seconds")
        act_dur = acoustic.get("active_speech_duration_seconds")
        sil_dur = acoustic.get("silence_duration_seconds")
        pauses = acoustic.get("internal_pause_count", 0)
        tot_pause = acoustic.get("total_internal_pause_duration_seconds", 0.0)
        avg_pause = acoustic.get("average_internal_pause_duration_seconds", 0.0)
        long_pause = acoustic.get("longest_internal_pause_duration_seconds", 0.0)
        act_ratio = acoustic.get("speech_activity_ratio")
        s2s_ratio = acoustic.get("speech_to_silence_ratio")

        act_ratio_str = (
            f"{act_ratio * 100:.1f}%"
            if isinstance(act_ratio, (int, float))
            else "N/A"
        )
        s2s_str = (
            f"{s2s_ratio:.2f} : 1"
            if isinstance(s2s_ratio, (int, float))
            else "All active (minimal silence)"
        )

        lines.extend(
            [
                f"- **Recording duration:** {rec_dur:.2f} s"
                if isinstance(rec_dur, (int, float))
                else "- **Recording duration:** N/A",
                f"- **Estimated active speech duration:** {act_dur:.2f} s",
                f"- **Estimated silence duration:** {sil_dur:.2f} s",
                (
                    f"- **Internal pause count (>= 0.4 s):** {pauses} "
                    f"(total: {tot_pause:.2f} s, average: {avg_pause:.2f} s)"
                ),
                f"- **Longest internal pause:** {long_pause:.2f} s",
                f"- **Speech activity ratio:** {act_ratio_str} (speech-to-silence: {s2s_str})",
                f"- **Estimated speaking speed (WPM):** {wpm_str}",
            ]
        )

        warnings = [w for w in acoustic.get("quality_warnings") or [] if w]
        if warnings:
            warn_text = "; ".join(_escape_md_text(w) for w in warnings)
            lines.append(f"- **Audio quality warnings:** {warn_text}")
        else:
            lines.append("- **Audio quality warnings:** No audio quality warnings.")
    else:
        reason = str(
            acoustic.get("unavailability_reason")
            or "Acoustic measurements are unavailable for this audio format."
        )
        duration_fallback = meta.get("duration_seconds")
        dur_str = (
            f"{duration_fallback:.2f} s"
            if isinstance(duration_fallback, (int, float))
            else "N/A"
        )
        lines.extend(
            [
                f"- **Recording duration:** {dur_str}",
                f"- **Estimated speaking speed (WPM):** {wpm_str}",
                f"- **Audio quality & acoustic notice:** {_escape_md_text(reason)}",
            ]
        )

    lines.append("**Qualitative Pronunciation Guidance (Audio-Based):**")
    if pron.get("observations_available"):
        observations = [o for o in pron.get("observations") or [] if o]
        difficult = [d for d in pron.get("difficult_words_or_sounds") or [] if d]
        stress_tips = [t for t in pron.get("stress_and_rhythm_tips") or [] if t]
        exercise = pron.get("pronunciation_exercise")

        if observations:
            lines.append("- **Pronunciation observations:**")
            for obs in observations:
                lines.append(f"  - {_escape_md_text(obs)}")
        if difficult:
            joined_words = ", ".join(_escape_md_text(w) for w in difficult)
            lines.append(f"- **Detected unclear words or sounds:** {joined_words}")
        else:
            lines.append(
                "- **Detected unclear words or sounds:** None detected in this clip."
            )
        if stress_tips:
            lines.append("- **Word stress and rhythm guidance:**")
            for tip in stress_tips:
                lines.append(f"  - {_escape_md_text(tip)}")
        if exercise:
            lines.append(
                f"- **Optional pronunciation practice exercise:** {_escape_md_text(exercise)}"
            )
    else:
        unavailable = str(
            pron.get("unavailable_reason") or UNAVAILABLE_PRONUNCIATION_MSG
        )
        lines.append(f"- {_escape_md_text(unavailable)}")

    return "\n".join(lines)


def _build_feedback_ui_payload(
    result: TurnFeedbackResult,
) -> tuple[dict[str, Any], str, str, dict[str, Any], str, str]:
    """Convert TurnFeedbackResult into session state and escaped Markdown UI updates."""
    grammar_md = render_grammar_markdown(
        result.structured,
        result.assessed_text,
        input_mode=result.input_mode,
        original_transcript=result.original_transcript,
    )
    vocab_md = render_vocabulary_markdown(result.structured)
    improvement_md = render_improvement_markdown(
        result.structured,
        parse_warning=result.parse_warning,
    )

    if result.input_mode == "spoken" and result.speech_analysis.is_speech:
        speech_md = render_speech_measurements_markdown(
            result.speech_analysis,
            original_transcript=result.original_transcript,
        )
        speech_group_upd = gr.update(visible=True)
    else:
        speech_md = EMPTY_SPEECH_MD
        speech_group_upd = gr.update(visible=False)

    state_dict: dict[str, Any] = {
        "input_mode": result.input_mode,
        "practice_mode": result.practice_mode,
        "assessed_text": result.assessed_text,
        "original_transcript": result.original_transcript,
        "model_used": result.model_used,
        "attempts_made": result.attempts_made,
        "parse_warning": result.parse_warning,
        "structured": result.structured.model_dump(),
        "speech_analysis": {
            "is_speech": result.speech_analysis.is_speech,
            "word_count": result.speech_analysis.word_count,
            "duration_seconds": result.speech_analysis.duration_seconds,
            "estimated_wpm": result.speech_analysis.estimated_wpm,
            "filler_count": result.speech_analysis.filler_count,
            "filler_frequencies": dict(result.speech_analysis.filler_frequencies),
            "repeated_words": list(result.speech_analysis.repeated_words),
            "repetition_events": result.speech_analysis.repetition_events,
            "additional_repeated_word_count": (
                result.speech_analysis.additional_repeated_word_count
            ),
        },
    }
    return (
        state_dict,
        grammar_md,
        vocab_md,
        speech_group_upd,
        speech_md,
        improvement_md,
    )


def begin_request(
    user_message: str,
    is_in_flight: bool,
) -> tuple[bool, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Validate text input before dispatching a request and prevent duplicate submits."""
    if is_in_flight:
        return (
            True,
            _format_status_banner("SpeakMate is thinking..."),
            _format_error_banner(""),
            gr.update(interactive=False),
        )

    if not (user_message or "").strip():
        return (
            False,
            _format_status_banner(""),
            _format_error_banner("Please type a message before sending."),
            gr.update(interactive=True),
        )

    return (
        True,
        _format_status_banner("SpeakMate is thinking..."),
        _format_error_banner(""),
        gr.update(interactive=False),
    )


def begin_text_action(
    user_message: str,
    is_in_flight: bool,
    session_id: str,
    empty_error_message: str = "Please type a message before sending.",
) -> tuple[
    bool,
    int,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """Lock action buttons and capture session epoch before generating an AI reply."""
    epoch = _get_session_epoch(session_id)
    if is_in_flight:
        send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=False)
        return (
            True,
            epoch,
            _format_status_banner("SpeakMate is thinking..."),
            _format_error_banner(""),
            send_u,
            trans_u,
            send_tr_u,
        )

    if not (user_message or "").strip():
        send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
        return (
            False,
            epoch,
            _format_status_banner(""),
            _format_error_banner(empty_error_message),
            send_u,
            trans_u,
            send_tr_u,
        )

    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=False)
    return (
        True,
        epoch,
        _format_status_banner("SpeakMate is thinking..."),
        _format_error_banner(""),
        send_u,
        trans_u,
        send_tr_u,
    )


def begin_transcription(
    audio_input: Any,
    is_in_flight: bool,
    session_id: str,
) -> tuple[
    bool,
    int,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """Validate microphone input presence and lock buttons while transcribing."""
    epoch = _get_session_epoch(session_id)
    if is_in_flight:
        send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=False)
        return (
            True,
            epoch,
            _format_status_banner("Transcribing your speech..."),
            _format_error_banner(""),
            send_u,
            trans_u,
            send_tr_u,
        )

    if audio_input is None or (isinstance(audio_input, str) and not audio_input.strip()):
        send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
        return (
            False,
            epoch,
            _format_status_banner(""),
            _format_error_banner(
                "Please record your voice using the microphone before transcribing."
            ),
            send_u,
            trans_u,
            send_tr_u,
        )

    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=False)
    return (
        True,
        epoch,
        _format_status_banner("Transcribing your speech..."),
        _format_error_banner(""),
        send_u,
        trans_u,
        send_tr_u,
    )


def handle_transcribe_audio(
    audio_input: Any,
    speech_service: GeminiSpeechService | None = None,
    *,
    is_in_flight: bool = False,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Transcribe recorded speech and cache local acoustic + pronunciation analysis."""
    if is_in_flight:
        return "", {}, _format_error_banner("")

    try:
        active_speech = speech_service or _get_services()[1]
        result = active_speech.transcribe_audio(audio_input)
    except (ConfigurationError, SpeechServiceError) as exc:
        return "", {}, _format_error_banner(str(exc))
    except Exception:
        return (
            "",
            {},
            _format_error_banner(
                "An unexpected error occurred during transcription. Please try again."
            ),
        )

    acoustic_dict = (
        asdict(result.acoustic_analysis)
        if result.acoustic_analysis is not None
        else {"available": False, "unavailability_reason": "Acoustic analysis unavailable."}
    )
    pron_dict = (
        asdict(result.pronunciation)
        if result.pronunciation is not None
        else {
            "observations_available": False,
            "observations": [],
            "difficult_words_or_sounds": [],
            "stress_and_rhythm_tips": [],
            "pronunciation_exercise": None,
            "unavailable_reason": UNAVAILABLE_PRONUNCIATION_MSG,
        }
    )

    metadata = {
        "original_transcript": result.transcript,
        "edited_transcript": result.transcript,
        "duration_seconds": result.duration_seconds,
        "model_used": result.model_used,
        "mime_type": result.mime_type,
        "acoustic_analysis": acoustic_dict,
        "pronunciation": pron_dict,
    }
    return result.transcript, metadata, _format_error_banner("")


def handle_user_message(
    user_message: str,
    history: list[dict[str, str]] | None,
    service: GeminiConversationService | None = None,
    *,
    is_in_flight: bool = False,
    empty_error_message: str = "Please type a message before sending.",
) -> tuple[list[dict[str, str]], list[dict[str, str]], str, dict[str, Any]]:
    """Process a student message, update session history, and handle errors cleanly."""
    current_history = list(history or [])
    cleaned_message = (user_message or "").strip()

    if is_in_flight:
        return (
            current_history,
            current_history,
            user_message or "",
            _format_error_banner(""),
        )

    if not cleaned_message:
        return (
            current_history,
            current_history,
            user_message or "",
            _format_error_banner(empty_error_message),
        )

    if (
        current_history
        and current_history[-1].get("role") == "user"
        and current_history[-1].get("content") == cleaned_message
    ):
        return (
            current_history,
            current_history,
            user_message or "",
            _format_error_banner(""),
        )

    try:
        active_service = _get_service(service)
        reply = active_service.generate_reply(cleaned_message, current_history)
    except (ConfigurationError, GeminiServiceError) as exc:
        return (
            current_history,
            current_history,
            cleaned_message,
            _format_error_banner(str(exc)),
        )
    except Exception:
        return (
            current_history,
            current_history,
            cleaned_message,
            _format_error_banner("An unexpected error occurred. Please try again."),
        )

    updated_history = current_history + [
        {"role": "user", "content": cleaned_message},
        {"role": "assistant", "content": reply},
    ]
    return (
        updated_history,
        updated_history,
        "",
        _format_error_banner(""),
    )


def handle_send_transcript(
    transcript_text: str,
    history: list[dict[str, str]] | None,
    speech_metadata: dict[str, Any] | None,
    service: GeminiConversationService | None = None,
    *,
    is_in_flight: bool = False,
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    str,
    Any,
    dict[str, Any],
    dict[str, Any],
]:
    """Send an edited or original transcript through the shared conversation pipeline."""
    updated_meta = dict(speech_metadata or {})
    cleaned_transcript = (transcript_text or "").strip()
    if cleaned_transcript and "original_transcript" in updated_meta:
        updated_meta["edited_transcript"] = cleaned_transcript

    new_hist, chatbot_val, next_transcript, err_upd = handle_user_message(
        transcript_text,
        history,
        service=service,
        is_in_flight=is_in_flight,
        empty_error_message=(
            "Please transcribe an audio recording or enter a transcript before sending."
        ),
    )

    succeeded = len(new_hist) > len(history or [])
    next_audio = None if succeeded else gr.skip()
    next_meta = updated_meta if succeeded else dict(speech_metadata or {})
    return new_hist, chatbot_val, next_transcript, next_audio, next_meta, err_upd


def handle_turn_with_feedback(
    user_message: str,
    history: list[dict[str, str]] | None,
    *,
    is_spoken: bool = False,
    speech_metadata: dict[str, Any] | None = None,
    feedback_state: dict[str, Any] | None = None,
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
    practice_mode: str = DEFAULT_PRACTICE_MODE,
    learning_memory_summary: str = "",
    is_in_flight: bool = False,
    empty_error_message: str = "Please type a message before sending.",
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    str,
    Any,
    dict[str, Any],
    dict[str, Any],
    Any,
    Any,
    Any,
    Any,
    Any,
    dict[str, Any],
]:
    """Run one combined conversation + feedback turn, preserving state on failures."""
    current_history = list(history or [])
    current_meta = dict(speech_metadata or {})
    current_feedback = dict(feedback_state or {})
    cleaned_message = (user_message or "").strip()

    if is_in_flight:
        return (
            current_history,
            current_history,
            user_message or "",
            gr.skip(),
            current_meta,
            current_feedback,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_error_banner(""),
        )

    if not cleaned_message:
        return (
            current_history,
            current_history,
            user_message or "",
            gr.skip(),
            current_meta,
            current_feedback,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_error_banner(empty_error_message),
        )

    if (
        current_history
        and current_history[-1].get("role") == "user"
        and current_history[-1].get("content") == cleaned_message
    ):
        return (
            current_history,
            current_history,
            user_message or "",
            gr.skip(),
            current_meta,
            current_feedback,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_error_banner(""),
        )

    original_transcript = (
        current_meta.get("original_transcript") if is_spoken else None
    )
    duration_seconds = (
        current_meta.get("duration_seconds") if is_spoken else None
    )

    try:
        active_fb = _get_feedback_service(
            feedback_service=feedback_service,
            conversation_service=conversation_service,
        )
        turn_result = active_fb.generate_turn_feedback(
            cleaned_message,
            current_history,
            is_spoken=is_spoken,
            original_transcript=original_transcript,
            recording_duration_seconds=duration_seconds,
            practice_mode=practice_mode,
            learning_memory_summary=learning_memory_summary,
        )
    except (ConfigurationError, GeminiServiceError) as exc:
        return (
            current_history,
            current_history,
            cleaned_message,
            gr.skip(),
            current_meta,
            current_feedback,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_error_banner(str(exc)),
        )
    except Exception:
        return (
            current_history,
            current_history,
            cleaned_message,
            gr.skip(),
            current_meta,
            current_feedback,
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_error_banner("An unexpected error occurred. Please try again."),
        )

    updated_history = current_history + [
        {"role": "user", "content": cleaned_message},
        {"role": "assistant", "content": turn_result.structured.conversation_reply},
    ]
    next_meta = dict(current_meta)
    if is_spoken and "original_transcript" in next_meta:
        next_meta["edited_transcript"] = cleaned_message
    next_audio = None if is_spoken else gr.skip()

    (
        next_fb_state,
        grammar_md,
        vocab_md,
        speech_group_upd,
        speech_md,
        improvement_md,
    ) = _build_feedback_ui_payload(turn_result)

    if is_spoken:
        next_fb_state["pronunciation"] = dict(current_meta.get("pronunciation") or {})
        next_fb_state["acoustic_analysis"] = dict(
            current_meta.get("acoustic_analysis") or {}
        )
    else:
        next_fb_state["pronunciation"] = {}
        next_fb_state["acoustic_analysis"] = {}

    return (
        updated_history,
        updated_history,
        "",
        next_audio,
        next_meta,
        next_fb_state,
        grammar_md,
        vocab_md,
        speech_group_upd,
        speech_md,
        improvement_md,
        _format_error_banner(""),
    )


def execute_text_step(
    msg: str,
    hist: list[dict[str, str]],
    started: bool,
    session_id: str,
    request_epoch: int,
    *,
    service: GeminiConversationService | None = None,
):
    """Run typed chat turn with guaranteed UI state restoration and stale-epoch guard."""
    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
    if not started:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
        )

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=chat")
        return tuple(gr.skip() for _ in range(9))

    try:
        new_hist, chatbot_val, input_val, err_upd = handle_user_message(
            msg, hist, service=service, is_in_flight=False
        )
    except Exception:
        logger.exception("ui_unexpected_callback_error operation=chat")
        new_hist = list(hist or [])
        chatbot_val = new_hist
        input_val = (msg or "").strip()
        err_upd = _format_error_banner("An unexpected error occurred. Please try again.")

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=chat")
        return tuple(gr.skip() for _ in range(9))

    logger.info("ui_state_released operation=chat")
    return (
        new_hist,
        chatbot_val,
        input_val,
        err_upd,
        _format_status_banner(""),
        False,
        send_u,
        trans_u,
        send_tr_u,
    )


def execute_text_with_feedback_step(
    msg: str,
    hist: list[dict[str, str]],
    feedback_state: dict[str, Any],
    started: bool,
    session_id: str,
    request_epoch: int,
    *,
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
):
    """Run typed chat + feedback turn with guaranteed UI release and stale-epoch guard."""
    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
    if not started:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
        )

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=chat_feedback")
        return tuple(gr.skip() for _ in range(15))

    try:
        (
            new_hist,
            chatbot_val,
            next_msg,
            _,
            _,
            next_fb_state,
            grammar_md,
            vocab_md,
            speech_group_upd,
            speech_md,
            improvement_md,
            err_upd,
        ) = handle_turn_with_feedback(
            msg,
            hist,
            is_spoken=False,
            speech_metadata={},
            feedback_state=feedback_state,
            feedback_service=feedback_service,
            conversation_service=conversation_service,
            is_in_flight=False,
            empty_error_message="Please type a message before sending.",
        )
    except Exception:
        logger.exception("ui_unexpected_callback_error operation=chat_feedback")
        new_hist = list(hist or [])
        chatbot_val = new_hist
        next_msg = (msg or "").strip()
        next_fb_state = dict(feedback_state or {})
        grammar_md = gr.skip()
        vocab_md = gr.skip()
        speech_group_upd = gr.skip()
        speech_md = gr.skip()
        improvement_md = gr.skip()
        err_upd = _format_error_banner("An unexpected error occurred. Please try again.")

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=chat_feedback")
        return tuple(gr.skip() for _ in range(15))

    logger.info("ui_state_released operation=chat_feedback")
    return (
        new_hist,
        chatbot_val,
        next_msg,
        next_fb_state,
        grammar_md,
        vocab_md,
        speech_group_upd,
        speech_md,
        improvement_md,
        err_upd,
        _format_status_banner(""),
        False,
        send_u,
        trans_u,
        send_tr_u,
    )


def execute_text_with_phase6_step(
    msg: str,
    hist: list[dict[str, str]],
    feedback_state: dict[str, Any],
    started: bool,
    session_id: str,
    request_epoch: int,
    *,
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
    practice_mode: str = DEFAULT_PRACTICE_MODE,
    learning_memory_summary: str = "",
):
    """Typed chat + feedback step that clears and hides stale audio/pronunciation panels."""
    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
    if not started:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
        )

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=chat_phase7")
        return tuple(gr.skip() for _ in range(17))

    try:
        (
            new_hist,
            chatbot_val,
            next_msg,
            _,
            _,
            next_fb_state,
            grammar_md,
            vocab_md,
            speech_group_upd,
            speech_md,
            improvement_md,
            err_upd,
        ) = handle_turn_with_feedback(
            msg,
            hist,
            is_spoken=False,
            speech_metadata={},
            feedback_state=feedback_state,
            feedback_service=feedback_service,
            conversation_service=conversation_service,
            practice_mode=practice_mode,
            learning_memory_summary=learning_memory_summary,
            is_in_flight=False,
            empty_error_message="Please type a message before sending.",
        )
    except Exception:
        logger.exception("ui_unexpected_callback_error operation=chat_phase7")
        new_hist = list(hist or [])
        chatbot_val = new_hist
        next_msg = (msg or "").strip()
        next_fb_state = dict(feedback_state or {})
        grammar_md = gr.skip()
        vocab_md = gr.skip()
        speech_group_upd = gr.skip()
        speech_md = gr.skip()
        improvement_md = gr.skip()
        err_upd = _format_error_banner("An unexpected error occurred. Please try again.")

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=chat_phase7")
        return tuple(gr.skip() for _ in range(17))

    succeeded = not bool(isinstance(err_upd, dict) and err_upd.get("visible"))
    pron_group_upd = gr.update(visible=False) if succeeded else gr.skip()
    pron_md = EMPTY_PRONUNCIATION_FLUENCY_MD if succeeded else gr.skip()
    logger.info("ui_state_released operation=chat_phase7")
    return (
        new_hist,
        chatbot_val,
        next_msg,
        next_fb_state,
        grammar_md,
        vocab_md,
        speech_group_upd,
        speech_md,
        improvement_md,
        pron_group_upd,
        pron_md,
        err_upd,
        _format_status_banner(""),
        False,
        send_u,
        trans_u,
        send_tr_u,
    )


def execute_transcribe_step(
    audio: Any,
    started: bool,
    session_id: str,
    request_epoch: int,
    *,
    speech_service: GeminiSpeechService | None = None,
):
    """Run transcription step with guaranteed UI release and stale-epoch protection."""
    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
    if not started:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
        )

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=transcription")
        return tuple(gr.skip() for _ in range(8))

    try:
        transcript, metadata, err_upd = handle_transcribe_audio(
            audio, speech_service=speech_service, is_in_flight=False
        )
    except Exception:
        logger.exception("ui_unexpected_callback_error operation=transcription")
        transcript = ""
        metadata = {}
        err_upd = _format_error_banner(
            "An unexpected error occurred during transcription. Please try again."
        )

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=transcription")
        return tuple(gr.skip() for _ in range(8))

    logger.info("ui_state_released operation=transcription")
    return (
        transcript,
        metadata,
        err_upd,
        _format_status_banner(""),
        False,
        send_u,
        trans_u,
        send_tr_u,
    )


def execute_send_transcript_step(
    transcript_text: str,
    hist: list[dict[str, str]],
    speech_meta: dict[str, Any],
    started: bool,
    session_id: str,
    request_epoch: int,
    *,
    service: GeminiConversationService | None = None,
):
    """Run send-transcript step with guaranteed UI release and stale-epoch protection."""
    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
    if not started:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
        )

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=send_transcript")
        return tuple(gr.skip() for _ in range(11))

    try:
        (
            new_hist,
            chatbot_val,
            next_transcript,
            next_audio,
            next_meta,
            err_upd,
        ) = handle_send_transcript(
            transcript_text,
            hist,
            speech_meta,
            service=service,
            is_in_flight=False,
        )
    except Exception:
        logger.exception("ui_unexpected_callback_error operation=send_transcript")
        new_hist = list(hist or [])
        chatbot_val = new_hist
        next_transcript = (transcript_text or "").strip()
        next_audio = gr.skip()
        next_meta = dict(speech_meta or {})
        err_upd = _format_error_banner("An unexpected error occurred. Please try again.")

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=send_transcript")
        return tuple(gr.skip() for _ in range(11))

    logger.info("ui_state_released operation=send_transcript")
    return (
        new_hist,
        chatbot_val,
        next_transcript,
        next_audio,
        next_meta,
        err_upd,
        _format_status_banner(""),
        False,
        send_u,
        trans_u,
        send_tr_u,
    )


def execute_send_transcript_with_feedback_step(
    transcript_text: str,
    hist: list[dict[str, str]],
    speech_meta: dict[str, Any],
    feedback_state: dict[str, Any],
    started: bool,
    session_id: str,
    request_epoch: int,
    *,
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
):
    """Run spoken-transcript turn + feedback with UI recovery and stale-epoch guard."""
    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
    if not started:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
        )

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=send_transcript_feedback")
        return tuple(gr.skip() for _ in range(17))

    try:
        (
            new_hist,
            chatbot_val,
            next_transcript,
            next_audio,
            next_meta,
            next_fb_state,
            grammar_md,
            vocab_md,
            speech_group_upd,
            speech_md,
            improvement_md,
            err_upd,
        ) = handle_turn_with_feedback(
            transcript_text,
            hist,
            is_spoken=True,
            speech_metadata=speech_meta,
            feedback_state=feedback_state,
            feedback_service=feedback_service,
            conversation_service=conversation_service,
            is_in_flight=False,
            empty_error_message=(
                "Please transcribe an audio recording or enter a transcript before sending."
            ),
        )
    except Exception:
        logger.exception("ui_unexpected_callback_error operation=send_transcript_feedback")
        new_hist = list(hist or [])
        chatbot_val = new_hist
        next_transcript = (transcript_text or "").strip()
        next_audio = gr.skip()
        next_meta = dict(speech_meta or {})
        next_fb_state = dict(feedback_state or {})
        grammar_md = gr.skip()
        vocab_md = gr.skip()
        speech_group_upd = gr.skip()
        speech_md = gr.skip()
        improvement_md = gr.skip()
        err_upd = _format_error_banner("An unexpected error occurred. Please try again.")

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=send_transcript_feedback")
        return tuple(gr.skip() for _ in range(17))

    logger.info("ui_state_released operation=send_transcript_feedback")
    return (
        new_hist,
        chatbot_val,
        next_transcript,
        next_audio,
        next_meta,
        next_fb_state,
        grammar_md,
        vocab_md,
        speech_group_upd,
        speech_md,
        improvement_md,
        err_upd,
        _format_status_banner(""),
        False,
        send_u,
        trans_u,
        send_tr_u,
    )


def execute_send_transcript_with_phase6_step(
    transcript_text: str,
    hist: list[dict[str, str]],
    speech_meta: dict[str, Any],
    feedback_state: dict[str, Any],
    started: bool,
    session_id: str,
    request_epoch: int,
    *,
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
    practice_mode: str = DEFAULT_PRACTICE_MODE,
    learning_memory_summary: str = "",
):
    """Spoken-transcript turn + Phase 6 Pronunciation & Acoustic Fluency dashboard update."""
    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
    if not started:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
        )

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=send_transcript_phase7")
        return tuple(gr.skip() for _ in range(19))

    try:
        (
            new_hist,
            chatbot_val,
            next_transcript,
            next_audio,
            next_meta,
            next_fb_state,
            grammar_md,
            vocab_md,
            speech_group_upd,
            speech_md,
            improvement_md,
            err_upd,
        ) = handle_turn_with_feedback(
            transcript_text,
            hist,
            is_spoken=True,
            speech_metadata=speech_meta,
            feedback_state=feedback_state,
            feedback_service=feedback_service,
            conversation_service=conversation_service,
            practice_mode=practice_mode,
            learning_memory_summary=learning_memory_summary,
            is_in_flight=False,
            empty_error_message=(
                "Please transcribe an audio recording or enter a transcript before sending."
            ),
        )
    except Exception:
        logger.exception("ui_unexpected_callback_error operation=send_transcript_phase7")
        new_hist = list(hist or [])
        chatbot_val = new_hist
        next_transcript = (transcript_text or "").strip()
        next_audio = gr.skip()
        next_meta = dict(speech_meta or {})
        next_fb_state = dict(feedback_state or {})
        grammar_md = gr.skip()
        vocab_md = gr.skip()
        speech_group_upd = gr.skip()
        speech_md = gr.skip()
        improvement_md = gr.skip()
        err_upd = _format_error_banner("An unexpected error occurred. Please try again.")

    if _get_session_epoch(session_id) != request_epoch:
        logger.info("ui_stale_request_discarded operation=send_transcript_phase7")
        return tuple(gr.skip() for _ in range(19))

    succeeded = not bool(isinstance(err_upd, dict) and err_upd.get("visible"))
    if succeeded and isinstance(next_fb_state, dict):
        pron_group_upd = gr.update(visible=True)
        pron_md = render_pronunciation_fluency_markdown(
            next_meta,
            next_fb_state.get("speech_analysis"),
        )
    else:
        pron_group_upd = gr.skip()
        pron_md = gr.skip()

    logger.info("ui_state_released operation=send_transcript_phase7")
    return (
        new_hist,
        chatbot_val,
        next_transcript,
        next_audio,
        next_meta,
        next_fb_state,
        grammar_md,
        vocab_md,
        speech_group_upd,
        speech_md,
        improvement_md,
        pron_group_upd,
        pron_md,
        err_upd,
        _format_status_banner(""),
        False,
        send_u,
        trans_u,
        send_tr_u,
    )


def clear_recording() -> tuple[None, str, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Clear current microphone audio and transcript without clearing chat history."""
    return (
        None,
        "",
        {},
        _format_error_banner(""),
        _format_status_banner(""),
    )


def clear_recording_with_phase6():
    """Clear current recording, transcript, cached audio metadata, and audio panel."""
    audio_val, tr_val, meta_val, err_upd, status_upd = clear_recording()
    return (
        audio_val,
        tr_val,
        meta_val,
        gr.update(visible=False),
        EMPTY_PRONUNCIATION_FLUENCY_MD,
        err_upd,
        status_upd,
    )


def reset_conversation(
    session_id: str = "",
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    str,
    None,
    str,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    bool,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """Clear conversation, speech inputs, states, and invalidate in-flight requests."""
    _bump_session_epoch(session_id)
    send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
    logger.info("ui_state_released operation=reset")
    return (
        [],
        [],
        "",
        None,
        "",
        {},
        _format_error_banner(""),
        _format_status_banner(""),
        False,
        send_u,
        trans_u,
        send_tr_u,
    )


def reset_conversation_with_feedback(session_id: str = ""):
    """Reset conversation, speech inputs, feedback state/panels, and session epoch."""
    (
        hist,
        chatbot_val,
        msg,
        audio,
        tr,
        meta,
        err_upd,
        status_upd,
        in_flight,
        send_u,
        trans_u,
        send_tr_u,
    ) = reset_conversation(session_id)
    return (
        hist,
        chatbot_val,
        msg,
        audio,
        tr,
        meta,
        {},
        EMPTY_GRAMMAR_MD,
        EMPTY_VOCAB_MD,
        gr.update(visible=False),
        EMPTY_SPEECH_MD,
        EMPTY_IMPROVEMENT_MD,
        err_upd,
        status_upd,
        in_flight,
        send_u,
        trans_u,
        send_tr_u,
    )


def reset_conversation_with_phase6(session_id: str = ""):
    """Reset conversation, speech inputs, feedback panels, and Phase 6 audio dashboard."""
    base = reset_conversation_with_feedback(session_id)
    return (
        *base[:12],
        gr.update(visible=False),
        EMPTY_PRONUNCIATION_FLUENCY_MD,
        *base[12:],
    )


def _fresh_mode_outputs(mode_name: str, session_id: str = ""):
    """Return a clean 27-item reset payload initialized with the target mode's opening."""
    resolved = get_practice_mode(mode_name).name
    opening = get_opening_history(resolved)
    base = reset_conversation_with_phase6(session_id)
    cleared_epoch = _get_session_epoch(session_id)
    # base[0..1] are empty history/chatbot; base[2..19] are message_input..send_transcript_button (18 items).
    result = (
        resolved,                             # 0: active_mode_state
        "",                                   # 1: pending_mode_state
        resolved,                             # 2: mode_dropdown
        render_mode_info_markdown(resolved),  # 3: mode_info_md
        gr.update(visible=False),             # 4: mode_switch_group
        "",                                   # 5: mode_switch_prompt_md
        opening,                              # 6: session_history
        opening,                              # 7: chatbot
        *base[2:],                            # 8..25: message_input..send_transcript_button
        empty_tts_payload(cleared_epoch),     # 26: tts_payload_box
    )
    return result


def execute_text_with_phase8_step(
    msg: str,
    hist: list[dict[str, str]],
    feedback_state: dict[str, Any],
    started: bool,
    session_id: str,
    request_epoch: int,
    *,
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
    practice_mode: str = DEFAULT_PRACTICE_MODE,
    learning_memory_summary: str = "",
):
    """Typed chat + feedback + safe conversational TTS payload update (18 outputs)."""
    base = execute_text_with_phase6_step(
        msg,
        hist,
        feedback_state,
        started,
        session_id,
        request_epoch,
        feedback_service=feedback_service,
        conversation_service=conversation_service,
        practice_mode=practice_mode,
        learning_memory_summary=learning_memory_summary,
    )
    if base[0] is gr.skip() and base[13] is gr.skip():
        return tuple(gr.skip() for _ in range(len(SEND_TEXT_OUTPUT_KEYS)))

    err_upd = base[11]
    succeeded = (
        isinstance(base[0], list)
        and len(base[0]) > len(hist or [])
        and not bool(isinstance(err_upd, dict) and err_upd.get("visible"))
    )
    if succeeded and base[0] and base[0][-1].get("role") == "assistant":
        tts_payload = build_tts_payload(
            base[0][-1].get("content", ""),
            should_play=True,
            epoch=request_epoch,
            mode=practice_mode,
        )
    else:
        tts_payload = gr.skip()

    return (*base, tts_payload)


def execute_send_transcript_with_phase8_step(
    transcript_text: str,
    hist: list[dict[str, str]],
    speech_meta: dict[str, Any],
    feedback_state: dict[str, Any],
    started: bool,
    session_id: str,
    request_epoch: int,
    *,
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
    practice_mode: str = DEFAULT_PRACTICE_MODE,
    learning_memory_summary: str = "",
):
    """Spoken transcript + feedback + safe conversational TTS payload update (20 outputs)."""
    base = execute_send_transcript_with_phase6_step(
        transcript_text,
        hist,
        speech_meta,
        feedback_state,
        started,
        session_id,
        request_epoch,
        feedback_service=feedback_service,
        conversation_service=conversation_service,
        practice_mode=practice_mode,
        learning_memory_summary=learning_memory_summary,
    )
    if base[0] is gr.skip() and base[15] is gr.skip():
        return tuple(gr.skip() for _ in range(len(SEND_TRANSCRIPT_OUTPUT_KEYS)))

    err_upd = base[13]
    succeeded = (
        isinstance(base[0], list)
        and len(base[0]) > len(hist or [])
        and not bool(isinstance(err_upd, dict) and err_upd.get("visible"))
    )
    if succeeded and base[0] and base[0][-1].get("role") == "assistant":
        tts_payload = build_tts_payload(
            base[0][-1].get("content", ""),
            should_play=True,
            epoch=request_epoch,
            mode=practice_mode,
        )
    else:
        tts_payload = gr.skip()

    return (*base, tts_payload)


def _mode_controls_only_outputs(
    *,
    active_mode: str,
    pending_mode: str,
    dropdown_value: Any,
    mode_info_value: Any,
    switch_group_visible: bool,
    switch_prompt: str,
) -> tuple[Any, ...]:
    """Return a 26-item mode_reset_outputs tuple updating only the 6 mode controls."""
    skip_tail_count = len(MODE_RESET_OUTPUT_KEYS) - 6
    return (
        active_mode,
        pending_mode,
        dropdown_value,
        mode_info_value,
        gr.update(visible=switch_group_visible),
        switch_prompt,
        *(gr.skip() for _ in range(skip_tail_count)),
    )


def handle_mode_select(
    selected_mode: str,
    active_mode: str,
    history: list[dict[str, str]] | None,
    transcript_text: str | None = "",
    audio_input: Any = None,
    session_id: str = "",
):
    """Switch practice mode immediately if idle, or request confirmation before clearing."""
    resolved_active = get_practice_mode(active_mode).name
    cleaned_selected = (selected_mode or "").strip()

    # Invalid or unexpected mode value: revert dropdown safely without clearing session.
    if cleaned_selected not in PRACTICE_MODES:
        return _mode_controls_only_outputs(
            active_mode=resolved_active,
            pending_mode="",
            dropdown_value=resolved_active,
            mode_info_value=gr.skip(),
            switch_group_visible=False,
            switch_prompt="",
        )

    resolved_selected = PRACTICE_MODES[cleaned_selected].name

    if resolved_selected == resolved_active:
        return _mode_controls_only_outputs(
            active_mode=resolved_active,
            pending_mode="",
            dropdown_value=gr.skip(),
            mode_info_value=gr.skip(),
            switch_group_visible=False,
            switch_prompt="",
        )

    if not has_active_session_data(history, transcript_text, audio_input):
        return _fresh_mode_outputs(resolved_selected, session_id)

    prompt = (
        f"**Confirm Mode Switch:** Switching from **{_escape_md_text(resolved_active)}** "
        f"to **{_escape_md_text(resolved_selected)}** will clear your current conversation "
        "history, recording, and feedback so earlier context does not contaminate the new mode."
    )
    return _mode_controls_only_outputs(
        active_mode=resolved_active,
        pending_mode=resolved_selected,
        dropdown_value=gr.skip(),
        mode_info_value=gr.skip(),
        switch_group_visible=True,
        switch_prompt=prompt,
    )


def confirm_mode_switch(
    pending_mode: str,
    active_mode: str,
    session_id: str = "",
):
    """Confirm mode switch, bump session epoch, and start fresh in the selected mode."""
    cleaned_pending = (pending_mode or "").strip()
    target_mode = (
        PRACTICE_MODES[cleaned_pending].name
        if cleaned_pending in PRACTICE_MODES
        else get_practice_mode(active_mode).name
    )
    return _fresh_mode_outputs(target_mode, session_id)


def cancel_mode_switch(active_mode: str):
    """Cancel pending mode switch, restore selector value, and keep existing state."""
    resolved_active = get_practice_mode(active_mode).name
    return (
        resolved_active,
        "",
        resolved_active,
        gr.update(visible=False),
        "",
    )


def reset_conversation_with_phase7(
    session_id: str = "",
    active_mode: str = DEFAULT_PRACTICE_MODE,
):
    """Reset conversation in the active practice mode and clear any pending switch."""
    return _fresh_mode_outputs(active_mode, session_id)


def render_account_banner_markdown(session: AuthSession) -> str:
    """Render an HTML-escaped status badge identifying the signed-in student or guest."""
    if session.is_authenticated:
        safe_display = _escape_md_text(session.display_name)
        safe_username = _escape_md_text(session.username or "")
        return (
            f"**Signed in as:** {safe_display} (`@{safe_username}`) — "
            "Persistent mode history, learning memory, and My Progress active."
        )
    return (
        "**Guest Mode:** Practicing without an account — "
        "temporary per-mode session only (conversations and audio are never saved to SQLite)."
    )


def _has_unsent_inputs(
    message_text: str | None = "",
    transcript_text: str | None = "",
    audio_input: Any = None,
) -> bool:
    """Return True when the workspace has an unsent typed draft, transcript, or recording."""
    has_draft = bool((message_text or "").strip())
    has_transcript = bool((transcript_text or "").strip())
    has_audio = audio_input is not None and (
        not isinstance(audio_input, str) or bool(audio_input.strip())
    )
    return has_draft or has_transcript or has_audio


def _reconstruct_turn_result_from_feedback_state(
    fb_state: dict[str, Any],
    assistant_reply: str,
    *,
    practice_mode: str,
) -> TurnFeedbackResult:
    """Rebuild TurnFeedbackResult cleanly from validated UI feedback_state for DB saving."""
    structured_raw = dict(fb_state.get("structured") or {})
    structured_raw["conversation_reply"] = assistant_reply
    structured = StructuredTutorResponse.model_validate(structured_raw)
    sa_raw = dict(fb_state.get("speech_analysis") or {})
    speech_analysis = SpeechAnalysisResult(
        is_speech=bool(sa_raw.get("is_speech")),
        assessed_text=str(fb_state.get("assessed_text") or ""),
        word_count=int(sa_raw.get("word_count") or 0),
        duration_seconds=sa_raw.get("duration_seconds"),
        estimated_wpm=sa_raw.get("estimated_wpm"),
        filler_count=int(sa_raw.get("filler_count") or 0),
        filler_frequencies=dict(sa_raw.get("filler_frequencies") or {}),
        repeated_words=list(sa_raw.get("repeated_words") or []),
        repetition_events=int(sa_raw.get("repetition_events") or 0),
        additional_repeated_word_count=int(sa_raw.get("additional_repeated_word_count") or 0),
    )
    return TurnFeedbackResult(
        structured=structured,
        speech_analysis=speech_analysis,
        assessed_text=str(fb_state.get("assessed_text") or ""),
        input_mode=str(fb_state.get("input_mode") or "typed"),
        original_transcript=fb_state.get("original_transcript"),
        model_used=str(fb_state.get("model_used") or ""),
        attempts_made=int(fb_state.get("attempts_made") or 1),
        practice_mode=practice_mode,
        parse_warning=str(fb_state.get("parse_warning") or ""),
    )


def _render_saved_turn_feedback_outputs(
    turn: SavedTurnRecord,
) -> tuple[dict[str, Any], str, str, dict[str, Any], str, str, dict[str, Any], str]:
    """Render saved latest turn feedback safely into feedback panels on restore."""
    fb = dict(turn.feedback or {})
    structured = StructuredTutorResponse.model_validate(
        {
            "conversation_reply": turn.assistant_reply,
            "grammar_corrections": fb.get("grammar_corrections") or [],
            "corrected_sentence": turn.corrected_sentence,
            "vocabulary_suggestions": fb.get("vocabulary_suggestions") or [],
            "fluency_tips": fb.get("fluency_tips") or [],
            "personalized_exercise": fb.get("personalized_exercise"),
            "encouragement": turn.encouragement,
        }
    )
    sm = dict(turn.speech_metrics or {}) if turn.speech_metrics else {}
    speech_analysis = SpeechAnalysisResult(
        is_speech=turn.input_mode == "spoken" and bool(sm),
        assessed_text=turn.original_transcript or turn.user_text,
        word_count=int(sm.get("word_count") or 0),
        duration_seconds=sm.get("recording_duration_seconds"),
        estimated_wpm=sm.get("estimated_wpm"),
        filler_count=int(sm.get("filler_count") or 0),
        filler_frequencies=dict(sm.get("filler_frequencies") or {}),
        repeated_words=list(sm.get("repeated_words") or []),
        repetition_events=int(sm.get("repetition_events") or 0),
        additional_repeated_word_count=int(sm.get("additional_repeated_word_count") or 0),
    )
    turn_result = TurnFeedbackResult(
        structured=structured,
        speech_analysis=speech_analysis,
        assessed_text=turn.user_text,
        input_mode=turn.input_mode,
        original_transcript=turn.original_transcript,
        model_used=turn.model_used,
        attempts_made=1,
        practice_mode=turn.practice_mode,
        parse_warning=turn.parse_warning,
    )
    (
        next_fb_state,
        grammar_md,
        vocab_md,
        speech_group_upd,
        speech_md,
        improvement_md,
    ) = _build_feedback_ui_payload(turn_result)

    if turn.input_mode == "spoken":
        acoustic_ok = bool(sm.get("acoustic_available"))
        acoustic_meta = {
            "available": acoustic_ok,
            "recording_duration_seconds": sm.get("recording_duration_seconds"),
            "active_speech_duration_seconds": sm.get("active_speech_duration_seconds") or 0.0,
            "silence_duration_seconds": sm.get("silence_duration_seconds") or 0.0,
            "internal_pause_count": sm.get("internal_pause_count") or 0,
            "total_internal_pause_duration_seconds": (
                sm.get("total_internal_pause_duration_seconds") or 0.0
            ),
            "average_internal_pause_duration_seconds": (
                sm.get("average_internal_pause_duration_seconds") or 0.0
            ),
            "longest_internal_pause_duration_seconds": (
                sm.get("longest_internal_pause_duration_seconds") or 0.0
            ),
            "speech_activity_ratio": sm.get("speech_activity_ratio"),
            "speech_to_silence_ratio": sm.get("speech_to_silence_ratio"),
            "clipping_detected": bool(sm.get("clipping_detected")),
            "quality_warnings": list(sm.get("quality_warnings") or []),
            "unavailability_reason": (
                ""
                if acoustic_ok
                else "Acoustic waveform details were unavailable for this restored clip."
            ),
        }
        pron_meta = {
            "observations_available": bool(fb.get("observations_available")),
            "observations": list(fb.get("pronunciation_observations") or []),
            "difficult_words_or_sounds": list(fb.get("difficult_words_or_sounds") or []),
            "stress_and_rhythm_tips": list(fb.get("stress_and_rhythm_tips") or []),
            "pronunciation_exercise": fb.get("pronunciation_exercise"),
            "unavailable_reason": UNAVAILABLE_PRONUNCIATION_MSG,
        }
        restored_meta = {
            "duration_seconds": sm.get("recording_duration_seconds"),
            "acoustic_analysis": acoustic_meta,
            "pronunciation": pron_meta,
        }
        next_fb_state["pronunciation"] = pron_meta
        next_fb_state["acoustic_analysis"] = acoustic_meta
        pron_group_upd = gr.update(visible=True)
        pron_md = render_pronunciation_fluency_markdown(
            restored_meta, next_fb_state.get("speech_analysis")
        )
    else:
        next_fb_state["pronunciation"] = {}
        next_fb_state["acoustic_analysis"] = {}
        pron_group_upd = gr.update(visible=False)
        pron_md = EMPTY_PRONUNCIATION_FLUENCY_MD

    return (
        next_fb_state,
        grammar_md,
        vocab_md,
        speech_group_upd,
        speech_md,
        improvement_md,
        pron_group_upd,
        pron_md,
    )


def _build_mode_outputs_for_session(
    mode_name: str,
    session_id: str,
    auth_token: str | None,
    *,
    auth_service: AuthService,
    learning_service: LearningService,
    personal_memory_service: PersonalMemoryService | None = None,
    start_fresh: bool = False,
    explicit_conversation: tuple[Any, list[dict[str, str]], list[SavedTurnRecord]] | None = None,
) -> tuple[Any, ...]:
    """Build 27-item MODE_RESET_OUTPUT_KEYS tuple restoring saved mode chat or personalized greeting."""
    resolved = get_practice_mode(mode_name).name
    fresh = list(_fresh_mode_outputs(resolved, session_id))
    session = auth_service.get_active_session(auth_token, session_id)
    if session is None:
        return tuple(fresh)
    active_pm = _get_personal_memory_service(
        personal_memory_service, auth_service, learning_service
    )

    if start_fresh:
        _set_active_conversation_id(auth_token, resolved, "")
        if session.is_guest:
            with _SESSION_EPOCH_LOCK:
                _GUEST_MODE_HISTORIES.setdefault(auth_token or "", {}).pop(resolved, None)
            is_ret = bool(
                active_pm.list_memories(auth_token, session_id, status="approved")
            )
        else:
            is_ret = learning_service.has_any_saved_history(
                auth_token=auth_token, session_id=session_id
            )
        greeting = active_pm.get_personalized_opening_message(
            auth_token=auth_token,
            session_id=session_id,
            practice_mode=resolved,
            is_returning=is_ret,
        )
        opening = [{"role": "assistant", "content": greeting}]
        fresh[6] = opening
        fresh[7] = opening
        return tuple(fresh)

    if session.is_guest:
        with _SESSION_EPOCH_LOCK:
            guest_hist = list(
                _GUEST_MODE_HISTORIES.get(auth_token or "", {}).get(resolved, [])
            )
        if len(guest_hist) > 1:
            fresh[6] = guest_hist
            fresh[7] = guest_hist
            fresh[21] = _format_status_banner(
                f"Continued your temporary guest {resolved} session."
            )
        else:
            greeting = active_pm.get_personalized_opening_message(
                auth_token=auth_token,
                session_id=session_id,
                practice_mode=resolved,
                is_returning=bool(
                    active_pm.list_memories(auth_token, session_id, status="approved")
                ),
            )
            opening = [{"role": "assistant", "content": greeting}]
            fresh[6] = opening
            fresh[7] = opening
        return tuple(fresh)

    # Registered user: restore explicit conversation or latest saved conversation in target mode.
    try:
        if explicit_conversation is not None:
            summary, hist, turns = explicit_conversation
            conv_id: str | None = summary.conversation_id
        else:
            conv_id, hist, turns = learning_service.load_latest_mode_conversation(
                auth_token=auth_token,
                session_id=session_id,
                practice_mode=resolved,
            )
    except (DatabaseError, AuthorizationError) as exc:
        _set_active_conversation_id(auth_token, resolved, "")
        fresh[20] = _format_error_banner(str(exc))
        return tuple(fresh)

    if conv_id and turns:
        # Restored chat: keep exact stored turns WITHOUT injecting duplicate greetings.
        _set_active_conversation_id(auth_token, resolved, conv_id)
        fresh[6] = hist
        fresh[7] = hist
        (
            fb_state_val,
            grammar_md,
            vocab_md,
            speech_grp,
            speech_md,
            imp_md,
            pron_grp,
            pron_md,
        ) = _render_saved_turn_feedback_outputs(turns[-1])
        fresh[12] = fb_state_val
        fresh[13] = grammar_md
        fresh[14] = vocab_md
        fresh[15] = speech_grp
        fresh[16] = speech_md
        fresh[17] = imp_md
        fresh[18] = pron_grp
        fresh[19] = pron_md
        fresh[21] = _format_status_banner(
            f"Restored your latest {resolved} conversation ({len(turns)} turn(s))."
        )
    else:
        _set_active_conversation_id(auth_token, resolved, "")
        is_ret = learning_service.has_any_saved_history(
            auth_token=auth_token, session_id=session_id
        )
        greeting = active_pm.get_personalized_opening_message(
            auth_token=auth_token,
            session_id=session_id,
            practice_mode=resolved,
            is_returning=is_ret,
        )
        opening = [{"role": "assistant", "content": greeting}]
        fresh[6] = opening
        fresh[7] = opening

    return tuple(fresh)


def _auth_success_outputs(
    session: AuthSession,
    session_id: str,
    status_message: str = "",
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Return full AUTH_TRANSITION_OUTPUT_KEYS tuple on successful login/register/guest."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    active_learning = _get_learning_service(learning_service, active_auth, active_pm)
    # Phase 10A: always open a fresh Everyday Conversation on login/register/guest access.
    # Old conversations are preserved and accessible via "Saved History & My Progress" tab.
    restored_mode = _build_mode_outputs_for_session(
        DEFAULT_PRACTICE_MODE,
        session_id,
        session.token,
        auth_service=active_auth,
        learning_service=active_learning,
        personal_memory_service=active_pm,
        start_fresh=True,
    )
    return (
        session.token,
        gr.update(visible=False),
        gr.update(visible=True),
        render_account_banner_markdown(session),
        _format_error_banner(""),
        _format_status_banner(status_message),
        "",
        "",
        "",
        "",
        "",
        "",
        *restored_mode,
    )


def _auth_failure_outputs(error_message: str) -> tuple[Any, ...]:
    """Return AUTH_TRANSITION_OUTPUT_KEYS failure tuple clearing password inputs."""
    skip_mode = tuple(gr.skip() for _ in range(len(MODE_RESET_OUTPUT_KEYS)))
    return (
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
        _format_error_banner(error_message),
        _format_status_banner(""),
        gr.skip(),
        "",
        gr.skip(),
        gr.skip(),
        "",
        "",
        *skip_mode,
    )


def _logout_outputs(
    session_id: str,
    status_message: str = "You have been logged out cleanly.",
) -> tuple[Any, ...]:
    """Return AUTH_TRANSITION_OUTPUT_KEYS logout tuple clearing all session/practice state."""
    fresh_mode = _fresh_mode_outputs(DEFAULT_PRACTICE_MODE, session_id)
    return (
        "",
        gr.update(visible=True),
        gr.update(visible=False),
        "",
        _format_error_banner(""),
        _format_status_banner(status_message),
        "",
        "",
        "",
        "",
        "",
        "",
        *fresh_mode,
    )


def handle_register_account(
    username: str,
    display_name: str,
    password: str,
    confirm_password: str,
    session_id: str,
    prior_auth_token: str = "",
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Create a student account, start an isolated session, and clear prior state."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    active_learning = _get_learning_service(learning_service, active_auth, active_pm)
    try:
        session = active_auth.register_account(
            username=username,
            display_name=display_name,
            password=password,
            confirm_password=confirm_password,
            session_id=session_id,
        )
    except (AuthError, DatabaseError) as exc:
        return _auth_failure_outputs(str(exc))
    except Exception:
        logger.exception("auth_unexpected_error operation=register")
        return _auth_failure_outputs("Unable to create account right now. Please try again.")

    if prior_auth_token:
        _clear_session_tracking_for_token(prior_auth_token)
        active_pm.clear_guest_state(prior_auth_token)
        active_auth.revoke_session(prior_auth_token)
    return _auth_success_outputs(
        session,
        session_id,
        auth_service=active_auth,
        learning_service=active_learning,
        personal_memory_service=active_pm,
    )


def handle_login_account(
    username: str,
    password: str,
    session_id: str,
    prior_auth_token: str = "",
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Authenticate an existing student account, restore mode history, and clear prior state."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    active_learning = _get_learning_service(learning_service, active_auth, active_pm)
    try:
        session = active_auth.login(
            username=username,
            password=password,
            session_id=session_id,
        )
    except (AuthError, DatabaseError, LoginThrottledError) as exc:
        return _auth_failure_outputs(str(exc))
    except Exception:
        logger.exception("auth_unexpected_error operation=login")
        return _auth_failure_outputs("Unable to log in right now. Please try again.")

    if prior_auth_token:
        _clear_session_tracking_for_token(prior_auth_token)
        active_pm.clear_guest_state(prior_auth_token)
        active_auth.revoke_session(prior_auth_token)
    return _auth_success_outputs(
        session,
        session_id,
        auth_service=active_auth,
        learning_service=active_learning,
        personal_memory_service=active_pm,
    )


def handle_continue_as_guest(
    session_id: str,
    prior_auth_token: str = "",
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Start an isolated temporary guest practice session."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    active_learning = _get_learning_service(learning_service, active_auth, active_pm)
    try:
        if prior_auth_token:
            _clear_session_tracking_for_token(prior_auth_token)
            active_pm.clear_guest_state(prior_auth_token)
            active_auth.revoke_session(prior_auth_token)
        session = active_auth.start_guest_session(session_id)
    except AuthError as exc:
        return _auth_failure_outputs(str(exc))
    except Exception:
        logger.exception("auth_unexpected_error operation=guest")
        return _auth_failure_outputs("Unable to start guest session right now.")

    return _auth_success_outputs(
        session,
        session_id,
        auth_service=active_auth,
        learning_service=active_learning,
        personal_memory_service=active_pm,
    )


def handle_logout_session(
    auth_token: str,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Log out user or guest, revoke server token, bump epoch, and wipe UI state."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    _clear_session_tracking_for_token(auth_token)
    active_pm.clear_guest_state(auth_token)
    active_auth.revoke_session(auth_token)
    return _logout_outputs(session_id)


def issue_cookie_exchange_for_token(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
) -> str:
    """Issue a single-use exchange code only for an active authenticated session."""
    active_auth = _get_auth_service(auth_service)
    sess = active_auth.get_active_session(auth_token, session_id)
    if sess is None or not sess.is_authenticated:
        return ""
    return active_auth.issue_cookie_exchange_code(auth_token)


def handle_restore_session_on_load(
    session_id: str,
    cookie_token: str | None,
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Restore authenticated student + active saved chat on browser refresh via HttpOnly cookie."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    active_learning = _get_learning_service(learning_service, active_auth, active_pm)
    restored = active_auth.restore_session_from_cookie(cookie_token, session_id)
    if restored is None:
        return tuple(gr.skip() for _ in range(12 + len(MODE_RESET_OUTPUT_KEYS)))

    session, saved_mode, saved_conv_id = restored
    resolved_mode = get_practice_mode(saved_mode).name
    explicit_conv = None
    if saved_conv_id:
        try:
            summary, hist, turns = active_learning.load_conversation(
                auth_token=session.token,
                session_id=session_id,
                conversation_id=saved_conv_id,
            )
            resolved_mode = summary.practice_mode
            explicit_conv = (summary, hist, turns)
        except (AuthorizationError, DatabaseError):
            explicit_conv = None

    mode_outputs = _build_mode_outputs_for_session(
        resolved_mode,
        session_id,
        session.token,
        auth_service=active_auth,
        learning_service=active_learning,
        personal_memory_service=active_pm,
        start_fresh=(explicit_conv is None),
        explicit_conversation=explicit_conv,
    )
    return (
        session.token,
        gr.update(visible=False),
        gr.update(visible=True),
        render_account_banner_markdown(session),
        _format_error_banner(""),
        _format_status_banner(""),
        "",
        "",
        "",
        "",
        "",
        "",
        *mode_outputs,
    )


AUTH_REQUIRED_ERROR_MSG = "Please sign in or choose Continue as Guest before practicing."


def begin_guarded_text_action(
    user_message: str,
    is_in_flight: bool,
    session_id: str,
    auth_token: str | None = "",
    *,
    empty_error_message: str = "Please type a message before sending.",
    auth_service: AuthService | None = None,
):
    """Verify active server session before locking UI buttons for text/transcript send."""
    active_auth = _get_auth_service(auth_service)
    if active_auth.get_active_session(auth_token, session_id) is None:
        epoch = _get_session_epoch(session_id)
        send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
        return (
            False,
            epoch,
            _format_status_banner(""),
            _format_error_banner(AUTH_REQUIRED_ERROR_MSG),
            send_u,
            trans_u,
            send_tr_u,
        )
    res = begin_text_action(
        user_message,
        is_in_flight,
        session_id,
        empty_error_message=empty_error_message,
    )
    if res[0] and not is_in_flight:
        _allocate_pending_turn_id(session_id, res[1])
    return res


def begin_guarded_transcription(
    audio_input: Any,
    is_in_flight: bool,
    session_id: str,
    auth_token: str | None = "",
    *,
    auth_service: AuthService | None = None,
):
    """Verify active server session before locking UI buttons for transcription."""
    active_auth = _get_auth_service(auth_service)
    if active_auth.get_active_session(auth_token, session_id) is None:
        epoch = _get_session_epoch(session_id)
        send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
        return (
            False,
            epoch,
            _format_status_banner(""),
            _format_error_banner(AUTH_REQUIRED_ERROR_MSG),
            send_u,
            trans_u,
            send_tr_u,
        )
    return begin_transcription(audio_input, is_in_flight, session_id)


def _extract_candidate_tuples(fb_dict: dict[str, Any]) -> list[tuple[str, str]]:
    structured_raw = fb_dict.get("structured")
    if not isinstance(structured_raw, dict):
        return []
    raw_cands = structured_raw.get("personal_memory_candidates")
    if not isinstance(raw_cands, list):
        return []
    pairs: list[tuple[str, str]] = []
    for item in raw_cands:
        if isinstance(item, dict):
            cat = str(item.get("category") or "").strip()
            fact = str(item.get("fact") or "").strip()
            if cat and fact:
                pairs.append((cat, fact))
    return pairs


def execute_guarded_text_step(
    msg: str,
    hist: list[dict[str, str]],
    feedback_state: dict[str, Any],
    started: bool,
    session_id: str,
    request_epoch: int,
    auth_token: str | None = "",
    *,
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
    practice_mode: str = DEFAULT_PRACTICE_MODE,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
    client_turn_id: str | None = None,
):
    """Enforce session auth, inject personal+learning memory, call Gemini once, persist & extract."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    active_learning = _get_learning_service(learning_service, active_auth, active_pm)
    if not started:
        return execute_text_with_phase8_step(
            msg,
            hist,
            feedback_state,
            started,
            session_id,
            request_epoch,
            feedback_service=feedback_service,
            conversation_service=conversation_service,
            practice_mode=practice_mode,
        )
    if _get_session_epoch(session_id) != request_epoch:
        return tuple(gr.skip() for _ in range(len(SEND_TEXT_OUTPUT_KEYS)))
    session = active_auth.get_active_session(auth_token, session_id)
    if session is None:
        send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_error_banner(AUTH_REQUIRED_ERROR_MSG),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
            gr.skip(),
        )

    effective_turn_id = (client_turn_id or "").strip() or _pop_pending_turn_id(
        session_id, request_epoch
    )
    resolved_mode = get_practice_mode(practice_mode).name
    memory_summary = ""
    try:
        memory_summary = active_learning.build_bounded_memory_prompt_block(
            auth_token=auth_token,
            session_id=session_id,
            current_user_message=(msg or "").strip(),
            practice_mode=resolved_mode,
            history=hist,
        )
    except Exception:
        memory_summary = ""

    result = execute_text_with_phase8_step(
        msg,
        hist,
        feedback_state,
        started,
        session_id,
        request_epoch,
        feedback_service=feedback_service,
        conversation_service=conversation_service,
        practice_mode=resolved_mode,
        learning_memory_summary=memory_summary,
    )
    if (
        _get_session_epoch(session_id) != request_epoch
        or active_auth.get_active_session(auth_token, session_id) is None
    ):
        logger.info("ui_stale_session_discarded operation=chat_phase9b")
        return tuple(gr.skip() for _ in range(len(SEND_TEXT_OUTPUT_KEYS)))

    err_upd = result[11]
    succeeded = (
        isinstance(result[0], list)
        and len(result[0]) > len(hist or [])
        and not bool(isinstance(err_upd, dict) and err_upd.get("visible"))
    )
    if not succeeded:
        return result

    raw_reply = str(result[0][-1].get("content") or "")
    controlled_reply = active_pm.apply_name_usage_control(
        auth_token,
        session_id,
        raw_reply,
        history=hist,
        user_text=(msg or "").strip(),
    )
    if controlled_reply != raw_reply:
        res_mut = list(result)
        updated_hist = list(result[0])
        updated_hist[-1] = {**updated_hist[-1], "content": controlled_reply}
        res_mut[0] = updated_hist
        res_mut[1] = updated_hist
        res_mut[17] = build_tts_payload(
            controlled_reply,
            should_play=True,
            epoch=request_epoch,
            mode=resolved_mode,
        )
        result = tuple(res_mut)

    fb_dict = result[3] if isinstance(result[3], dict) else {}
    saved_turn_id = ""
    db_error_notice: dict[str, Any] | None = None

    if session.is_guest:
        with _SESSION_EPOCH_LOCK:
            _GUEST_MODE_HISTORIES.setdefault(auth_token or "", {})[resolved_mode] = list(
                result[0]
            )
    else:
        try:
            assistant_reply = str(result[0][-1].get("content") or "")
            turn_res = _reconstruct_turn_result_from_feedback_state(
                fb_dict,
                assistant_reply,
                practice_mode=resolved_mode,
            )
            saved = active_learning.save_completed_turn(
                auth_token=auth_token,
                session_id=session_id,
                conversation_id=_get_active_conversation_id(auth_token, resolved_mode)
                or None,
                client_turn_id=effective_turn_id,
                practice_mode=resolved_mode,
                turn_result=turn_res,
                speech_metadata={},
                opening_message=(
                    str(hist[0].get("content") or "").strip()
                    if hist and isinstance(hist[0], dict) and hist[0].get("role") == "assistant"
                    else None
                )
                or None,
            )
            if saved is not None:
                saved_turn_id = saved.turn_id
                _set_active_conversation_id(
                    auth_token, resolved_mode, saved.conversation_id
                )
                active_auth.update_active_context(
                    auth_token,
                    active_mode=resolved_mode,
                    active_conversation_id=saved.conversation_id,
                )
        except DatabaseError:
            logger.exception("db_save_failed operation=chat_phase9b")
            db_error_notice = _format_error_banner(
                "AI reply is shown, but saving to your local database failed. This turn was not saved."
            )

    auto_save_notice = ""
    try:
        active_pm.process_turn_memory_signals(
            auth_token=auth_token,
            session_id=session_id,
            user_text=(msg or "").strip(),
            practice_mode=resolved_mode,
            extracted_candidates=_extract_candidate_tuples(fb_dict),
            source_turn_id=saved_turn_id,
        )
        auto_save_notice = active_pm.consume_auto_save_notice(auth_token)
    except Exception:
        logger.exception("personal_memory_processing_failed operation=chat_phase9b1")

    if db_error_notice is not None or auto_save_notice:
        res_list = list(result)
        if db_error_notice is not None:
            res_list[11] = db_error_notice
        if auto_save_notice:
            res_list[12] = _format_status_banner(auto_save_notice)
        return tuple(res_list)

    return result


def execute_guarded_transcribe_step(
    audio: Any,
    started: bool,
    session_id: str,
    request_epoch: int,
    auth_token: str | None = "",
    *,
    speech_service: GeminiSpeechService | None = None,
    auth_service: AuthService | None = None,
):
    """Enforce server-side session auth before and after audio transcription."""
    active_auth = _get_auth_service(auth_service)
    if not started:
        return execute_transcribe_step(
            audio, started, session_id, request_epoch, speech_service=speech_service
        )
    if _get_session_epoch(session_id) != request_epoch:
        return tuple(gr.skip() for _ in range(len(TRANSCRIBE_OUTPUT_KEYS)))
    if active_auth.get_active_session(auth_token, session_id) is None:
        send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
        return (
            gr.skip(),
            gr.skip(),
            _format_error_banner(AUTH_REQUIRED_ERROR_MSG),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
        )

    result = execute_transcribe_step(
        audio, started, session_id, request_epoch, speech_service=speech_service
    )
    if (
        _get_session_epoch(session_id) != request_epoch
        or active_auth.get_active_session(auth_token, session_id) is None
    ):
        logger.info("ui_stale_session_discarded operation=transcription_phase9b")
        return tuple(gr.skip() for _ in range(len(TRANSCRIBE_OUTPUT_KEYS)))
    return result


def execute_guarded_send_transcript_step(
    transcript_text: str,
    hist: list[dict[str, str]],
    speech_meta: dict[str, Any],
    feedback_state: dict[str, Any],
    started: bool,
    session_id: str,
    request_epoch: int,
    auth_token: str | None = "",
    *,
    feedback_service: GeminiFeedbackService | None = None,
    conversation_service: GeminiConversationService | None = None,
    practice_mode: str = DEFAULT_PRACTICE_MODE,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
    client_turn_id: str | None = None,
):
    """Enforce session auth, inject personal+learning memory, call Gemini once, persist & extract."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    active_learning = _get_learning_service(learning_service, active_auth, active_pm)
    if not started:
        return execute_send_transcript_with_phase8_step(
            transcript_text,
            hist,
            speech_meta,
            feedback_state,
            started,
            session_id,
            request_epoch,
            feedback_service=feedback_service,
            conversation_service=conversation_service,
            practice_mode=practice_mode,
        )
    if _get_session_epoch(session_id) != request_epoch:
        return tuple(gr.skip() for _ in range(len(SEND_TRANSCRIPT_OUTPUT_KEYS)))
    session = active_auth.get_active_session(auth_token, session_id)
    if session is None:
        send_u, trans_u, send_tr_u = _button_interactivity_updates(interactive=True)
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_error_banner(AUTH_REQUIRED_ERROR_MSG),
            _format_status_banner(""),
            False,
            send_u,
            trans_u,
            send_tr_u,
            gr.skip(),
        )

    effective_turn_id = (client_turn_id or "").strip() or _pop_pending_turn_id(
        session_id, request_epoch
    )
    resolved_mode = get_practice_mode(practice_mode).name
    memory_summary = ""
    try:
        memory_summary = active_learning.build_bounded_memory_prompt_block(
            auth_token=auth_token,
            session_id=session_id,
            current_user_message=(transcript_text or "").strip(),
            practice_mode=resolved_mode,
            history=hist,
        )
    except Exception:
        memory_summary = ""

    result = execute_send_transcript_with_phase8_step(
        transcript_text,
        hist,
        speech_meta,
        feedback_state,
        started,
        session_id,
        request_epoch,
        feedback_service=feedback_service,
        conversation_service=conversation_service,
        practice_mode=resolved_mode,
        learning_memory_summary=memory_summary,
    )
    if (
        _get_session_epoch(session_id) != request_epoch
        or active_auth.get_active_session(auth_token, session_id) is None
    ):
        logger.info("ui_stale_session_discarded operation=send_transcript_phase9b")
        return tuple(gr.skip() for _ in range(len(SEND_TRANSCRIPT_OUTPUT_KEYS)))

    err_upd = result[13]
    succeeded = (
        isinstance(result[0], list)
        and len(result[0]) > len(hist or [])
        and not bool(isinstance(err_upd, dict) and err_upd.get("visible"))
    )
    if not succeeded:
        return result

    raw_reply = str(result[0][-1].get("content") or "")
    controlled_reply = active_pm.apply_name_usage_control(
        auth_token,
        session_id,
        raw_reply,
        history=hist,
        user_text=(transcript_text or "").strip(),
    )
    if controlled_reply != raw_reply:
        res_mut = list(result)
        updated_hist = list(result[0])
        updated_hist[-1] = {**updated_hist[-1], "content": controlled_reply}
        res_mut[0] = updated_hist
        res_mut[1] = updated_hist
        res_mut[19] = build_tts_payload(
            controlled_reply,
            should_play=True,
            epoch=request_epoch,
            mode=resolved_mode,
        )
        result = tuple(res_mut)

    fb_dict = result[5] if isinstance(result[5], dict) else {}
    saved_turn_id = ""
    db_error_notice: dict[str, Any] | None = None

    if session.is_guest:
        with _SESSION_EPOCH_LOCK:
            _GUEST_MODE_HISTORIES.setdefault(auth_token or "", {})[resolved_mode] = list(
                result[0]
            )
    else:
        try:
            next_meta = result[4] if isinstance(result[4], dict) else dict(speech_meta or {})
            assistant_reply = str(result[0][-1].get("content") or "")
            turn_res = _reconstruct_turn_result_from_feedback_state(
                fb_dict,
                assistant_reply,
                practice_mode=resolved_mode,
            )
            saved = active_learning.save_completed_turn(
                auth_token=auth_token,
                session_id=session_id,
                conversation_id=_get_active_conversation_id(auth_token, resolved_mode)
                or None,
                client_turn_id=effective_turn_id,
                practice_mode=resolved_mode,
                turn_result=turn_res,
                speech_metadata=next_meta,
                opening_message=(
                    str(hist[0].get("content") or "").strip()
                    if hist and isinstance(hist[0], dict) and hist[0].get("role") == "assistant"
                    else None
                )
                or None,
            )
            if saved is not None:
                saved_turn_id = saved.turn_id
                _set_active_conversation_id(
                    auth_token, resolved_mode, saved.conversation_id
                )
                active_auth.update_active_context(
                    auth_token,
                    active_mode=resolved_mode,
                    active_conversation_id=saved.conversation_id,
                )
        except DatabaseError:
            logger.exception("db_save_failed operation=send_transcript_phase9b")
            db_error_notice = _format_error_banner(
                "AI reply is shown, but saving to your local database failed. This spoken turn was not saved."
            )

    auto_save_notice = ""
    try:
        active_pm.process_turn_memory_signals(
            auth_token=auth_token,
            session_id=session_id,
            user_text=(transcript_text or "").strip(),
            practice_mode=resolved_mode,
            extracted_candidates=_extract_candidate_tuples(fb_dict),
            source_turn_id=saved_turn_id,
        )
        auto_save_notice = active_pm.consume_auto_save_notice(auth_token)
    except Exception:
        logger.exception("personal_memory_processing_failed operation=spoken_phase9b1")

    if db_error_notice is not None or auto_save_notice:
        res_list = list(result)
        if db_error_notice is not None:
            res_list[13] = db_error_notice
        if auto_save_notice:
            res_list[14] = _format_status_banner(auto_save_notice)
        return tuple(res_list)

    return result


def execute_guarded_mode_select(
    selected_mode: str,
    active_mode: str,
    history: list[dict[str, str]] | None,
    transcript_text: str | None = "",
    audio_input: Any = None,
    session_id: str = "",
    auth_token: str | None = "",
    message_text: str | None = "",
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
):
    """Switch practice mode restoring latest mode history, or confirm before discarding unsent input."""
    active_auth = _get_auth_service(auth_service)
    active_learning = _get_learning_service(learning_service, active_auth)
    session = active_auth.get_active_session(auth_token, session_id)
    if session is None:
        return tuple(gr.skip() for _ in range(len(MODE_RESET_OUTPUT_KEYS)))

    resolved_active = get_practice_mode(active_mode).name
    cleaned_selected = (selected_mode or "").strip()

    if cleaned_selected not in PRACTICE_MODES:
        return _mode_controls_only_outputs(
            active_mode=resolved_active,
            pending_mode="",
            dropdown_value=resolved_active,
            mode_info_value=gr.skip(),
            switch_group_visible=False,
            switch_prompt="",
        )

    resolved_selected = PRACTICE_MODES[cleaned_selected].name
    if resolved_selected == resolved_active:
        return _mode_controls_only_outputs(
            active_mode=resolved_active,
            pending_mode="",
            dropdown_value=gr.skip(),
            mode_info_value=gr.skip(),
            switch_group_visible=False,
            switch_prompt="",
        )

    if session.is_guest and history is not None:
        with _SESSION_EPOCH_LOCK:
            _GUEST_MODE_HISTORIES.setdefault(auth_token or "", {})[resolved_active] = list(
                history
            )

    if _has_unsent_inputs(message_text, transcript_text, audio_input):
        prompt = (
            f"**Confirm Mode Switch:** You have an unsent recording, transcript, or draft message. "
            f"Switching from **{_escape_md_text(resolved_active)}** to "
            f"**{_escape_md_text(resolved_selected)}** will discard unsent inputs and clear active "
            "voice playback (completed registered turns remain saved)."
        )
        return _mode_controls_only_outputs(
            active_mode=resolved_active,
            pending_mode=resolved_selected,
            dropdown_value=gr.skip(),
            mode_info_value=gr.skip(),
            switch_group_visible=True,
            switch_prompt=prompt,
        )

    # Phase 10A: mode switch always starts a fresh conversation.
    # Previous conversations in the target mode remain saved in "Saved History & My Progress".
    if session.is_authenticated:
        active_auth.update_active_context(
            auth_token, active_mode=resolved_selected, active_conversation_id=""
        )
    return _build_mode_outputs_for_session(
        resolved_selected,
        session_id,
        auth_token,
        auth_service=active_auth,
        learning_service=active_learning,
        start_fresh=True,
    )


def execute_guarded_confirm_mode_switch(
    pending_mode: str,
    active_mode: str,
    session_id: str = "",
    auth_token: str | None = "",
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
):
    """Confirm mode switch, discard unsent draft/recording, and restore target mode history."""
    active_auth = _get_auth_service(auth_service)
    active_learning = _get_learning_service(learning_service, active_auth)
    if active_auth.get_active_session(auth_token, session_id) is None:
        return tuple(gr.skip() for _ in range(len(MODE_RESET_OUTPUT_KEYS)))
    cleaned_pending = (pending_mode or "").strip()
    target_mode = (
        PRACTICE_MODES[cleaned_pending].name
        if cleaned_pending in PRACTICE_MODES
        else get_practice_mode(active_mode).name
    )
    # Phase 10A: confirmed mode switch always starts a fresh conversation.
    active_auth.update_active_context(
        auth_token, active_mode=target_mode, active_conversation_id=""
    )
    return _build_mode_outputs_for_session(
        target_mode,
        session_id,
        auth_token,
        auth_service=active_auth,
        learning_service=active_learning,
        start_fresh=True,
    )


def execute_guarded_cancel_mode_switch(
    active_mode: str,
    session_id: str = "",
    auth_token: str | None = "",
    *,
    auth_service: AuthService | None = None,
):
    """Allow canceling mode switch only for an active server session."""
    active_auth = _get_auth_service(auth_service)
    if active_auth.get_active_session(auth_token, session_id) is None:
        return tuple(gr.skip() for _ in range(len(CANCEL_MODE_SWITCH_OUTPUT_KEYS)))
    return cancel_mode_switch(active_mode)


def execute_guarded_clear_recording(
    session_id: str = "",
    auth_token: str | None = "",
    *,
    auth_service: AuthService | None = None,
):
    """Allow clearing recording only for an active server session."""
    active_auth = _get_auth_service(auth_service)
    if active_auth.get_active_session(auth_token, session_id) is None:
        return tuple(gr.skip() for _ in range(len(CLEAR_RECORDING_OUTPUT_KEYS)))
    return clear_recording_with_phase6()


def execute_guarded_reset(
    session_id: str = "",
    active_mode: str = DEFAULT_PRACTICE_MODE,
    auth_token: str | None = "",
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
):
    """Start a fresh conversation in the active mode without deleting saved history."""
    active_auth = _get_auth_service(auth_service)
    active_learning = _get_learning_service(learning_service, active_auth)
    if active_auth.get_active_session(auth_token, session_id) is None:
        return tuple(gr.skip() for _ in range(len(MODE_RESET_OUTPUT_KEYS)))
    resolved_mode = get_practice_mode(active_mode).name
    active_auth.update_active_context(
        auth_token, active_mode=resolved_mode, active_conversation_id=""
    )
    return _build_mode_outputs_for_session(
        active_mode,
        session_id,
        auth_token,
        auth_service=active_auth,
        learning_service=active_learning,
        start_fresh=True,
    )


def execute_refresh_progress_ui(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    status_message: str = "",
    error_message: str = "",
) -> tuple[Any, ...]:
    """Compute real My Progress dashboard & Saved Conversations list (0 Gemini API calls)."""
    active_auth = _get_auth_service(auth_service)
    active_learning = _get_learning_service(learning_service, active_auth)
    session = active_auth.get_active_session(auth_token, session_id)
    if session is None or session.is_guest:
        return (
            gr.update(choices=[], value=None),
            render_progress_summary_markdown(None, is_guest=True),
            [],
            [],
            [],
            [],
            _format_status_banner(status_message),
            _format_error_banner(error_message),
            gr.update(visible=False),
            "",
            gr.update(visible=False),
        )

    try:
        summary = active_learning.compute_progress_summary(
            auth_token=auth_token, session_id=session_id
        )
    except (DatabaseError, AuthorizationError) as exc:
        return (
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            gr.skip(),
            _format_status_banner(""),
            _format_error_banner(str(exc)),
            gr.update(visible=False),
            "",
            gr.update(visible=False),
        )

    if summary is None:
        return (
            gr.update(choices=[], value=None),
            render_progress_summary_markdown(None, is_guest=True),
            [],
            [],
            [],
            [],
            _format_status_banner(status_message),
            _format_error_banner(error_message),
            gr.update(visible=False),
            "",
            gr.update(visible=False),
        )

    choices, default_val = build_conversation_selector_choices(summary.recent_conversations)
    return (
        gr.update(choices=choices, value=default_val),
        render_progress_summary_markdown(summary, is_guest=False),
        summary.mode_activity_rows,
        summary.spoken_trend_rows,
        summary.grammar_pattern_rows,
        summary.vocab_rows,
        _format_status_banner(status_message),
        _format_error_banner(error_message),
        gr.update(visible=False),
        "",
        gr.update(visible=False),
    )


def handle_resume_saved_conversation(
    selected_conversation_id: str | None,
    session_id: str,
    auth_token: str | None,
    message_text: str | None = "",
    transcript_text: str | None = "",
    audio_input: Any = None,
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
) -> tuple[Any, ...]:
    """Resume a user-owned saved conversation cleanly -> (*mode_reset, hist_status, hist_err)."""
    active_auth = _get_auth_service(auth_service)
    active_learning = _get_learning_service(learning_service, active_auth)
    session = active_auth.get_active_session(auth_token, session_id)
    skip_mode = tuple(gr.skip() for _ in range(len(MODE_RESET_OUTPUT_KEYS)))
    if session is None:
        return (*skip_mode, _format_status_banner(""), _format_error_banner(AUTH_REQUIRED_ERROR_MSG))
    if session.is_guest:
        return (
            *skip_mode,
            _format_status_banner(""),
            _format_error_banner("Guest sessions do not have saved conversations to resume."),
        )

    cleaned_cid = (selected_conversation_id or "").strip()
    if not cleaned_cid:
        return (
            *skip_mode,
            _format_status_banner(""),
            _format_error_banner("Please select a saved conversation to resume."),
        )

    if _has_unsent_inputs(message_text, transcript_text, audio_input):
        return (
            *skip_mode,
            _format_status_banner(""),
            _format_error_banner(
                "You have an unsent draft, transcript, or recording in the Practice tab. "
                "Send or clear it before resuming another conversation."
            ),
        )

    try:
        summary, hist, turns = active_learning.load_conversation(
            auth_token=auth_token,
            session_id=session_id,
            conversation_id=cleaned_cid,
        )
    except (AuthorizationError, DatabaseError) as exc:
        return (*skip_mode, _format_status_banner(""), _format_error_banner(str(exc)))

    mode_outputs = _build_mode_outputs_for_session(
        summary.practice_mode,
        session_id,
        auth_token,
        auth_service=active_auth,
        learning_service=active_learning,
        explicit_conversation=(summary, hist, turns),
    )
    active_auth.update_active_context(
        auth_token,
        active_mode=summary.practice_mode,
        active_conversation_id=summary.conversation_id,
    )
    return (
        *mode_outputs,
        _format_status_banner(
            f"Resumed [{summary.practice_mode}] {summary.title} ({len(turns)} turn(s)). Open the Practice tab to continue."
        ),
        _format_error_banner(""),
    )


def handle_request_delete_conversation(
    selected_conversation_id: str | None,
    session_id: str,
    auth_token: str | None,
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any], dict[str, Any]]:
    """Verify ownership and show explicit confirmation before deleting a conversation."""
    active_auth = _get_auth_service(auth_service)
    active_learning = _get_learning_service(learning_service, active_auth)
    session = active_auth.get_active_session(auth_token, session_id)
    if session is None or session.is_guest:
        return (
            gr.update(visible=False),
            "",
            _format_status_banner(""),
            _format_error_banner("Only signed-in accounts can delete saved conversations."),
        )
    cleaned_cid = (selected_conversation_id or "").strip()
    if not cleaned_cid:
        return (
            gr.update(visible=False),
            "",
            _format_status_banner(""),
            _format_error_banner("Select a saved conversation before clicking Delete."),
        )
    try:
        summary, _, _ = active_learning.load_conversation(
            auth_token=auth_token,
            session_id=session_id,
            conversation_id=cleaned_cid,
        )
    except (AuthorizationError, DatabaseError) as exc:
        return (
            gr.update(visible=False),
            "",
            _format_status_banner(""),
            _format_error_banner(str(exc)),
        )
    prompt = (
        f"**Confirm Permanent Deletion:** Delete saved **{_escape_md_text(summary.practice_mode)}** "
        f"conversation **\"{_escape_md_text(summary.title)}\"** ({summary.turn_count} turn(s))? "
        "This removes its turns, feedback, and derived learning patterns permanently."
    )
    return gr.update(visible=True), prompt, _format_status_banner(""), _format_error_banner("")


def handle_confirm_delete_conversation(
    selected_conversation_id: str | None,
    active_mode: str,
    session_id: str,
    auth_token: str | None,
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
) -> tuple[Any, ...]:
    """Delete confirmed user-owned conversation, recompute memory/progress, and reset if active."""
    active_auth = _get_auth_service(auth_service)
    active_learning = _get_learning_service(learning_service, active_auth)
    session = active_auth.get_active_session(auth_token, session_id)
    skip_mode = tuple(gr.skip() for _ in range(len(MODE_RESET_OUTPUT_KEYS)))
    if session is None or session.is_guest:
        dash = execute_refresh_progress_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            learning_service=active_learning,
            error_message="Only signed-in accounts can delete saved conversations.",
        )
        return (*skip_mode, *dash)

    cleaned_cid = (selected_conversation_id or "").strip()
    active_conv = _get_active_conversation_id(auth_token, active_mode)
    try:
        active_learning.delete_conversation(
            auth_token=auth_token,
            session_id=session_id,
            conversation_id=cleaned_cid,
        )
    except (AuthorizationError, DatabaseError) as exc:
        dash = execute_refresh_progress_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            learning_service=active_learning,
            error_message=str(exc),
        )
        return (*skip_mode, *dash)

    _clear_active_conversation_reference(auth_token, cleaned_cid)
    if active_conv == cleaned_cid:
        # Phase 10A: start fresh after deleting the currently active conversation.
        mode_outputs = _build_mode_outputs_for_session(
            active_mode,
            session_id,
            auth_token,
            auth_service=active_auth,
            learning_service=active_learning,
            start_fresh=True,
        )
    else:
        mode_outputs = skip_mode

    dash = execute_refresh_progress_ui(
        auth_token,
        session_id,
        auth_service=active_auth,
        learning_service=active_learning,
        status_message="Selected conversation deleted and progress updated.",
    )
    return (*mode_outputs, *dash)


def handle_request_rename_conversation(
    selected_conversation_id: str | None,
    session_id: str,
    auth_token: str | None,
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any], dict[str, Any]]:
    """Verify ownership and open rename input pre-filled with the current conversation title."""
    active_auth = _get_auth_service(auth_service)
    active_learning = _get_learning_service(learning_service, active_auth)
    session = active_auth.get_active_session(auth_token, session_id)
    if session is None or session.is_guest:
        return (
            gr.update(visible=False),
            "",
            _format_status_banner(""),
            _format_error_banner("Only signed-in accounts can rename saved conversations."),
        )
    cleaned_cid = (selected_conversation_id or "").strip()
    if not cleaned_cid:
        return (
            gr.update(visible=False),
            "",
            _format_status_banner(""),
            _format_error_banner("Select a saved conversation before clicking Rename."),
        )
    try:
        summary, _, _ = active_learning.load_conversation(
            auth_token=auth_token,
            session_id=session_id,
            conversation_id=cleaned_cid,
        )
    except (AuthorizationError, DatabaseError) as exc:
        return (
            gr.update(visible=False),
            "",
            _format_status_banner(""),
            _format_error_banner(str(exc)),
        )
    return (
        gr.update(visible=True),
        summary.title,
        _format_status_banner(""),
        _format_error_banner(""),
    )


def handle_confirm_rename_conversation(
    selected_conversation_id: str | None,
    new_title: str | None,
    session_id: str,
    auth_token: str | None,
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
) -> tuple[Any, ...]:
    """Rename a user-owned conversation and refresh the sidebar history list."""
    active_auth = _get_auth_service(auth_service)
    active_learning = _get_learning_service(learning_service, active_auth)
    session = active_auth.get_active_session(auth_token, session_id)
    if session is None or session.is_guest:
        dash = execute_refresh_progress_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            learning_service=active_learning,
            error_message="Only signed-in accounts can rename saved conversations.",
        )
        return (gr.update(visible=False), "", *dash)
    cleaned_cid = (selected_conversation_id or "").strip()
    try:
        saved_title = active_learning.rename_conversation(
            auth_token=auth_token,
            session_id=session_id,
            conversation_id=cleaned_cid,
            new_title=new_title or "",
        )
    except (AuthorizationError, DatabaseError) as exc:
        dash = execute_refresh_progress_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            learning_service=active_learning,
            error_message=str(exc),
        )
        return (gr.update(visible=True), gr.skip(), *dash)

    dash = execute_refresh_progress_ui(
        auth_token,
        session_id,
        auth_service=active_auth,
        learning_service=active_learning,
        status_message=f"Renamed conversation to \"{saved_title}\".",
    )
    return (gr.update(visible=False), "", *dash)


def handle_request_delete_all_data(
    session_id: str,
    auth_token: str | None,
    *,
    auth_service: AuthService | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Open explicit confirmation dialog before permanently wiping user learning data."""
    active_auth = _get_auth_service(auth_service)
    session = active_auth.get_active_session(auth_token, session_id)
    if session is None or session.is_guest:
        return (
            gr.update(visible=False),
            _format_status_banner(""),
            _format_error_banner("Only signed-in accounts have saved learning data to delete."),
        )
    return gr.update(visible=True), _format_status_banner(""), _format_error_banner("")


def handle_confirm_delete_all_data(
    active_mode: str,
    session_id: str,
    auth_token: str | None,
    *,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Delete all saved history, metrics, and learning memory while keeping the account."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    active_learning = _get_learning_service(learning_service, active_auth, active_pm)
    session = active_auth.get_active_session(auth_token, session_id)
    skip_mode = tuple(gr.skip() for _ in range(len(MODE_RESET_OUTPUT_KEYS)))
    if session is None or session.is_guest:
        dash = execute_refresh_progress_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            learning_service=active_learning,
            error_message="Only signed-in accounts have saved learning data to delete.",
        )
        return (*skip_mode, *dash)

    try:
        deleted_count = active_learning.delete_all_learning_data(
            auth_token=auth_token, session_id=session_id
        )
    except (AuthorizationError, DatabaseError) as exc:
        dash = execute_refresh_progress_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            learning_service=active_learning,
            error_message=str(exc),
        )
        return (*skip_mode, *dash)

    _clear_session_tracking_for_token(auth_token)
    active_pm.clear_pending_action(auth_token)
    mode_outputs = _build_mode_outputs_for_session(
        active_mode,
        session_id,
        auth_token,
        auth_service=active_auth,
        learning_service=active_learning,
        personal_memory_service=active_pm,
        start_fresh=True,
    )
    dash = execute_refresh_progress_ui(
        auth_token,
        session_id,
        auth_service=active_auth,
        learning_service=active_learning,
        status_message=(
            f"Deleted all saved learning data ({deleted_count} conversation(s)). "
            "Your student account remains active."
        ),
    )
    return (*mode_outputs, *dash)


def execute_refresh_memory_ui(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
    learning_service: LearningService | None = None,
    status_message: str = "",
    error_message: str = "",
    clear_add_input: bool = False,
) -> tuple[Any, ...]:
    """Render My Memory controls and pending confirmation banner (0 Gemini calls)."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    session = active_auth.get_active_session(auth_token, session_id)
    if session is None:
        return (
            gr.update(visible=False),
            "",
            True,
            "### My Memory\n_Sign in or continue as Guest to manage personal memory._",
            [],
            gr.update(choices=[], value=None),
            CATEGORY_LABELS["interest"],
            "",
            _format_status_banner(""),
            _format_error_banner(""),
            gr.update(visible=False),
            "",
        )

    pending = active_pm.get_pending_action(auth_token)
    confirm_group_upd = gr.update(visible=pending is not None)
    confirm_prompt = pending.prompt_text if pending is not None else ""

    memory_mode = active_pm.get_memory_mode(auth_token, session_id)
    enabled = memory_mode != "off"
    mode_label = MEMORY_MODE_LABELS.get(
        memory_mode, MEMORY_MODE_LABELS[MEMORY_MODE_ASK_BEFORE_SAVING]
    )
    memories = active_pm.list_memories(auth_token, session_id)
    invalid_items = active_pm.find_invalid_memories(auth_token, session_id)
    invalid_ids = {m.memory_id for m in invalid_items}
    pending_count = sum(1 for m in memories if m.status == "pending")
    approved_count = sum(1 for m in memories if m.status == "approved")

    mode_note = (
        "Guest Mode (temporary session-only memory; never saved to SQLite)."
        if session.is_guest
        else "Registered Account (approved memories persist in SQLite across chats and modes)."
    )
    state_label = f"{mode_label}" if enabled else "Personal Memory Off (paused)"
    overview_lines = [
        "### My Personal Memory",
        f"- **Personal Memory Setting:** {state_label} · {mode_note}",
        f"- **Stored Items:** {approved_count} approved, {pending_count} pending approval",
        "- **Rule:** Only **approved** items appear in personalized greetings and Gemini context. Conflicting updates and deletions always require confirmation; deleted items never auto-restore.",
    ]
    if invalid_items:
        flagged_preview = ", ".join(f"'{m.fact_text}'" for m in invalid_items[:3])
        overview_lines.append(
            f"- **Cleanup Available:** {len(invalid_items)} invalid, question-derived, or "
            f"temporary activity record(s) flagged ({flagged_preview}; already ignored in greetings & AI context). "
            "Review in the table below or click **Clean Up Invalid Entries** to remove them safely while preserving valid memories."
        )
    if not memories:
        overview_lines.append(
            "_No personal memories saved yet. Share your name, hobbies, study field, career goal, or learning preferences in chat, or add one manually below._"
        )

    def _status_label(m: Any) -> str:
        base = "Approved" if m.status == "approved" else "Pending Approval"
        if m.memory_id in invalid_ids:
            return f"{base} (Flagged: Temporary/Invalid)"
        return base

    table_rows = [
        [
            CATEGORY_LABELS.get(m.category, m.category),
            m.fact_text,
            _status_label(m),
            m.source_mode or "-",
            m.updated_at[:16].replace("T", " "),
        ]
        for m in memories
    ]
    choices = [
        (
            f"[{'Flagged - ' if m.memory_id in invalid_ids else ''}"
            f"{'Approved' if m.status == 'approved' else 'Pending'}] "
            f"{CATEGORY_LABELS.get(m.category, m.category)}: {m.fact_text}",
            m.memory_id,
        )
        for m in memories
    ]
    default_id = choices[0][1] if choices else None
    default_cat = (
        CATEGORY_LABELS.get(memories[0].category, CATEGORY_LABELS["interest"])
        if memories
        else CATEGORY_LABELS["interest"]
    )
    default_fact = memories[0].fact_text if memories else ""

    return (
        confirm_group_upd,
        confirm_prompt,
        enabled,
        "\n".join(overview_lines),
        table_rows,
        gr.update(choices=choices, value=default_id),
        default_cat,
        default_fact,
        _format_status_banner(status_message),
        _format_error_banner(error_message),
        gr.update(visible=False),
        "" if clear_add_input else gr.skip(),
    )


def handle_confirm_pending_memory(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
    learning_service: LearningService | None = None,
) -> tuple[Any, ...]:
    """Confirm pending NL remember/forget request or candidate suggestions."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    try:
        msg = active_pm.confirm_pending_action(auth_token, session_id)
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=msg,
        )
    except (AuthError, DatabaseError, ValueError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def handle_reject_pending_memory(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
    learning_service: LearningService | None = None,
) -> tuple[Any, ...]:
    """Dismiss pending NL memory command or reject suggested candidates."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    try:
        msg = active_pm.reject_pending_action(auth_token, session_id)
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=msg,
        )
    except (AuthError, DatabaseError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def handle_toggle_personal_memory(
    enabled: bool,
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Enable or disable personal memory for active account/guest."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    try:
        new_state = active_pm.set_enabled(auth_token, session_id, bool(enabled))
        note = "Personal memory enabled." if new_state else "Personal memory paused (disabled)."
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=note,
        )
    except (AuthError, DatabaseError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def handle_sync_memory_mode_radio(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> str:
    """Return UI label matching persisted or guest personal memory saving setting."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    mode = active_pm.get_memory_mode(auth_token, session_id)
    return MEMORY_MODE_LABELS.get(mode, MEMORY_MODE_LABELS[MEMORY_MODE_ASK_BEFORE_SAVING])


def handle_change_memory_mode(
    selected_label: str | None,
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Update persistent hybrid memory saving mode ('Smart Auto-Save', 'Ask Before Saving', or 'Off')."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    try:
        resolved = active_pm.set_memory_mode(
            auth_token, session_id, normalize_memory_mode(selected_label)
        )
        label = MEMORY_MODE_LABELS.get(resolved, MEMORY_MODE_LABELS[MEMORY_MODE_ASK_BEFORE_SAVING])
        notes = {
            "smart_auto_save": (
                "Personal Memory set to Smart Auto-Save: clear, non-conflicting facts save "
                "automatically; conflicts and deletions still ask for confirmation."
            ),
            "ask_before_saving": (
                "Personal Memory set to Ask Before Saving (Default): suggested facts await your approval."
            ),
            "off": "Personal Memory set to Off: saving and personalization are paused without deleting stored items.",
        }
        refreshed = execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=notes.get(resolved, f"Personal Memory set to {label}."),
        )
        return (label, *refreshed)
    except (AuthError, DatabaseError) as exc:
        cur_label = handle_sync_memory_mode_radio(
            auth_token, session_id, auth_service=active_auth, personal_memory_service=active_pm
        )
        refreshed = execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )
        return (cur_label, *refreshed)


def handle_select_memory_for_edit(
    selected_memory_id: str | None,
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[str, str]:
    """Populate edit category & text boxes when user selects a memory row."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    cleaned_id = (selected_memory_id or "").strip()
    if not cleaned_id:
        return CATEGORY_LABELS["interest"], ""
    for item in active_pm.list_memories(auth_token, session_id):
        if item.memory_id == cleaned_id:
            return CATEGORY_LABELS.get(item.category, CATEGORY_LABELS["interest"]), item.fact_text
    return CATEGORY_LABELS["interest"], ""


def handle_approve_selected_memory(
    selected_memory_id: str | None,
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    cleaned_id = (selected_memory_id or "").strip()
    if not cleaned_id:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message="Select a memory item first.",
        )
    try:
        approved = active_pm.approve_memory(auth_token, session_id, cleaned_id)
        active_pm.clear_pending_action(auth_token)
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=f"Approved: {approved.fact_text}",
        )
    except (AuthError, DatabaseError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def handle_approve_all_pending_memories(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    try:
        cnt = active_pm.approve_all_pending(auth_token, session_id)
        active_pm.clear_pending_action(auth_token)
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=f"Approved {cnt} pending personal memory item(s).",
        )
    except (AuthError, DatabaseError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def handle_save_memory_edit(
    selected_memory_id: str | None,
    category_label: str,
    edited_text: str,
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    cleaned_id = (selected_memory_id or "").strip()
    if not cleaned_id:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message="Select a memory item before saving edits.",
        )
    try:
        updated = active_pm.edit_memory(
            auth_token,
            session_id,
            cleaned_id,
            category=normalize_category(category_label),
            fact_text=edited_text,
            approve=True,
        )
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=f"Updated and approved: {updated.fact_text}",
        )
    except (AuthError, DatabaseError, ValueError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def handle_delete_selected_memory(
    selected_memory_id: str | None,
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    cleaned_id = (selected_memory_id or "").strip()
    if not cleaned_id:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message="Select a memory item to delete.",
        )
    try:
        removed = active_pm.delete_memory(auth_token, session_id, cleaned_id)
        active_pm.clear_pending_action(auth_token)
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=(
                f"Deleted '{removed.fact_text}'. It will not be restored automatically."
            ),
        )
    except (AuthError, DatabaseError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def handle_add_manual_memory(
    category_label: str,
    fact_text: str,
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    if not active_pm.is_enabled(auth_token, session_id):
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message="Enable Personal Memory first before adding new personal facts.",
        )
    try:
        created = active_pm.add_or_update_manual_memory(
            auth_token,
            session_id,
            category=normalize_category(category_label),
            fact_text=fact_text,
            approve=True,
            source_mode="manual",
            allow_unblock=True,
        )
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=f"Added and approved: {created.fact_text}",
            clear_add_input=True,
        )
    except (AuthError, DatabaseError, ValueError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def handle_request_clear_all_memories(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    active_auth = _get_auth_service(auth_service)
    if active_auth.get_active_session(auth_token, session_id) is None:
        return (
            gr.update(visible=False),
            _format_status_banner(""),
            _format_error_banner(AUTH_REQUIRED_ERROR_MSG),
        )
    return gr.update(visible=True), _format_status_banner(""), _format_error_banner("")


def handle_confirm_clear_all_memories(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    try:
        count = active_pm.clear_all_memories(auth_token, session_id)
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=(
                f"Deleted {count} personal memory item(s). They will not be restored automatically."
            ),
        )
    except (AuthError, DatabaseError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def handle_clean_invalid_memories(
    auth_token: str | None,
    session_id: str,
    *,
    auth_service: AuthService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> tuple[Any, ...]:
    """Safely remove invalid/question-derived memories and fix English goal categories."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(personal_memory_service, active_auth)
    try:
        removed, recategorized, remaining = active_pm.clean_and_normalize_memories(
            auth_token, session_id
        )
        if removed == 0 and recategorized == 0:
            msg = f"No invalid memory entries found; kept {remaining} valid memory item(s)."
        else:
            parts = []
            if removed:
                parts.append(f"Removed {removed} invalid entry/entries")
            if recategorized:
                parts.append(f"corrected {recategorized} English learning goal category/categories")
            msg = f"{' and '.join(parts)}; kept {remaining} valid memory item(s)."
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            status_message=msg,
        )
    except (AuthError, DatabaseError) as exc:
        return execute_refresh_memory_ui(
            auth_token,
            session_id,
            auth_service=active_auth,
            personal_memory_service=active_pm,
            error_message=str(exc),
        )


def build_app(
    service: GeminiConversationService | None = None,
    speech_service: GeminiSpeechService | None = None,
    feedback_service: GeminiFeedbackService | None = None,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
) -> gr.Blocks:
    """Create and configure the Gradio Blocks application."""
    _configure_logging()
    active_auth_service = _get_auth_service(auth_service)
    active_pm_service = _get_personal_memory_service(
        personal_memory_service, active_auth_service, learning_service
    )
    active_learning_service = _get_learning_service(
        learning_service, active_auth_service, active_pm_service
    )

    # Periodically clean Gradio temporary audio cache files (every 5 min, age > 10 min).
    with gr.Blocks(title=APP_TITLE, fill_width=True, delete_cache=(300, 600)) as demo:
        with gr.Group(elem_id="speakmate-header"):
            gr.Markdown(f"# {APP_TITLE}\n_Spoken English practice with live feedback & local voice playback._")
            with gr.Accordion("Privacy & Data Notice", open=False):
                gr.Markdown(PRIVACY_NOTICE)

        session_id_state = gr.State(_new_session_id)
        auth_token_state = gr.State("")
        active_mode_state = gr.State(DEFAULT_PRACTICE_MODE)
        pending_mode_state = gr.State("")
        session_history = gr.State(lambda: get_opening_history(DEFAULT_PRACTICE_MODE))
        speech_metadata_state = gr.State({})
        feedback_state = gr.State({})
        in_flight_state = gr.State(False)
        captured_epoch_state = gr.State(0)
        voice_list_bridge = gr.Textbox(
            value="", visible="hidden", elem_id="speakmate-voices-bridge"
        )
        tts_payload_box = gr.Textbox(
            value=empty_tts_payload(0),
            visible="hidden",
            elem_id="speakmate-tts-payload",
        )
        cookie_exchange_box = gr.Textbox(
            value="",
            visible="hidden",
            elem_id="speakmate-cookie-exchange",
        )

        with gr.Group(visible=True, elem_id="speakmate-auth-shell") as auth_welcome_group:
            gr.Markdown(
                "## Welcome to SpeakMate AI\n"
                "Sign in with your student account, create a new account, or continue as a Guest "
                "for an isolated temporary session."
            )
            auth_status_banner = gr.Markdown(value="", visible=False)
            auth_error_banner = gr.Markdown(value="", visible=False)

            with gr.Row():
                with gr.Column(elem_classes=["sm-auth-card"]):
                    gr.Markdown("### Student Login")
                    login_username_input = gr.Textbox(
                        label="Username",
                        placeholder="Enter your username",
                    )
                    login_password_input = gr.Textbox(
                        label="Password",
                        placeholder="Enter your password",
                        type="password",
                    )
                    login_button = gr.Button("Log In", variant="primary")

                with gr.Column(elem_classes=["sm-auth-card"]):
                    gr.Markdown("### Create Student Account")
                    reg_username_input = gr.Textbox(
                        label="Choose Username",
                        placeholder="3-30 characters (letters, numbers, ., _, -)",
                    )
                    reg_display_name_input = gr.Textbox(
                        label="Display Name",
                        placeholder="Your name as shown during practice",
                    )
                    reg_password_input = gr.Textbox(
                        label="Password",
                        placeholder="At least 8 characters",
                        type="password",
                    )
                    reg_confirm_password_input = gr.Textbox(
                        label="Confirm Password",
                        placeholder="Re-enter your password",
                        type="password",
                    )
                    register_button = gr.Button("Create Account", variant="secondary")

            with gr.Row():
                guest_button = gr.Button(
                    "Continue as Guest (No Account Required)",
                    variant="secondary",
                )

        with gr.Group(visible=False) as practice_workspace_group:
            with gr.Row(elem_id="speakmate-workspace-row"):
                with gr.Column(scale=1, min_width=260, elem_id="speakmate-sidebar"):
                    account_banner_md = gr.Markdown(value="")
                    logout_button = gr.Button("Log Out", variant="secondary")
                    reset_button = gr.Button(
                        "New Conversation", variant="primary"
                    )

                    gr.Markdown("### Practice Modes")
                    mode_dropdown = gr.Dropdown(
                        choices=list(PRACTICE_MODE_NAMES),
                        value=DEFAULT_PRACTICE_MODE,
                        label="Mode",
                        interactive=True,
                    )
                    mode_info_md = gr.Markdown(
                        value=render_mode_info_markdown(DEFAULT_PRACTICE_MODE)
                    )

                    gr.Markdown("### Workspace")
                    nav_practice_button = gr.Button(
                        "Practice", variant="secondary", elem_classes=["sm-nav-btn"]
                    )
                    nav_progress_button = gr.Button(
                        "My Progress", variant="secondary", elem_classes=["sm-nav-btn"]
                    )
                    nav_memory_button = gr.Button(
                        "My Memory", variant="secondary", elem_classes=["sm-nav-btn"]
                    )
                    nav_settings_button = gr.Button(
                        "Settings", variant="secondary", elem_classes=["sm-nav-btn"]
                    )

                    gr.Markdown("### Recent History")
                    recent_history_radio = gr.Radio(
                        choices=[],
                        value=None,
                        label="Click a conversation to resume",
                        interactive=True,
                        elem_id="speakmate-history-list",
                    )
                    saved_conversations_dropdown = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="Manage Saved Chat",
                        interactive=True,
                    )
                    with gr.Row():
                        resume_conversation_button = gr.Button(
                            "Resume", variant="primary"
                        )
                        refresh_progress_button = gr.Button(
                            "Refresh", variant="secondary"
                        )
                    with gr.Row():
                        rename_conversation_button = gr.Button(
                            "Rename", variant="secondary"
                        )
                        delete_conversation_button = gr.Button(
                            "Delete", variant="secondary"
                        )
                    with gr.Group(visible=False) as rename_conv_group:
                        rename_conv_input = gr.Textbox(
                            label="New Conversation Title",
                            placeholder="Enter a concise title...",
                            lines=1,
                        )
                        with gr.Row():
                            confirm_rename_conv_button = gr.Button(
                                "Save Title", variant="primary"
                            )
                            cancel_rename_conv_button = gr.Button(
                                "Cancel", variant="secondary"
                            )
                    with gr.Group(visible=False) as delete_conv_confirm_group:
                        delete_conv_prompt_md = gr.Markdown(value="")
                        with gr.Row():
                            confirm_delete_conv_button = gr.Button(
                                "Confirm Delete", variant="stop"
                            )
                            cancel_delete_conv_button = gr.Button(
                                "Cancel", variant="secondary"
                            )
                    history_status_banner = gr.Markdown(value="", visible=False)
                    history_error_banner = gr.Markdown(value="", visible=False)

                with gr.Column(scale=4):
                    with gr.Tabs(selected="practice") as workspace_tabs:
                        with gr.Tab("Practice", id="practice"):
                            with gr.Group(visible=False) as mode_switch_group:
                                mode_switch_prompt_md = gr.Markdown(value="")
                                with gr.Row():
                                    confirm_mode_switch_button = gr.Button(
                                        "Confirm Mode Switch", variant="primary"
                                    )
                                    cancel_mode_switch_button = gr.Button(
                                        "Cancel Switch", variant="secondary"
                                    )

                            status_banner = gr.Markdown(value="", visible=False)
                            error_banner = gr.Markdown(value="", visible=False)
                            with gr.Group(visible=False) as memory_confirm_group:
                                memory_confirm_prompt_md = gr.Markdown(value="")
                                with gr.Row():
                                    confirm_memory_action_button = gr.Button(
                                        "Confirm / Approve Memory", variant="primary"
                                    )
                                    reject_memory_action_button = gr.Button(
                                        "Reject / Cancel", variant="secondary"
                                    )

                            with gr.Row(elem_id="speakmate-practice-split"):
                                with gr.Column(scale=3, min_width=320, elem_id="speakmate-main-chat"):
                                    chatbot = gr.Chatbot(
                                        label="Conversation",
                                        value=get_opening_history(DEFAULT_PRACTICE_MODE),
                                        height=480,
                                        placeholder="Record your voice or type a message below to start practicing English!",
                                    )

                                    with gr.Row():
                                        replay_button = gr.Button(
                                            "Replay Latest Response", variant="secondary"
                                        )
                                        stop_speaking_button = gr.Button(
                                            "Stop Speaking", variant="secondary"
                                        )

                                    with gr.Accordion("Advanced Voice & Playback Settings", open=False):
                                        with gr.Row():
                                            auto_speak_checkbox = gr.Checkbox(
                                                value=True,
                                                label="Auto Speak AI Responses",
                                            )
                                            voice_dropdown = gr.Dropdown(
                                                choices=[DEFAULT_VOICE_CHOICE],
                                                value=DEFAULT_VOICE_CHOICE,
                                                allow_custom_value=True,
                                                label="English Voice (Browser)",
                                                interactive=True,
                                            )
                                            speed_slider = gr.Slider(
                                                minimum=MIN_SPEECH_RATE,
                                                maximum=MAX_SPEECH_RATE,
                                                step=SPEECH_RATE_STEP,
                                                value=DEFAULT_SPEECH_RATE,
                                                label="Speaking Speed",
                                            )
                                        refresh_voices_button = gr.Button(
                                            "Refresh Voices",
                                            variant="secondary",
                                            elem_id="speakmate-refresh-voices-btn",
                                        )
                                        playback_status_md = gr.Markdown(
                                            value=DEFAULT_TTS_STATUS_MD,
                                            elem_id="speakmate-tts-status",
                                        )

                                    message_input = gr.Textbox(
                                        label="Message",
                                        placeholder="Type your message in English here...",
                                        lines=2,
                                    )
                                    send_button = gr.Button("Send", variant="primary")

                                    audio_input = gr.Audio(
                                        sources=["microphone"],
                                        type="filepath",
                                        format="wav",
                                        label="Speak in English (max 60s — press Record, speak, then Stop)",
                                        interactive=True,
                                    )
                                    with gr.Row():
                                        transcribe_button = gr.Button(
                                            "Transcribe Audio", variant="secondary"
                                        )
                                        clear_recording_button = gr.Button(
                                            "Clear Recording", variant="secondary"
                                        )
                                    transcript_input = gr.Textbox(
                                        label="Transcript (Review or edit before sending)",
                                        placeholder="Your spoken transcript will appear here after you click Transcribe Audio...",
                                        lines=2,
                                        interactive=True,
                                    )
                                    send_transcript_button = gr.Button(
                                        "Send Transcript", variant="primary"
                                    )

                                with gr.Column(scale=2, min_width=280, elem_id="speakmate-feedback-panel"):
                                    gr.Markdown("### English Feedback")
                                    with gr.Group(elem_classes=["sm-feedback-card"]):
                                        gr.Markdown("#### A. Grammar Correction")
                                        grammar_feedback_md = gr.Markdown(value=EMPTY_GRAMMAR_MD)
                                    with gr.Group(elem_classes=["sm-feedback-card"]):
                                        gr.Markdown("#### B. Vocabulary Suggestions")
                                        vocab_feedback_md = gr.Markdown(value=EMPTY_VOCAB_MD)
                                    with gr.Group(visible=False, elem_classes=["sm-feedback-card"]) as speech_metrics_group:
                                        gr.Markdown("#### C. Speech Measurements")
                                        speech_metrics_md = gr.Markdown(value=EMPTY_SPEECH_MD)
                                    with gr.Group(elem_classes=["sm-feedback-card"]):
                                        gr.Markdown("#### D. Speaking Improvement")
                                        improvement_feedback_md = gr.Markdown(
                                            value=EMPTY_IMPROVEMENT_MD
                                        )
                                    with gr.Group(visible=False, elem_classes=["sm-feedback-card"]) as pronunciation_fluency_group:
                                        gr.Markdown("#### Pronunciation & Acoustic Fluency")
                                        pronunciation_fluency_md = gr.Markdown(
                                            value=EMPTY_PRONUNCIATION_FLUENCY_MD
                                        )

                        with gr.Tab("My Progress", id="progress"):
                            with gr.Group(elem_classes=["sm-card"]):
                                progress_overview_md = gr.Markdown(
                                    value=render_progress_summary_markdown(None, is_guest=True)
                                )
                                mode_activity_table = gr.Dataframe(
                                    value=[],
                                    headers=[
                                        "Practice Mode",
                                        "Sessions",
                                        "Typed Turns",
                                        "Spoken Turns",
                                        "Total Turns",
                                        "Latest Activity",
                                    ],
                                    datatype="str",
                                    interactive=False,
                                    label="Practice Activity by Mode",
                                )
                                spoken_trends_table = gr.Dataframe(
                                    value=[],
                                    headers=[
                                        "Spoken #",
                                        "Mode",
                                        "Recording (s)",
                                        "Active Speech (s)",
                                        "Est. WPM",
                                        "Pauses (>=0.4s)",
                                        "Fillers",
                                    ],
                                    datatype="str",
                                    interactive=False,
                                    label="Recent Spoken Turns & Estimated Pause Trends",
                                )
                                grammar_patterns_table = gr.Dataframe(
                                    value=[],
                                    headers=[
                                        "Observed Phrase",
                                        "Suggested Correction",
                                        "Occurrences",
                                        "Explanation",
                                    ],
                                    datatype="str",
                                    interactive=False,
                                    label="Frequently Observed Grammar Correction Patterns",
                                )
                                vocab_suggestions_table = gr.Dataframe(
                                    value=[],
                                    headers=[
                                        "Suggested Word",
                                        "Original Word",
                                        "Meaning",
                                        "Times Suggested",
                                    ],
                                    datatype="str",
                                    interactive=False,
                                    label="Suggested Vocabulary (For Practice Review)",
                                )

                            with gr.Group():
                                gr.Markdown("### Privacy & Saved Learning Data")
                                delete_all_data_button = gr.Button(
                                    "Delete Saved Learning Data", variant="stop"
                                )
                                with gr.Group(visible=False) as delete_all_confirm_group:
                                    gr.Markdown(
                                        "**Confirm Permanent Deletion:** This permanently deletes all of "
                                        "your saved conversations, turns, feedback, speech metrics, and "
                                        "derived learning memory. Your student account login remains intact."
                                    )
                                    with gr.Row():
                                        confirm_delete_all_button = gr.Button(
                                            "Confirm Permanent Deletion", variant="stop"
                                        )
                                        cancel_delete_all_button = gr.Button(
                                            "Cancel", variant="secondary"
                                        )

                        with gr.Tab("My Memory", id="memory"):
                            memory_status_banner = gr.Markdown(value="", visible=False)
                            memory_error_banner = gr.Markdown(value="", visible=False)
                            memory_mode_radio = gr.Radio(
                                choices=[MEMORY_MODE_LABELS[m] for m in MEMORY_MODES],
                                value=MEMORY_MODE_LABELS[MEMORY_MODE_ASK_BEFORE_SAVING],
                                label="Personal Memory Saving Mode",
                                info="Ask Before Saving is the default. Smart Auto-Save saves clear, non-conflicting facts automatically.",
                                interactive=True,
                            )
                            personal_memory_enabled_checkbox = gr.Checkbox(
                                value=True,
                                label="Enable Personal Memory (used across chats and all 5 practice modes)",
                            )
                            my_memory_overview_md = gr.Markdown(value="### My Personal Memory")
                            my_memories_table = gr.Dataframe(
                                value=[],
                                headers=[
                                    "Category",
                                    "Fact",
                                    "Status",
                                    "Source Mode",
                                    "Updated",
                                ],
                                datatype="str",
                                interactive=False,
                                label="Saved & Pending Personal Memories",
                            )

                            with gr.Group():
                                gr.Markdown("### Review, Edit or Delete Memory Item")
                                memory_selector_dropdown = gr.Dropdown(
                                    choices=[],
                                    value=None,
                                    label="Select Memory Item",
                                    interactive=True,
                                )
                                with gr.Row():
                                    approve_selected_memory_button = gr.Button(
                                        "Approve Selected", variant="primary"
                                    )
                                    approve_all_pending_button = gr.Button(
                                        "Approve All Pending", variant="secondary"
                                    )
                                    delete_selected_memory_button = gr.Button(
                                        "Delete Selected", variant="secondary"
                                    )
                                    clean_invalid_memories_button = gr.Button(
                                        "Clean Up Invalid Entries", variant="secondary"
                                    )
                                    refresh_memory_button = gr.Button(
                                        "Refresh My Memory", variant="secondary"
                                    )
                                with gr.Row():
                                    edit_memory_category_dropdown = gr.Dropdown(
                                        choices=[
                                            CATEGORY_LABELS[c]
                                            for c in PERSONAL_MEMORY_CATEGORIES
                                        ],
                                        value=CATEGORY_LABELS["interest"],
                                        label="Category",
                                        interactive=True,
                                    )
                                    edit_memory_text_input = gr.Textbox(
                                        label="Edit Fact Text",
                                        placeholder="Update selected memory text",
                                    )
                                    save_memory_edit_button = gr.Button(
                                        "Save Edit & Approve", variant="secondary"
                                    )

                            with gr.Group():
                                gr.Markdown("### Add Personal Memory Manually")
                                with gr.Row():
                                    add_memory_category_dropdown = gr.Dropdown(
                                        choices=[
                                            CATEGORY_LABELS[c]
                                            for c in PERSONAL_MEMORY_CATEGORIES
                                        ],
                                        value=CATEGORY_LABELS["preferred_name"],
                                        label="Category",
                                        interactive=True,
                                    )
                                    add_memory_text_input = gr.Textbox(
                                        label="Fact (Non-sensitive)",
                                        placeholder="e.g. Sam, playing chess, Computer Science",
                                    )
                                    add_memory_button = gr.Button(
                                        "Add & Approve Memory", variant="secondary"
                                    )

                            with gr.Group():
                                gr.Markdown("### Clear All Personal Memories")
                                clear_all_memories_button = gr.Button(
                                    "Clear All Personal Memories", variant="stop"
                                )
                                with gr.Group(visible=False) as clear_all_memories_confirm_group:
                                    gr.Markdown(
                                        "**Confirm Clearing All Personal Memories:** Permanently remove "
                                        "all personal memory items? Deleted items will never be restored automatically."
                                    )
                                    with gr.Row():
                                        confirm_clear_all_memories_button = gr.Button(
                                            "Confirm Clear Personal Memories", variant="stop"
                                        )
                                        cancel_clear_all_memories_button = gr.Button(
                                            "Cancel", variant="secondary"
                                        )

                        with gr.Tab("Settings", id="settings"):
                            with gr.Group(elem_classes=["sm-card"]):
                                gr.Markdown("### Appearance Settings")
                                gr.Markdown(
                                    "Customize theme, accent color, local font style, and text size. "
                                    "Preferences are saved locally in this browser only."
                                )
                                theme_radio = gr.Radio(
                                    choices=list(THEME_CHOICES),
                                    value=DEFAULT_THEME,
                                    label="Theme",
                                    interactive=True,
                                    elem_id="speakmate-theme-radio",
                                )
                                accent_radio = gr.Radio(
                                    choices=list(ACCENT_CHOICES),
                                    value=DEFAULT_ACCENT,
                                    label="Accent Color",
                                    interactive=True,
                                    elem_id="speakmate-accent-radio",
                                )
                                font_radio = gr.Radio(
                                    choices=list(FONT_CHOICES),
                                    value=DEFAULT_FONT,
                                    label="Font Style (Local)",
                                    interactive=True,
                                    elem_id="speakmate-font-radio",
                                )
                                text_size_slider = gr.Slider(
                                    minimum=MIN_TEXT_SIZE_PX,
                                    maximum=MAX_TEXT_SIZE_PX,
                                    step=TEXT_SIZE_STEP_PX,
                                    value=DEFAULT_TEXT_SIZE_PX,
                                    label="Text Size (px)",
                                    interactive=True,
                                    elem_id="speakmate-text-size-slider",
                                )
                                reset_appearance_button = gr.Button(
                                    "Reset Defaults",
                                    variant="secondary",
                                    elem_id="speakmate-reset-appearance-btn",
                                )
                                appearance_status_md = gr.Markdown(
                                    value=DEFAULT_APPEARANCE_STATUS_MD,
                                    elem_id="speakmate-appearance-status",
                                )

        def on_login(username: str, password: str, session_id: str, auth_token: str):
            return handle_login_account(
                username,
                password,
                session_id,
                prior_auth_token=auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
                personal_memory_service=active_pm_service,
            )

        def on_register(
            username: str,
            display_name: str,
            password: str,
            confirm_password: str,
            session_id: str,
            auth_token: str,
        ):
            return handle_register_account(
                username,
                display_name,
                password,
                confirm_password,
                session_id,
                prior_auth_token=auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
                personal_memory_service=active_pm_service,
            )

        def on_guest_access(session_id: str, auth_token: str):
            return handle_continue_as_guest(
                session_id,
                prior_auth_token=auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
                personal_memory_service=active_pm_service,
            )

        def on_logout(auth_token: str, session_id: str):
            return handle_logout_session(
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_refresh_memory(auth_token: str, session_id: str):
            return execute_refresh_memory_ui(
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
                learning_service=active_learning_service,
            )

        def on_confirm_memory_action(auth_token: str, session_id: str):
            return handle_confirm_pending_memory(
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
                learning_service=active_learning_service,
            )

        def on_reject_memory_action(auth_token: str, session_id: str):
            return handle_reject_pending_memory(
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
                learning_service=active_learning_service,
            )

        def on_toggle_personal_memory(enabled: bool, auth_token: str, session_id: str):
            return handle_toggle_personal_memory(
                enabled,
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_change_memory_mode(mode_label: str, auth_token: str, session_id: str):
            return handle_change_memory_mode(
                mode_label,
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_sync_memory_mode_radio(auth_token: str, session_id: str):
            return handle_sync_memory_mode_radio(
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_select_memory(selected_id: str | None, auth_token: str, session_id: str):
            return handle_select_memory_for_edit(
                selected_id,
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_approve_selected_memory(selected_id: str | None, auth_token: str, session_id: str):
            return handle_approve_selected_memory(
                selected_id,
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_approve_all_pending(auth_token: str, session_id: str):
            return handle_approve_all_pending_memories(
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_save_memory_edit(
            selected_id: str | None,
            cat_label: str,
            fact_text: str,
            auth_token: str,
            session_id: str,
        ):
            return handle_save_memory_edit(
                selected_id,
                cat_label,
                fact_text,
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_delete_selected_memory(selected_id: str | None, auth_token: str, session_id: str):
            return handle_delete_selected_memory(
                selected_id,
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_add_manual_memory(
            cat_label: str, fact_text: str, auth_token: str, session_id: str
        ):
            return handle_add_manual_memory(
                cat_label,
                fact_text,
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_clean_invalid_memories(auth_token: str, session_id: str):
            return handle_clean_invalid_memories(
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_request_clear_all_memories(auth_token: str, session_id: str):
            return handle_request_clear_all_memories(
                auth_token, session_id, auth_service=active_auth_service
            )

        def on_confirm_clear_all_memories(auth_token: str, session_id: str):
            return handle_confirm_clear_all_memories(
                auth_token,
                session_id,
                auth_service=active_auth_service,
                personal_memory_service=active_pm_service,
            )

        def on_cancel_clear_all_memories():
            return gr.update(visible=False)

        def on_refresh_progress(auth_token: str, session_id: str):
            return execute_refresh_progress_ui(
                auth_token,
                session_id,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
            )

        def on_resume_conversation(
            selected_conv_id: str | None,
            session_id: str,
            auth_token: str,
            msg_draft: str,
            tr_draft: str,
            audio_val: Any,
        ):
            return handle_resume_saved_conversation(
                selected_conv_id,
                session_id,
                auth_token,
                msg_draft,
                tr_draft,
                audio_val,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
            )

        def on_request_delete_conv(
            selected_conv_id: str | None, session_id: str, auth_token: str
        ):
            return handle_request_delete_conversation(
                selected_conv_id,
                session_id,
                auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
            )

        def on_confirm_delete_conv(
            selected_conv_id: str | None,
            active_mode: str,
            session_id: str,
            auth_token: str,
        ):
            return handle_confirm_delete_conversation(
                selected_conv_id,
                active_mode,
                session_id,
                auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
            )

        def on_cancel_delete_conv():
            return gr.update(visible=False), ""

        def on_request_rename_conv(
            selected_conv_id: str | None, session_id: str, auth_token: str
        ):
            return handle_request_rename_conversation(
                selected_conv_id,
                session_id,
                auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
            )

        def on_confirm_rename_conv(
            selected_conv_id: str | None,
            new_title: str | None,
            session_id: str,
            auth_token: str,
        ):
            return handle_confirm_rename_conversation(
                selected_conv_id,
                new_title,
                session_id,
                auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
            )

        def on_cancel_rename_conv():
            return gr.update(visible=False), ""

        def on_nav_practice():
            return gr.update(selected="practice")

        def on_nav_progress():
            return gr.update(selected="progress")

        def on_nav_memory():
            return gr.update(selected="memory")

        def on_nav_settings():
            return gr.update(selected="settings")

        def on_restore_session(session_id: str, request: gr.Request):
            cookie_tok = ""
            if request is not None and getattr(request, "cookies", None):
                cookie_tok = str(request.cookies.get(AUTH_COOKIE_NAME) or "")
            return handle_restore_session_on_load(
                session_id,
                cookie_tok,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
                personal_memory_service=active_pm_service,
            )

        def on_issue_cookie_exchange(auth_token: str, session_id: str):
            return issue_cookie_exchange_for_token(
                auth_token, session_id, auth_service=active_auth_service
            )

        def on_sync_recent_history(auth_token: str, session_id: str):
            sess = active_auth_service.get_active_session(auth_token, session_id)
            if sess is None or sess.is_guest:
                return gr.update(choices=[], value=None)
            try:
                convs = active_learning_service.list_conversations(
                    auth_token=auth_token, session_id=session_id
                )
            except (DatabaseError, AuthorizationError):
                return gr.skip()
            choices, default_val = build_conversation_selector_choices(convs[:12])
            return gr.update(choices=choices, value=default_val)

        def on_switch_to_practice_if_ok(err_banner: Any):
            if isinstance(err_banner, dict) and err_banner.get("visible"):
                return gr.skip()
            return gr.update(selected="practice")

        def on_request_delete_all(session_id: str, auth_token: str):
            return handle_request_delete_all_data(
                session_id, auth_token, auth_service=active_auth_service
            )

        def on_confirm_delete_all(active_mode: str, session_id: str, auth_token: str):
            return handle_confirm_delete_all_data(
                active_mode,
                session_id,
                auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
                personal_memory_service=active_pm_service,
            )

        def on_cancel_delete_all():
            return gr.update(visible=False)

        def handle_mode_select(
            selected_mode: str,
            active_mode: str,
            hist: list[dict[str, str]] | None,
            transcript_text: str | None,
            audio_val: Any,
            session_id: str,
            auth_token: str,
            message_text: str | None,
        ):
            return execute_guarded_mode_select(
                selected_mode,
                active_mode,
                hist,
                transcript_text,
                audio_val,
                session_id,
                auth_token,
                message_text,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
            )

        def confirm_mode_switch(
            pending_mode: str,
            active_mode: str,
            session_id: str,
            auth_token: str,
        ):
            return execute_guarded_confirm_mode_switch(
                pending_mode,
                active_mode,
                session_id,
                auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
            )

        def cancel_mode_switch(active_mode: str, session_id: str, auth_token: str):
            return execute_guarded_cancel_mode_switch(
                active_mode,
                session_id,
                auth_token,
                auth_service=active_auth_service,
            )

        def reset_conversation_with_phase7(
            session_id: str,
            active_mode: str,
            auth_token: str,
        ):
            return execute_guarded_reset(
                session_id,
                active_mode,
                auth_token,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
            )

        def clear_recording_with_phase6(session_id: str, auth_token: str):
            return execute_guarded_clear_recording(
                session_id,
                auth_token,
                auth_service=active_auth_service,
            )

        def on_send_text(
            msg: str,
            hist: list[dict[str, str]],
            fb_state: dict[str, Any],
            started: bool,
            session_id: str,
            request_epoch: int,
            active_mode: str,
            auth_token: str,
        ):
            return execute_guarded_text_step(
                msg,
                hist,
                fb_state,
                started,
                session_id,
                request_epoch,
                auth_token,
                feedback_service=feedback_service,
                conversation_service=service,
                practice_mode=active_mode,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
                personal_memory_service=active_pm_service,
            )

        def on_transcribe(
            audio: Any,
            started: bool,
            session_id: str,
            request_epoch: int,
            auth_token: str,
        ):
            return execute_guarded_transcribe_step(
                audio,
                started,
                session_id,
                request_epoch,
                auth_token,
                speech_service=speech_service,
                auth_service=active_auth_service,
            )

        def on_send_transcript(
            transcript_text: str,
            hist: list[dict[str, str]],
            speech_meta: dict[str, Any],
            fb_state: dict[str, Any],
            started: bool,
            session_id: str,
            request_epoch: int,
            active_mode: str,
            auth_token: str,
        ):
            return execute_guarded_send_transcript_step(
                transcript_text,
                hist,
                speech_meta,
                fb_state,
                started,
                session_id,
                request_epoch,
                auth_token,
                feedback_service=feedback_service,
                conversation_service=service,
                practice_mode=active_mode,
                auth_service=active_auth_service,
                learning_service=active_learning_service,
                personal_memory_service=active_pm_service,
            )

        def begin_transcription(
            audio: Any,
            busy: bool,
            sid: str,
            auth_token: str,
        ):
            return begin_guarded_transcription(
                audio,
                busy,
                sid,
                auth_token,
                auth_service=active_auth_service,
            )

        def begin_transcript_send(msg: str, busy: bool, sid: str, auth_token: str):
            return begin_guarded_text_action(
                msg,
                busy,
                sid,
                auth_token,
                empty_error_message=(
                    "Please transcribe an audio recording or enter a transcript before sending."
                ),
                auth_service=active_auth_service,
            )

        def begin_typed_send(msg: str, busy: bool, sid: str, auth_token: str):
            return begin_guarded_text_action(
                msg,
                busy,
                sid,
                auth_token,
                empty_error_message="Please type a message before sending.",
                auth_service=active_auth_service,
            )

        action_buttons = [send_button, transcribe_button, send_transcript_button]

        mode_reset_outputs = [
            active_mode_state,
            pending_mode_state,
            mode_dropdown,
            mode_info_md,
            mode_switch_group,
            mode_switch_prompt_md,
            session_history,
            chatbot,
            message_input,
            audio_input,
            transcript_input,
            speech_metadata_state,
            feedback_state,
            grammar_feedback_md,
            vocab_feedback_md,
            speech_metrics_group,
            speech_metrics_md,
            improvement_feedback_md,
            pronunciation_fluency_group,
            pronunciation_fluency_md,
            error_banner,
            status_banner,
            in_flight_state,
            *action_buttons,
            tts_payload_box,
        ]

        auth_transition_outputs = [
            auth_token_state,
            auth_welcome_group,
            practice_workspace_group,
            account_banner_md,
            auth_error_banner,
            auth_status_banner,
            login_username_input,
            login_password_input,
            reg_username_input,
            reg_display_name_input,
            reg_password_input,
            reg_confirm_password_input,
            *mode_reset_outputs,
        ]

        progress_dashboard_outputs = [
            saved_conversations_dropdown,
            progress_overview_md,
            mode_activity_table,
            spoken_trends_table,
            grammar_patterns_table,
            vocab_suggestions_table,
            history_status_banner,
            history_error_banner,
            delete_conv_confirm_group,
            delete_conv_prompt_md,
            delete_all_confirm_group,
        ]

        my_memory_outputs = [
            memory_confirm_group,
            memory_confirm_prompt_md,
            personal_memory_enabled_checkbox,
            my_memory_overview_md,
            my_memories_table,
            memory_selector_dropdown,
            edit_memory_category_dropdown,
            edit_memory_text_input,
            memory_status_banner,
            memory_error_banner,
            clear_all_memories_confirm_group,
            add_memory_text_input,
        ]

        demo.load(
            fn=resolve_voice_dropdown_update,
            inputs=[voice_list_bridge, voice_dropdown],
            outputs=[voice_dropdown, playback_status_md],
            js=INIT_AND_COLLECT_VOICES_JS,
            concurrency_limit=None,
        )

        demo.load(
            fn=None,
            inputs=[],
            outputs=[
                theme_radio,
                accent_radio,
                font_radio,
                text_size_slider,
                appearance_status_md,
            ],
            js=INIT_APPEARANCE_JS,
            concurrency_limit=None,
        )

        demo.load(
            fn=on_restore_session,
            inputs=[session_id_state],
            outputs=auth_transition_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        login_event = login_button.click(
            fn=on_login,
            inputs=[
                login_username_input,
                login_password_input,
                session_id_state,
                auth_token_state,
            ],
            outputs=auth_transition_outputs,
            concurrency_limit=None,
        )
        login_event.then(
            fn=on_issue_cookie_exchange,
            inputs=[auth_token_state, session_id_state],
            outputs=[cookie_exchange_box],
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[cookie_exchange_box],
            outputs=[cookie_exchange_box],
            js=SET_AUTH_COOKIE_JS,
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=resolve_voice_dropdown_update,
            inputs=[voice_list_bridge, voice_dropdown],
            outputs=[voice_dropdown, playback_status_md],
            js=COLLECT_VOICES_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        login_submit_event = login_password_input.submit(
            fn=on_login,
            inputs=[
                login_username_input,
                login_password_input,
                session_id_state,
                auth_token_state,
            ],
            outputs=auth_transition_outputs,
            concurrency_limit=None,
        )
        login_submit_event.then(
            fn=on_issue_cookie_exchange,
            inputs=[auth_token_state, session_id_state],
            outputs=[cookie_exchange_box],
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[cookie_exchange_box],
            outputs=[cookie_exchange_box],
            js=SET_AUTH_COOKIE_JS,
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=resolve_voice_dropdown_update,
            inputs=[voice_list_bridge, voice_dropdown],
            outputs=[voice_dropdown, playback_status_md],
            js=COLLECT_VOICES_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        register_event = register_button.click(
            fn=on_register,
            inputs=[
                reg_username_input,
                reg_display_name_input,
                reg_password_input,
                reg_confirm_password_input,
                session_id_state,
                auth_token_state,
            ],
            outputs=auth_transition_outputs,
            concurrency_limit=None,
        )
        register_event.then(
            fn=on_issue_cookie_exchange,
            inputs=[auth_token_state, session_id_state],
            outputs=[cookie_exchange_box],
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[cookie_exchange_box],
            outputs=[cookie_exchange_box],
            js=SET_AUTH_COOKIE_JS,
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=resolve_voice_dropdown_update,
            inputs=[voice_list_bridge, voice_dropdown],
            outputs=[voice_dropdown, playback_status_md],
            js=COLLECT_VOICES_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        register_submit_event = reg_confirm_password_input.submit(
            fn=on_register,
            inputs=[
                reg_username_input,
                reg_display_name_input,
                reg_password_input,
                reg_confirm_password_input,
                session_id_state,
                auth_token_state,
            ],
            outputs=auth_transition_outputs,
            concurrency_limit=None,
        )
        register_submit_event.then(
            fn=on_issue_cookie_exchange,
            inputs=[auth_token_state, session_id_state],
            outputs=[cookie_exchange_box],
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[cookie_exchange_box],
            outputs=[cookie_exchange_box],
            js=SET_AUTH_COOKIE_JS,
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=resolve_voice_dropdown_update,
            inputs=[voice_list_bridge, voice_dropdown],
            outputs=[voice_dropdown, playback_status_md],
            js=COLLECT_VOICES_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        guest_event = guest_button.click(
            fn=on_guest_access,
            inputs=[session_id_state, auth_token_state],
            outputs=auth_transition_outputs,
            concurrency_limit=None,
        )
        guest_event.then(
            fn=None,
            inputs=[],
            outputs=[cookie_exchange_box],
            js=CLEAR_AUTH_COOKIE_JS,
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=resolve_voice_dropdown_update,
            inputs=[voice_list_bridge, voice_dropdown],
            outputs=[voice_dropdown, playback_status_md],
            js=COLLECT_VOICES_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        logout_event = logout_button.click(
            fn=on_logout,
            inputs=[auth_token_state, session_id_state],
            outputs=auth_transition_outputs,
            concurrency_limit=None,
        )
        logout_event.then(
            fn=None,
            inputs=[],
            outputs=[cookie_exchange_box],
            js=CLEAR_AUTH_COOKIE_JS,
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        refresh_voices_button.click(
            fn=resolve_voice_dropdown_update,
            inputs=[voice_list_bridge, voice_dropdown],
            outputs=[voice_dropdown, playback_status_md],
            js=COLLECT_VOICES_JS,
            concurrency_limit=None,
        )

        replay_button.click(
            fn=None,
            inputs=[tts_payload_box, voice_dropdown, speed_slider],
            outputs=[playback_status_md],
            js=REPLAY_LATEST_JS,
            concurrency_limit=None,
        )

        stop_speaking_button.click(
            fn=None,
            inputs=[],
            outputs=[playback_status_md],
            js=STOP_SPEAKING_JS,
            concurrency_limit=None,
        )

        audio_input.start_recording(
            fn=None,
            inputs=[],
            outputs=[playback_status_md],
            js=STOP_FOR_RECORDING_JS,
            concurrency_limit=None,
        )

        mode_select_event = mode_dropdown.input(
            fn=handle_mode_select,
            inputs=[
                mode_dropdown,
                active_mode_state,
                session_history,
                transcript_input,
                audio_input,
                session_id_state,
                auth_token_state,
                message_input,
            ],
            outputs=mode_reset_outputs,
            concurrency_limit=None,
        )
        mode_select_event.then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        )

        confirm_switch_event = confirm_mode_switch_button.click(
            fn=confirm_mode_switch,
            inputs=[
                pending_mode_state,
                active_mode_state,
                session_id_state,
                auth_token_state,
            ],
            outputs=mode_reset_outputs,
            concurrency_limit=None,
        )
        confirm_switch_event.then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        )

        cancel_mode_switch_button.click(
            fn=cancel_mode_switch,
            inputs=[active_mode_state, session_id_state, auth_token_state],
            outputs=[
                active_mode_state,
                pending_mode_state,
                mode_dropdown,
                mode_switch_group,
                mode_switch_prompt_md,
            ],
            concurrency_limit=None,
        )

        transcribe_event = transcribe_button.click(
            fn=begin_transcription,
            inputs=[audio_input, in_flight_state, session_id_state, auth_token_state],
            outputs=[
                in_flight_state,
                captured_epoch_state,
                status_banner,
                error_banner,
                *action_buttons,
            ],
            trigger_mode="once",
            show_progress="hidden",
            concurrency_limit=None,
        )
        transcribe_event.then(
            fn=on_transcribe,
            inputs=[
                audio_input,
                in_flight_state,
                session_id_state,
                captured_epoch_state,
                auth_token_state,
            ],
            outputs=[
                transcript_input,
                speech_metadata_state,
                error_banner,
                status_banner,
                in_flight_state,
                *action_buttons,
            ],
            show_progress="minimal",
            concurrency_limit=None,
        )

        send_tr_event = send_transcript_button.click(
            fn=begin_transcript_send,
            inputs=[transcript_input, in_flight_state, session_id_state, auth_token_state],
            outputs=[
                in_flight_state,
                captured_epoch_state,
                status_banner,
                error_banner,
                *action_buttons,
            ],
            trigger_mode="once",
            show_progress="hidden",
            concurrency_limit=None,
        )
        send_tr_reply_event = send_tr_event.then(
            fn=on_send_transcript,
            inputs=[
                transcript_input,
                session_history,
                speech_metadata_state,
                feedback_state,
                in_flight_state,
                session_id_state,
                captured_epoch_state,
                active_mode_state,
                auth_token_state,
            ],
            outputs=[
                session_history,
                chatbot,
                transcript_input,
                audio_input,
                speech_metadata_state,
                feedback_state,
                grammar_feedback_md,
                vocab_feedback_md,
                speech_metrics_group,
                speech_metrics_md,
                improvement_feedback_md,
                pronunciation_fluency_group,
                pronunciation_fluency_md,
                error_banner,
                status_banner,
                in_flight_state,
                *action_buttons,
                tts_payload_box,
            ],
            show_progress="minimal",
            concurrency_limit=None,
        )
        send_tr_reply_event.then(
            fn=None,
            inputs=[tts_payload_box, auto_speak_checkbox, voice_dropdown, speed_slider],
            outputs=[playback_status_md],
            js=AUTO_SPEAK_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        clear_recording_button.click(
            fn=clear_recording_with_phase6,
            inputs=[session_id_state, auth_token_state],
            outputs=[
                audio_input,
                transcript_input,
                speech_metadata_state,
                pronunciation_fluency_group,
                pronunciation_fluency_md,
                error_banner,
                status_banner,
            ],
            concurrency_limit=None,
        )

        send_event = send_button.click(
            fn=begin_typed_send,
            inputs=[message_input, in_flight_state, session_id_state, auth_token_state],
            outputs=[
                in_flight_state,
                captured_epoch_state,
                status_banner,
                error_banner,
                *action_buttons,
            ],
            trigger_mode="once",
            show_progress="hidden",
            concurrency_limit=None,
        )
        send_reply_event = send_event.then(
            fn=on_send_text,
            inputs=[
                message_input,
                session_history,
                feedback_state,
                in_flight_state,
                session_id_state,
                captured_epoch_state,
                active_mode_state,
                auth_token_state,
            ],
            outputs=[
                session_history,
                chatbot,
                message_input,
                feedback_state,
                grammar_feedback_md,
                vocab_feedback_md,
                speech_metrics_group,
                speech_metrics_md,
                improvement_feedback_md,
                pronunciation_fluency_group,
                pronunciation_fluency_md,
                error_banner,
                status_banner,
                in_flight_state,
                *action_buttons,
                tts_payload_box,
            ],
            show_progress="minimal",
            concurrency_limit=None,
        )
        send_reply_event.then(
            fn=None,
            inputs=[tts_payload_box, auto_speak_checkbox, voice_dropdown, speed_slider],
            outputs=[playback_status_md],
            js=AUTO_SPEAK_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        submit_event = message_input.submit(
            fn=begin_typed_send,
            inputs=[message_input, in_flight_state, session_id_state, auth_token_state],
            outputs=[
                in_flight_state,
                captured_epoch_state,
                status_banner,
                error_banner,
                *action_buttons,
            ],
            trigger_mode="once",
            show_progress="hidden",
            concurrency_limit=None,
        )
        submit_reply_event = submit_event.then(
            fn=on_send_text,
            inputs=[
                message_input,
                session_history,
                feedback_state,
                in_flight_state,
                session_id_state,
                captured_epoch_state,
                active_mode_state,
                auth_token_state,
            ],
            outputs=[
                session_history,
                chatbot,
                message_input,
                feedback_state,
                grammar_feedback_md,
                vocab_feedback_md,
                speech_metrics_group,
                speech_metrics_md,
                improvement_feedback_md,
                pronunciation_fluency_group,
                pronunciation_fluency_md,
                error_banner,
                status_banner,
                in_flight_state,
                *action_buttons,
                tts_payload_box,
            ],
            show_progress="minimal",
            concurrency_limit=None,
        )
        submit_reply_event.then(
            fn=None,
            inputs=[tts_payload_box, auto_speak_checkbox, voice_dropdown, speed_slider],
            outputs=[playback_status_md],
            js=AUTO_SPEAK_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        reset_event = reset_button.click(
            fn=reset_conversation_with_phase7,
            inputs=[session_id_state, active_mode_state, auth_token_state],
            outputs=mode_reset_outputs,
            concurrency_limit=None,
        )
        reset_event.then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=on_nav_practice,
            inputs=[],
            outputs=[workspace_tabs],
            concurrency_limit=None,
        )

        nav_practice_button.click(
            fn=on_nav_practice,
            inputs=[],
            outputs=[workspace_tabs],
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        )

        nav_progress_button.click(
            fn=on_nav_progress,
            inputs=[],
            outputs=[workspace_tabs],
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        )

        nav_memory_button.click(
            fn=on_nav_memory,
            inputs=[],
            outputs=[workspace_tabs],
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        )

        nav_settings_button.click(
            fn=on_nav_settings,
            inputs=[],
            outputs=[workspace_tabs],
            concurrency_limit=None,
        ).then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        )

        for _appearance_ctrl in (
            theme_radio,
            accent_radio,
            font_radio,
            text_size_slider,
        ):
            _appearance_ctrl.input(
                fn=None,
                inputs=[theme_radio, accent_radio, font_radio, text_size_slider],
                outputs=[appearance_status_md],
                js=APPLY_APPEARANCE_JS,
                concurrency_limit=None,
            )

        reset_appearance_button.click(
            fn=resolve_appearance_defaults,
            inputs=[],
            outputs=[
                theme_radio,
                accent_radio,
                font_radio,
                text_size_slider,
                appearance_status_md,
            ],
            js=RESET_APPEARANCE_JS,
            concurrency_limit=None,
        )

        refresh_progress_button.click(
            fn=on_refresh_progress,
            inputs=[auth_token_state, session_id_state],
            outputs=progress_dashboard_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        )

        recent_history_click = recent_history_radio.input(
            fn=on_resume_conversation,
            inputs=[
                recent_history_radio,
                session_id_state,
                auth_token_state,
                message_input,
                transcript_input,
                audio_input,
            ],
            outputs=[*mode_reset_outputs, history_status_banner, history_error_banner],
            concurrency_limit=None,
        )
        recent_history_click.then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=on_switch_to_practice_if_ok,
            inputs=[history_error_banner],
            outputs=[workspace_tabs],
            concurrency_limit=None,
        )

        resume_event = resume_conversation_button.click(
            fn=on_resume_conversation,
            inputs=[
                saved_conversations_dropdown,
                session_id_state,
                auth_token_state,
                message_input,
                transcript_input,
                audio_input,
            ],
            outputs=[*mode_reset_outputs, history_status_banner, history_error_banner],
            concurrency_limit=None,
        )
        resume_event.then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=on_switch_to_practice_if_ok,
            inputs=[history_error_banner],
            outputs=[workspace_tabs],
            concurrency_limit=None,
        )

        rename_conversation_button.click(
            fn=on_request_rename_conv,
            inputs=[saved_conversations_dropdown, session_id_state, auth_token_state],
            outputs=[
                rename_conv_group,
                rename_conv_input,
                history_status_banner,
                history_error_banner,
            ],
            concurrency_limit=None,
        )

        confirm_rename_conv_button.click(
            fn=on_confirm_rename_conv,
            inputs=[
                saved_conversations_dropdown,
                rename_conv_input,
                session_id_state,
                auth_token_state,
            ],
            outputs=[rename_conv_group, rename_conv_input, *progress_dashboard_outputs],
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        )

        cancel_rename_conv_button.click(
            fn=on_cancel_rename_conv,
            inputs=[],
            outputs=[rename_conv_group, rename_conv_input],
            concurrency_limit=None,
        )

        delete_conversation_button.click(
            fn=on_request_delete_conv,
            inputs=[saved_conversations_dropdown, session_id_state, auth_token_state],
            outputs=[
                delete_conv_confirm_group,
                delete_conv_prompt_md,
                history_status_banner,
                history_error_banner,
            ],
            concurrency_limit=None,
        )

        confirm_delete_conv_event = confirm_delete_conv_button.click(
            fn=on_confirm_delete_conv,
            inputs=[
                saved_conversations_dropdown,
                active_mode_state,
                session_id_state,
                auth_token_state,
            ],
            outputs=[*mode_reset_outputs, *progress_dashboard_outputs],
            concurrency_limit=None,
        )
        confirm_delete_conv_event.then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=on_sync_recent_history,
            inputs=[auth_token_state, session_id_state],
            outputs=[recent_history_radio],
            concurrency_limit=None,
        )

        cancel_delete_conv_button.click(
            fn=on_cancel_delete_conv,
            inputs=[],
            outputs=[delete_conv_confirm_group, delete_conv_prompt_md],
            concurrency_limit=None,
        )

        delete_all_data_button.click(
            fn=on_request_delete_all,
            inputs=[session_id_state, auth_token_state],
            outputs=[
                delete_all_confirm_group,
                history_status_banner,
                history_error_banner,
            ],
            concurrency_limit=None,
        )

        confirm_delete_all_event = confirm_delete_all_button.click(
            fn=on_confirm_delete_all,
            inputs=[active_mode_state, session_id_state, auth_token_state],
            outputs=[*mode_reset_outputs, *progress_dashboard_outputs],
            concurrency_limit=None,
        )
        confirm_delete_all_event.then(
            fn=None,
            inputs=[tts_payload_box],
            outputs=[playback_status_md],
            js=CANCEL_ON_RESET_JS,
            concurrency_limit=None,
        ).then(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        cancel_delete_all_button.click(
            fn=on_cancel_delete_all,
            inputs=[],
            outputs=[delete_all_confirm_group],
            concurrency_limit=None,
        )

        confirm_memory_action_button.click(
            fn=on_confirm_memory_action,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        )

        reject_memory_action_button.click(
            fn=on_reject_memory_action,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        )

        memory_mode_radio.input(
            fn=on_change_memory_mode,
            inputs=[memory_mode_radio, auth_token_state, session_id_state],
            outputs=[memory_mode_radio, *my_memory_outputs],
            concurrency_limit=None,
        )

        personal_memory_enabled_checkbox.input(
            fn=on_toggle_personal_memory,
            inputs=[personal_memory_enabled_checkbox, auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        memory_selector_dropdown.input(
            fn=on_select_memory,
            inputs=[memory_selector_dropdown, auth_token_state, session_id_state],
            outputs=[edit_memory_category_dropdown, edit_memory_text_input],
            concurrency_limit=None,
        )

        approve_selected_memory_button.click(
            fn=on_approve_selected_memory,
            inputs=[memory_selector_dropdown, auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        )

        approve_all_pending_button.click(
            fn=on_approve_all_pending,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        )

        save_memory_edit_button.click(
            fn=on_save_memory_edit,
            inputs=[
                memory_selector_dropdown,
                edit_memory_category_dropdown,
                edit_memory_text_input,
                auth_token_state,
                session_id_state,
            ],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        )

        delete_selected_memory_button.click(
            fn=on_delete_selected_memory,
            inputs=[memory_selector_dropdown, auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        )

        add_memory_button.click(
            fn=on_add_manual_memory,
            inputs=[
                add_memory_category_dropdown,
                add_memory_text_input,
                auth_token_state,
                session_id_state,
            ],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        )

        refresh_memory_button.click(
            fn=on_refresh_memory,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        ).then(
            fn=on_sync_memory_mode_radio,
            inputs=[auth_token_state, session_id_state],
            outputs=[memory_mode_radio],
            concurrency_limit=None,
        )

        clean_invalid_memories_button.click(
            fn=on_clean_invalid_memories,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        )

        clear_all_memories_button.click(
            fn=on_request_clear_all_memories,
            inputs=[auth_token_state, session_id_state],
            outputs=[
                clear_all_memories_confirm_group,
                memory_status_banner,
                memory_error_banner,
            ],
            concurrency_limit=None,
        )

        confirm_clear_all_memories_button.click(
            fn=on_confirm_clear_all_memories,
            inputs=[auth_token_state, session_id_state],
            outputs=my_memory_outputs,
            concurrency_limit=None,
        )

        cancel_clear_all_memories_button.click(
            fn=on_cancel_clear_all_memories,
            inputs=[],
            outputs=[clear_all_memories_confirm_group],
            concurrency_limit=None,
        )

    return demo


def _is_https_request(request: FastAPIRequest) -> bool:
    return is_https_request(request)


def create_web_app(
    *,
    service: GeminiConversationService | None = None,
    speech_service: GeminiSpeechService | None = None,
    feedback_service: GeminiFeedbackService | None = None,
    auth_service: AuthService | None = None,
    learning_service: LearningService | None = None,
    personal_memory_service: PersonalMemoryService | None = None,
    include_gradio: bool = False,
) -> FastAPI:
    """Create FastAPI app with /api JSON routes, HttpOnly cookie auth, and optional /gradio."""
    active_auth = _get_auth_service(auth_service)
    active_pm = _get_personal_memory_service(
        personal_memory_service, active_auth, learning_service
    )
    active_learning = _get_learning_service(learning_service, active_auth, active_pm)
    active_conv = service if service is not None else _get_services()[0]
    active_speech = speech_service if speech_service is not None else _get_services()[1]
    active_feedback = (
        feedback_service
        if feedback_service is not None
        else GeminiFeedbackService(conversation_service=active_conv)
    )
    web_app = FastAPI(title=APP_TITLE)

    from api.routes import APIError  # local import avoids circularity

    @web_app.exception_handler(APIError)
    async def api_error_handler(_request: FastAPIRequest, exc: APIError) -> JSONResponse:
        return JSONResponse(
            {"detail": exc.detail, "error_code": exc.error_code},
            status_code=exc.status_code,
            headers=exc.headers,
        )

    web_app.include_router(
        create_api_router(
            auth_service=active_auth,
            learning_service=active_learning,
            personal_memory_service=active_pm,
            speech_service=active_speech,
            feedback_service=active_feedback,
        )
    )

    @web_app.get("/health")
    def healthcheck() -> dict[str, str]:
        """Lightweight liveness check for local and cloud hosting probes."""
        return {"status": "ok"}

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        web_app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @web_app.get("/")
        def serve_frontend() -> FileResponse:
            return FileResponse(str(static_dir / "index.html"))

    if include_gradio:
        from urllib.parse import urlparse

        def _require_same_origin(request: FastAPIRequest) -> None:
            origin = (request.headers.get("origin") or "").strip()
            host = (request.headers.get("host") or "").strip().lower()
            if origin and host and urlparse(origin).netloc.lower() != host:
                raise APIError(403, "ORIGIN_FORBIDDEN", "Cross-origin request rejected.")

        @web_app.post("/speakmate-auth/set-cookie")
        async def set_auth_cookie(request: FastAPIRequest) -> JSONResponse:
            _require_same_origin(request)
            try:
                body = await request.json()
            except Exception:
                body = {}
            code = str(body.get("code") or "") if isinstance(body, dict) else ""
            token = active_auth.consume_cookie_exchange_code(code)
            if not token:
                return JSONResponse({"ok": False}, status_code=401)
            resp = JSONResponse({"ok": True})
            resp.set_cookie(
                key=AUTH_COOKIE_NAME,
                value=token,
                max_age=int(active_auth._session_ttl_seconds),
                httponly=True,
                samesite="lax",
                secure=is_https_request(request),
                path="/",
            )
            return resp

        @web_app.post("/speakmate-auth/clear-cookie")
        async def clear_auth_cookie(request: FastAPIRequest) -> JSONResponse:
            _require_same_origin(request)
            cookie_tok = request.cookies.get(AUTH_COOKIE_NAME)
            if cookie_tok:
                active_auth.revoke_session(cookie_tok)
            resp = JSONResponse({"ok": True})
            resp.delete_cookie(
                key=AUTH_COOKIE_NAME,
                path="/",
                httponly=True,
                samesite="lax",
                secure=is_https_request(request),
            )
            return resp

        demo = build_app(
            service=active_conv,
            speech_service=active_speech,
            feedback_service=active_feedback,
            auth_service=active_auth,
            learning_service=active_learning,
            personal_memory_service=active_pm,
        )
        return gr.mount_gradio_app(web_app, demo, path="/gradio", css=SPEAKMATE_CSS)

    @web_app.get("/gradio")
    @web_app.get("/gradio/")
    def redirect_gradio_disabled() -> RedirectResponse:
        return RedirectResponse(url="/", status_code=307)

    return web_app


def main() -> None:
    """Launch SpeakMate AI web server (localhost by default, or HOST/PORT in hosting)."""
    load_settings(require_api_key=True, require_model=True)
    _get_auth_service()
    _get_personal_memory_service()
    _get_learning_service()
    _get_services()
    _get_feedback_service()
    enable_gradio = os.getenv("SPEAKMATE_ENABLE_GRADIO", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    web_app = create_web_app(include_gradio=enable_gradio)
    host = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
    raw_port = os.getenv("PORT", "7860").strip() or "7860"
    try:
        port = int(raw_port)
    except ValueError:
        port = 7860
    trust_proxy = os.getenv("SPEAKMATE_TRUST_PROXY_HEADERS", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    default_proxy_cidrs = "127.0.0.1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,100.64.0.0/10"
    forwarded_ips = (
        os.getenv("SPEAKMATE_FORWARDED_ALLOW_IPS", default_proxy_cidrs).strip()
        or default_proxy_cidrs
    )
    uvicorn.run(
        web_app,
        host=host,
        port=port,
        workers=1,
        proxy_headers=trust_proxy,
        forwarded_allow_ips=forwarded_ips if trust_proxy else None,
    )


if __name__ == "__main__":
    main()
