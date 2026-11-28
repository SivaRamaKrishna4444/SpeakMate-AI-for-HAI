"""FastAPI JSON API router for SpeakMate AI custom frontend (Phase 10D).

Reuses AuthService, LearningService, PersonalMemoryService, GeminiSpeechService,
and GeminiFeedbackService without duplicating business logic.
"""

from __future__ import annotations

import logging
import os
import secrets
import tempfile
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from data.database import DatabaseError, SavedTurnRecord
from services.auth_service import (
    AuthError,
    AuthService,
    AuthSession,
    AuthorizationError,
    DuplicateAccountError,
    InvalidCredentialsError,
    LoginThrottledError,
)
from services.feedback_service import GeminiFeedbackService
from services.gemini_service import GeminiServiceError
from services.learning_service import LearningService
from services.personal_memory_service import (
    CATEGORY_LABELS,
    MEMORY_MODE_LABELS,
    PersonalMemoryService,
)
from services.speech_service import GeminiSpeechService, SpeechServiceError
from utils.practice_modes import DEFAULT_PRACTICE_MODE, PRACTICE_MODE_NAMES, PRACTICE_MODES, get_practice_mode

logger = logging.getLogger("speakmate.api")

AUTH_COOKIE_NAME = "speakmate_session"
MAX_AUDIO_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
RECORDING_TTL_SECONDS = 900.0  # 15 minutes
MAX_RECORDINGS_PER_SESSION = 5

ALLOWED_AUDIO_EXTENSIONS: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
}


class RegisterRequest(BaseModel):
    username: str = ""
    display_name: str = ""
    password: str = ""
    confirm_password: str = ""


class LoginRequest(BaseModel):
    username: str = ""
    password: str = ""


class ModeSwitchRequest(BaseModel):
    practice_mode: str = DEFAULT_PRACTICE_MODE


class TurnRequest(BaseModel):
    message: str = ""
    practice_mode: str = DEFAULT_PRACTICE_MODE
    history: list[dict[str, str]] = Field(default_factory=list)
    conversation_id: str | None = None
    recording_id: str | None = None
    expected_epoch: int | None = None


class RenameConversationRequest(BaseModel):
    title: str = ""


class MemorySettingsRequest(BaseModel):
    memory_mode: str | None = None
    enabled: bool | None = None


class MemoryCreateRequest(BaseModel):
    category: str = ""
    fact_text: str = ""
    approve: bool = True


class MemoryUpdateRequest(BaseModel):
    category: str | None = None
    fact_text: str | None = None
    approve: bool = True


class DisplayNameUpdateRequest(BaseModel):
    display_name: str = ""


class UsernameUpdateRequest(BaseModel):
    username: str = ""
    current_password: str = ""


class ChangePasswordRequest(BaseModel):
    current_password: str = ""
    new_password: str = ""
    confirm_password: str = ""


def _is_trusted_proxy_peer(request: Request) -> bool:
    """Return True if client peer is absent (in-process) or a loopback/private/CGNAT proxy IP."""
    client = getattr(request, "client", None)
    if client is None or not getattr(client, "host", None):
        return True
    import ipaddress

    try:
        addr = ipaddress.ip_address(str(client.host).strip())
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    if addr.version == 4:
        trusted_v4 = (
            ipaddress.ip_network("10.0.0.0/8"),
            ipaddress.ip_network("172.16.0.0/12"),
            ipaddress.ip_network("192.168.0.0/16"),
            ipaddress.ip_network("100.64.0.0/10"),
        )
        return any(addr in net for net in trusted_v4)
    return addr in ipaddress.ip_network("fc00::/7")


def is_https_request(request: Request) -> bool:
    """Return True for direct HTTPS or trusted reverse-proxy HTTPS requests."""
    if request.url.scheme == "https":
        return True
    trust_proxy = os.getenv("SPEAKMATE_TRUST_PROXY_HEADERS", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if trust_proxy and _is_trusted_proxy_peer(request):
        proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        return proto == "https"
    return False


class APIError(HTTPException):
    """HTTPException carrying a machine-readable `error_code` for frontend handling."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        detail: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=detail, headers=headers)
        self.error_code = error_code


def _require_csrf(request: Request) -> None:
    """Enforce custom-header + same-origin check on state-changing API routes."""
    x_req = (request.headers.get("x-requested-with") or "").strip().lower()
    x_csrf = (request.headers.get("x-speakmate-csrf") or "").strip()
    if x_req != "xmlhttprequest" and not x_csrf:
        raise APIError(403, "CSRF_REQUIRED", "CSRF header required.")
    origin = (request.headers.get("origin") or "").strip()
    host = (request.headers.get("host") or "").strip().lower()
    if origin and host:
        parsed = urlparse(origin)
        if parsed.netloc.lower() != host:
            raise APIError(403, "ORIGIN_FORBIDDEN", "Cross-origin request rejected.")


def _set_auth_cookie(resp: JSONResponse, token: str, ttl_seconds: float, request: Request) -> None:
    resp.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        max_age=int(ttl_seconds),
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )


def _clear_auth_cookie(resp: JSONResponse, request: Request) -> None:
    resp.delete_cookie(
        key=AUTH_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
    )


def _serialize_turn_feedback(turn: SavedTurnRecord | None) -> dict[str, Any] | None:
    if turn is None:
        return None
    fb = dict(turn.feedback or {})
    sm = dict(turn.speech_metrics or {}) if turn.speech_metrics else None
    return {
        "grammar_corrections": fb.get("grammar_corrections") or [],
        "corrected_sentence": turn.corrected_sentence,
        "vocabulary_suggestions": fb.get("vocabulary_suggestions") or [],
        "fluency_tips": fb.get("fluency_tips") or [],
        "personalized_exercise": fb.get("personalized_exercise"),
        "encouragement": turn.encouragement,
        "speech_metrics": sm,
        "pronunciation": (
            {
                "observations_available": bool(fb.get("observations_available")),
                "observations": fb.get("pronunciation_observations") or [],
                "difficult_words_or_sounds": fb.get("difficult_words_or_sounds") or [],
                "stress_and_rhythm_tips": fb.get("stress_and_rhythm_tips") or [],
                "pronunciation_exercise": fb.get("pronunciation_exercise"),
            }
            if turn.input_mode == "spoken"
            else None
        ),
    }


def _serialize_user(session: AuthSession) -> dict[str, Any]:
    return {
        "user_id": session.user_id,
        "username": session.username,
        "display_name": session.display_name,
        "is_authenticated": session.is_authenticated,
        "is_guest": session.is_guest,
    }


def _serialize_pending_action(action: Any) -> dict[str, Any] | None:
    if action is None:
        return None
    return {
        "action_id": action.action_id,
        "action_type": action.action_type,
        "prompt_text": action.prompt_text,
        "candidates": [
            {"category": cat, "fact_text": fact}
            for cat, fact in (getattr(action, "candidates", None) or [])
        ],
        "forget_memory_ids": list(getattr(action, "forget_memory_ids", None) or []),
        "forget_all": bool(getattr(action, "forget_all", False)),
    }


def create_api_router(
    *,
    auth_service: AuthService,
    learning_service: LearningService,
    personal_memory_service: PersonalMemoryService,
    speech_service: GeminiSpeechService,
    feedback_service: GeminiFeedbackService,
) -> APIRouter:
    """Build modular FastAPI APIRouter for the custom frontend."""
    router = APIRouter(prefix="/api", tags=["speakmate-api"])
    state_lock = threading.Lock()
    turn_epochs: dict[str, int] = {}
    recordings: dict[str, dict[str, dict[str, Any]]] = {}
    in_flight_ai: set[str] = set()
    ai_rate_buckets: dict[str, list[float]] = {}

    def _env_int(name: str, default: int) -> int:
        try:
            val = int(os.getenv(name, str(default)).strip())
            return max(1, val)
        except ValueError:
            return default

    def _acquire_ai_slot(session: AuthSession, kind: str) -> None:
        """Enforce 1 concurrent AI call/session + sliding-window RPM & guest aggregate caps."""
        now = time.monotonic()
        cutoff = now - 60.0
        limit = (
            _env_int("SPEAKMATE_TRANSCRIBE_RPM", 10)
            if kind == "transcribe"
            else _env_int("SPEAKMATE_CHAT_RPM", 15)
        )
        guest_global_limit = _env_int("SPEAKMATE_GUEST_GLOBAL_AI_RPM", 60)
        bucket_key = f"{kind}:{session.token}"

        with state_lock:
            if session.token in in_flight_ai:
                raise APIError(
                    429,
                    "RATE_LIMITED",
                    "Another AI request is already in progress. Please wait a moment.",
                    headers={"Retry-After": "2"},
                )

            hist = [ts for ts in ai_rate_buckets.get(bucket_key, []) if ts > cutoff]
            if len(hist) >= limit:
                retry_after = max(1, int(60 - (now - hist[0])) + 1)
                ai_rate_buckets[bucket_key] = hist
                raise APIError(
                    429,
                    "RATE_LIMITED",
                    f"Rate limit reached. Please wait {retry_after} second(s) before trying again.",
                    headers={"Retry-After": str(retry_after)},
                )

            if session.is_guest:
                g_hist = [ts for ts in ai_rate_buckets.get("guest:global", []) if ts > cutoff]
                if len(g_hist) >= guest_global_limit:
                    retry_after = max(1, int(60 - (now - g_hist[0])) + 1)
                    ai_rate_buckets["guest:global"] = g_hist
                    raise APIError(
                        429,
                        "RATE_LIMITED",
                        "Guest AI capacity is temporarily busy. Please wait a moment or sign in.",
                        headers={"Retry-After": str(retry_after)},
                    )
                g_hist.append(now)
                ai_rate_buckets["guest:global"] = g_hist

            hist.append(now)
            ai_rate_buckets[bucket_key] = hist
            in_flight_ai.add(session.token)

    def _release_ai_slot(token: str) -> None:
        with state_lock:
            in_flight_ai.discard(token)

    def _get_epoch(token: str) -> int:
        with state_lock:
            return turn_epochs.get(token, 0)

    def _bump_epoch(token: str) -> int:
        with state_lock:
            nxt = turn_epochs.get(token, 0) + 1
            turn_epochs[token] = nxt
            recordings.pop(token, None)
            return nxt

    def _clear_token_state(token: str | None) -> None:
        if not token:
            return
        with state_lock:
            turn_epochs.pop(token, None)
            recordings.pop(token, None)

    def _store_recording(token: str, transcript: str, speech_metadata: dict[str, Any]) -> str:
        rec_id = secrets.token_urlsafe(16)
        now = time.monotonic()
        with state_lock:
            bucket = recordings.setdefault(token, {})
            expired = [
                k for k, v in bucket.items() if (now - float(v["created_at"])) > RECORDING_TTL_SECONDS
            ]
            for k in expired:
                bucket.pop(k, None)
            if len(bucket) >= MAX_RECORDINGS_PER_SESSION:
                oldest = min(bucket.items(), key=lambda item: float(item[1]["created_at"]))[0]
                bucket.pop(oldest, None)
            bucket[rec_id] = {
                "transcript": transcript,
                "speech_metadata": speech_metadata,
                "created_at": now,
            }
        return rec_id

    def _pop_recording(token: str, recording_id: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with state_lock:
            bucket = recordings.get(token, {})
            item = bucket.pop(recording_id, None)
        if item is None:
            return None
        if (now - float(item["created_at"])) > RECORDING_TTL_SECONDS:
            return None
        return item

    def _require_session(request: Request) -> tuple[AuthSession, str, str]:
        cookie_tok = request.cookies.get(AUTH_COOKIE_NAME)
        resolved = auth_service.resolve_cookie_session(cookie_tok)
        if resolved is None:
            raise APIError(401, "SESSION_EXPIRED", "Please sign in or continue as Guest.")
        return resolved

    def _fresh_greeting(session: AuthSession, mode_name: str) -> str:
        resolved = get_practice_mode(mode_name).name
        is_ret = (
            bool(personal_memory_service.list_memories(session.token, session.session_id, status="approved"))
            if session.is_guest
            else learning_service.has_any_saved_history(
                auth_token=session.token, session_id=session.session_id
            )
        )
        return personal_memory_service.get_personalized_opening_message(
            auth_token=session.token,
            session_id=session.session_id,
            practice_mode=resolved,
            is_returning=is_ret,
        )

    # ------------------------------------------------------------------
    # Auth & Session Endpoints
    # ------------------------------------------------------------------

    @router.post("/auth/register")
    def api_register(payload: RegisterRequest, request: Request) -> JSONResponse:
        _require_csrf(request)
        prior = request.cookies.get(AUTH_COOKIE_NAME)
        if prior:
            _clear_token_state(prior)
            personal_memory_service.clear_guest_state(prior)
            auth_service.revoke_session(prior)
        sid = uuid.uuid4().hex
        try:
            session = auth_service.register_account(
                username=payload.username,
                display_name=payload.display_name,
                password=payload.password,
                confirm_password=payload.confirm_password,
                session_id=sid,
            )
        except DuplicateAccountError as exc:
            raise APIError(400, "DUPLICATE_USERNAME", str(exc)) from exc
        except (AuthError, DatabaseError) as exc:
            raise APIError(400, "VALIDATION_ERROR", str(exc)) from exc
        epoch = _bump_epoch(session.token)
        greeting = _fresh_greeting(session, DEFAULT_PRACTICE_MODE)
        resp = JSONResponse(
            {
                "authenticated": True,
                "is_guest": False,
                "user": _serialize_user(session),
                "active_mode": DEFAULT_PRACTICE_MODE,
                "active_conversation_id": "",
                "messages": [{"role": "assistant", "content": greeting}],
                "turn_epoch": epoch,
            }
        )
        _set_auth_cookie(resp, session.token, auth_service._session_ttl_seconds, request)
        return resp

    @router.post("/auth/login")
    def api_login(payload: LoginRequest, request: Request) -> JSONResponse:
        _require_csrf(request)
        prior = request.cookies.get(AUTH_COOKIE_NAME)
        if prior:
            _clear_token_state(prior)
            personal_memory_service.clear_guest_state(prior)
            auth_service.revoke_session(prior)
        sid = uuid.uuid4().hex
        try:
            session = auth_service.login(
                username=payload.username,
                password=payload.password,
                session_id=sid,
            )
        except LoginThrottledError as exc:
            raise APIError(429, "RATE_LIMITED", str(exc)) from exc
        except (AuthError, DatabaseError) as exc:
            raise APIError(401, "INVALID_CREDENTIALS", str(exc)) from exc
        epoch = _bump_epoch(session.token)
        greeting = _fresh_greeting(session, DEFAULT_PRACTICE_MODE)
        resp = JSONResponse(
            {
                "authenticated": True,
                "is_guest": False,
                "user": _serialize_user(session),
                "active_mode": DEFAULT_PRACTICE_MODE,
                "active_conversation_id": "",
                "messages": [{"role": "assistant", "content": greeting}],
                "turn_epoch": epoch,
            }
        )
        _set_auth_cookie(resp, session.token, auth_service._session_ttl_seconds, request)
        return resp

    @router.post("/auth/guest")
    def api_guest(request: Request) -> JSONResponse:
        _require_csrf(request)
        prior = request.cookies.get(AUTH_COOKIE_NAME)
        if prior:
            _clear_token_state(prior)
            personal_memory_service.clear_guest_state(prior)
            auth_service.revoke_session(prior)
        sid = uuid.uuid4().hex
        session = auth_service.start_guest_session(sid)
        epoch = _bump_epoch(session.token)
        greeting = _fresh_greeting(session, DEFAULT_PRACTICE_MODE)
        resp = JSONResponse(
            {
                "authenticated": False,
                "is_guest": True,
                "user": _serialize_user(session),
                "active_mode": DEFAULT_PRACTICE_MODE,
                "active_conversation_id": "",
                "messages": [{"role": "assistant", "content": greeting}],
                "turn_epoch": epoch,
            }
        )
        _set_auth_cookie(resp, session.token, auth_service._session_ttl_seconds, request)
        return resp

    @router.post("/auth/logout")
    def api_logout(request: Request) -> JSONResponse:
        _require_csrf(request)
        cookie_tok = request.cookies.get(AUTH_COOKIE_NAME)
        if cookie_tok:
            _clear_token_state(cookie_tok)
            personal_memory_service.clear_guest_state(cookie_tok)
            auth_service.revoke_session(cookie_tok)
        resp = JSONResponse({"ok": True})
        _clear_auth_cookie(resp, request)
        return resp

    @router.get("/auth/session")
    def api_restore_session(request: Request) -> dict[str, Any]:
        cookie_tok = request.cookies.get(AUTH_COOKIE_NAME)
        resolved = auth_service.resolve_cookie_session(cookie_tok)
        if resolved is None:
            return {"authenticated": False, "is_guest": False, "user": None}
        session, saved_mode, saved_conv_id = resolved
        mode_name = get_practice_mode(saved_mode).name
        messages: list[dict[str, str]]
        latest_feedback: dict[str, Any] | None = None
        active_cid = ""
        if session.is_authenticated and saved_conv_id:
            try:
                summary, hist, turns = learning_service.load_conversation(
                    auth_token=session.token,
                    session_id=session.session_id,
                    conversation_id=saved_conv_id,
                )
                mode_name = summary.practice_mode
                active_cid = summary.conversation_id
                messages = hist
                latest_feedback = _serialize_turn_feedback(turns[-1] if turns else None)
            except (AuthorizationError, DatabaseError):
                messages = [{"role": "assistant", "content": _fresh_greeting(session, mode_name)}]
        else:
            messages = [{"role": "assistant", "content": _fresh_greeting(session, mode_name)}]
        return {
            "authenticated": session.is_authenticated,
            "is_guest": session.is_guest,
            "user": _serialize_user(session),
            "active_mode": mode_name,
            "active_conversation_id": active_cid,
            "messages": messages,
            "latest_feedback": latest_feedback,
            "turn_epoch": _get_epoch(session.token),
        }

    # ------------------------------------------------------------------
    # Modes & Chat Endpoints
    # ------------------------------------------------------------------

    @router.get("/modes")
    def api_modes() -> dict[str, Any]:
        return {
            "default_mode": DEFAULT_PRACTICE_MODE,
            "modes": [
                {
                    "name": PRACTICE_MODES[name].name,
                    "description": PRACTICE_MODES[name].short_description,
                    "short_description": PRACTICE_MODES[name].short_description,
                    "scenario_info": PRACTICE_MODES[name].scenario_info,
                    "opening_message": PRACTICE_MODES[name].opening_message,
                }
                for name in PRACTICE_MODE_NAMES
            ],
        }

    @router.post("/chat/new")
    def api_new_chat(payload: ModeSwitchRequest, request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        resolved = get_practice_mode(payload.practice_mode).name
        epoch = _bump_epoch(session.token)
        if session.is_authenticated:
            auth_service.update_active_context(
                session.token, active_mode=resolved, active_conversation_id=""
            )
        greeting = _fresh_greeting(session, resolved)
        return {
            "practice_mode": resolved,
            "conversation_id": "",
            "messages": [{"role": "assistant", "content": greeting}],
            "turn_epoch": epoch,
        }

    @router.post("/chat/mode")
    def api_switch_mode(payload: ModeSwitchRequest, request: Request) -> dict[str, Any]:
        return api_new_chat(payload, request)

    @router.post("/speech/transcribe")
    def api_transcribe(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)

        filename = (file.filename or "recording.wav").strip()
        ext = Path(filename).suffix.lower() or ".wav"
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Unsupported audio format. Please upload WAV, MP3, WebM, OGG, M4A, or FLAC.",
            )
        content_type = (file.content_type or "").split(";")[0].strip().lower()
        if content_type and not (
            content_type.startswith("audio/") or content_type == "application/octet-stream"
        ):
            raise HTTPException(status_code=400, detail="Invalid audio MIME type.")

        raw_bytes = file.file.read(MAX_AUDIO_UPLOAD_BYTES + 1)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Audio recording is empty.")
        if len(raw_bytes) > MAX_AUDIO_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413, detail="Audio recording exceeds the 10 MB upload limit."
            )

        _acquire_ai_slot(session, "transcribe")
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name

            transcription = speech_service.transcribe_audio(tmp_path)
            pron = transcription.pronunciation
            speech_metadata = {
                "duration_seconds": transcription.duration_seconds,
                "acoustic_analysis": (
                    asdict(transcription.acoustic_analysis)
                    if transcription.acoustic_analysis is not None
                    else {}
                ),
                "pronunciation": (
                    asdict(pron)
                    if pron is not None
                    else {
                        "observations_available": False,
                        "observations": [],
                        "difficult_words_or_sounds": [],
                        "stress_and_rhythm_tips": [],
                        "pronunciation_exercise": None,
                    }
                ),
                "original_transcript": transcription.transcript,
            }
            recording_id = _store_recording(
                session.token, transcription.transcript, speech_metadata
            )
            return {
                "recording_id": recording_id,
                "transcript": transcription.transcript,
                "speech_metadata": speech_metadata,
            }
        except SpeechServiceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            _release_ai_slot(session.token)
            if tmp_path:
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except OSError:
                    pass

    @router.post("/chat/turn")
    def api_chat_turn(payload: TurnRequest, request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)

        current_epoch = _get_epoch(session.token)
        if payload.expected_epoch is not None and payload.expected_epoch != current_epoch:
            raise HTTPException(
                status_code=409, detail="Conversation state changed; stale turn discarded."
            )

        user_text = (payload.message or "").strip()
        if not user_text:
            raise HTTPException(status_code=400, detail="Please enter or transcribe a message.")
        if len(user_text) > 4000:
            raise HTTPException(status_code=400, detail="Message is too long (maximum 4000 characters).")

        resolved_mode = get_practice_mode(payload.practice_mode).name
        saved_conv_id = (payload.conversation_id or "").strip()
        if session.is_authenticated and saved_conv_id:
            try:
                summary, server_history, _turns = learning_service.load_conversation(
                    auth_token=session.token,
                    session_id=session.session_id,
                    conversation_id=saved_conv_id,
                )
                resolved_mode = summary.practice_mode
                effective_history: list[dict[str, str]] = server_history
            except AuthorizationError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except DatabaseError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        else:
            effective_history = [
                {
                    "role": str(m.get("role")),
                    "content": str(m.get("content") or "")[:4000],
                }
                for m in (payload.history or [])[-12:]
                if isinstance(m, dict)
                and m.get("role") in {"user", "assistant"}
                and str(m.get("content") or "").strip()
            ]

        is_spoken = False
        speech_metadata: dict[str, Any] = {}
        original_transcript: str | None = None
        duration_seconds: float | None = None

        if payload.recording_id:
            rec = _pop_recording(session.token, payload.recording_id.strip())
            if rec is None:
                raise HTTPException(
                    status_code=400,
                    detail="Recording expired or does not belong to this session.",
                )
            is_spoken = True
            speech_metadata = dict(rec["speech_metadata"])
            original_transcript = str(rec["transcript"])
            dur = speech_metadata.get("duration_seconds")
            duration_seconds = float(dur) if isinstance(dur, (int, float)) else None

        _acquire_ai_slot(session, "chat")
        try:
            memory_summary = learning_service.build_bounded_memory_prompt_block(
                auth_token=session.token,
                session_id=session.session_id,
                current_user_message=user_text,
                practice_mode=resolved_mode,
                history=effective_history,
            )

            try:
                turn_res = feedback_service.generate_turn_feedback(
                    user_text,
                    effective_history,
                    is_spoken=is_spoken,
                    original_transcript=original_transcript,
                    recording_duration_seconds=duration_seconds,
                    practice_mode=resolved_mode,
                    learning_memory_summary=memory_summary,
                )
            except GeminiServiceError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            _release_ai_slot(session.token)

        # Re-check stale turn / revoked session after Gemini call
        if _get_epoch(session.token) != current_epoch:
            raise HTTPException(
                status_code=409, detail="Conversation state changed during generation; turn discarded."
            )
        if auth_service.get_active_session(session.token, session.session_id) is None:
            raise APIError(401, "SESSION_EXPIRED", "Session expired or logged out.")

        controlled_reply = personal_memory_service.apply_name_usage_control(
            session.token,
            session.session_id,
            turn_res.structured.conversation_reply,
            history=effective_history,
            user_text=user_text,
        )
        if controlled_reply != turn_res.structured.conversation_reply:
            turn_res.structured.conversation_reply = controlled_reply

        opening_msg = (
            str(effective_history[0].get("content") or "").strip()
            if effective_history and effective_history[0].get("role") == "assistant"
            else None
        ) or None

        saved_turn_id = ""
        if session.is_authenticated:
            saved = learning_service.save_completed_turn(
                auth_token=session.token,
                session_id=session.session_id,
                conversation_id=saved_conv_id or None,
                client_turn_id=uuid.uuid4().hex,
                practice_mode=resolved_mode,
                turn_result=turn_res,
                speech_metadata=speech_metadata,
                opening_message=opening_msg,
            )
            if saved is not None:
                saved_conv_id = saved.conversation_id
                saved_turn_id = saved.turn_id
                auth_service.update_active_context(
                    session.token,
                    active_mode=resolved_mode,
                    active_conversation_id=saved_conv_id,
                )

        cands: list[tuple[str, str]] = []
        for c in getattr(turn_res.structured, "personal_memory_candidates", []) or []:
            cat = str(getattr(c, "category", "") or "").strip()
            fact = str(getattr(c, "fact", "") or "").strip()
            if cat and fact:
                cands.append((cat, fact))

        pending = personal_memory_service.process_turn_memory_signals(
            auth_token=session.token,
            session_id=session.session_id,
            user_text=user_text,
            practice_mode=resolved_mode,
            extracted_candidates=cands,
            source_turn_id=saved_turn_id,
        )
        auto_save_notice = personal_memory_service.consume_auto_save_notice(session.token)

        sa = turn_res.speech_analysis
        return {
            "reply": controlled_reply,
            "practice_mode": resolved_mode,
            "conversation_id": saved_conv_id,
            "turn_id": saved_turn_id,
            "turn_epoch": current_epoch,
            "feedback": {
                "grammar_corrections": [g.model_dump() for g in turn_res.structured.grammar_corrections],
                "corrected_sentence": turn_res.structured.corrected_sentence,
                "vocabulary_suggestions": [
                    v.model_dump() for v in turn_res.structured.vocabulary_suggestions
                ],
                "fluency_tips": list(turn_res.structured.fluency_tips),
                "personalized_exercise": turn_res.structured.personalized_exercise,
                "encouragement": turn_res.structured.encouragement,
                "parse_warning": turn_res.parse_warning,
            },
            "speech_metrics": (
                {
                    "word_count": sa.word_count,
                    "duration_seconds": sa.duration_seconds,
                    "estimated_wpm": sa.estimated_wpm,
                    "filler_count": sa.filler_count,
                    "filler_frequencies": dict(sa.filler_frequencies),
                    "repetition_events": sa.repetition_events,
                    "additional_repeated_word_count": sa.additional_repeated_word_count,
                    "repeated_words": list(sa.repeated_words),
                    "acoustic_analysis": speech_metadata.get("acoustic_analysis"),
                }
                if is_spoken
                else None
            ),
            "pronunciation": speech_metadata.get("pronunciation") if is_spoken else None,
            "pending_memory": _serialize_pending_action(pending),
            "auto_save_notice": auto_save_notice,
        }

    # ------------------------------------------------------------------
    # History & Progress Endpoints
    # ------------------------------------------------------------------

    @router.get("/conversations")
    def api_list_conversations(
        request: Request, practice_mode: str | None = None
    ) -> dict[str, Any]:
        session, _, _ = _require_session(request)
        if session.is_guest:
            return {"conversations": []}
        convs = learning_service.list_conversations(
            auth_token=session.token,
            session_id=session.session_id,
            practice_mode=practice_mode,
        )
        return {"conversations": [asdict(c) for c in convs]}

    @router.post("/conversations/{conversation_id}/resume")
    def api_resume_conversation(conversation_id: str, request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        try:
            summary, hist, turns = learning_service.load_conversation(
                auth_token=session.token,
                session_id=session.session_id,
                conversation_id=conversation_id,
            )
        except AuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except DatabaseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        epoch = _bump_epoch(session.token)
        auth_service.update_active_context(
            session.token,
            active_mode=summary.practice_mode,
            active_conversation_id=summary.conversation_id,
        )
        return {
            "conversation": asdict(summary),
            "messages": hist,
            "latest_feedback": _serialize_turn_feedback(turns[-1] if turns else None),
            "turn_epoch": epoch,
        }

    @router.patch("/conversations/{conversation_id}")
    def api_rename_conversation(
        conversation_id: str, payload: RenameConversationRequest, request: Request
    ) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        try:
            title = learning_service.rename_conversation(
                auth_token=session.token,
                session_id=session.session_id,
                conversation_id=conversation_id,
                new_title=payload.title,
            )
        except AuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except DatabaseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"conversation_id": conversation_id, "title": title}

    @router.delete("/conversations/{conversation_id}")
    def api_delete_conversation(conversation_id: str, request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, saved_mode, saved_conv_id = _require_session(request)
        try:
            learning_service.delete_conversation(
                auth_token=session.token,
                session_id=session.session_id,
                conversation_id=conversation_id,
            )
        except AuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except DatabaseError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if session.is_authenticated and saved_conv_id == conversation_id:
            auth_service.update_active_context(
                session.token, active_mode=saved_mode, active_conversation_id=""
            )
            _bump_epoch(session.token)
        return {"deleted": True, "conversation_id": conversation_id}

    @router.delete("/conversations")
    def api_delete_all_conversations(request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        try:
            count = learning_service.delete_all_learning_data(
                auth_token=session.token, session_id=session.session_id
            )
        except AuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        _bump_epoch(session.token)
        auth_service.update_active_context(
            session.token, active_mode=DEFAULT_PRACTICE_MODE, active_conversation_id=""
        )
        return {"deleted_count": count}

    @router.get("/progress")
    def api_progress(request: Request) -> dict[str, Any]:
        session, _, _ = _require_session(request)
        if session.is_guest:
            return {"is_guest": True, "summary": None}
        summary = learning_service.compute_progress_summary(
            auth_token=session.token, session_id=session.session_id
        )
        return {"is_guest": False, "summary": asdict(summary) if summary else None}

    # ------------------------------------------------------------------
    # Personal Memory Endpoints
    # ------------------------------------------------------------------

    def _memory_payload(session: AuthSession) -> dict[str, Any]:
        mode = personal_memory_service.get_memory_mode(session.token, session.session_id)
        enabled = personal_memory_service.is_enabled(session.token, session.session_id)
        items = personal_memory_service.list_memories(session.token, session.session_id)
        pending = personal_memory_service.get_pending_action(session.token)
        return {
            "memory_mode": mode,
            "memory_mode_label": MEMORY_MODE_LABELS.get(mode, mode),
            "enabled": enabled,
            "items": [
                {
                    **asdict(m),
                    "category_label": CATEGORY_LABELS.get(m.category, m.category),
                }
                for m in items
            ],
            "pending_action": _serialize_pending_action(pending),
        }

    @router.get("/memory")
    def api_get_memory(request: Request) -> dict[str, Any]:
        session, _, _ = _require_session(request)
        return _memory_payload(session)

    @router.patch("/memory/settings")
    def api_update_memory_settings(
        payload: MemorySettingsRequest, request: Request
    ) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        try:
            if payload.memory_mode is not None:
                personal_memory_service.set_memory_mode(
                    session.token, session.session_id, payload.memory_mode
                )
            elif payload.enabled is not None:
                personal_memory_service.set_enabled(
                    session.token, session.session_id, payload.enabled
                )
        except DuplicateAccountError as exc:
            raise APIError(400, "DUPLICATE_USERNAME", str(exc)) from exc
        except (AuthError, DatabaseError) as exc:
            raise APIError(400, "VALIDATION_ERROR", str(exc)) from exc
        return _memory_payload(session)

    @router.post("/memory")
    def api_add_memory(payload: MemoryCreateRequest, request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        try:
            personal_memory_service.add_or_update_manual_memory(
                session.token,
                session.session_id,
                category=payload.category,
                fact_text=payload.fact_text,
                approve=payload.approve,
            )
        except (AuthError, DatabaseError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _memory_payload(session)

    @router.patch("/memory/{memory_id}")
    def api_edit_memory(
        memory_id: str, payload: MemoryUpdateRequest, request: Request
    ) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        try:
            cat = payload.category
            fact = payload.fact_text
            if cat is None or fact is None:
                existing = next(
                    (
                        m
                        for m in personal_memory_service.list_memories(
                            session.token, session.session_id
                        )
                        if m.memory_id == memory_id
                    ),
                    None,
                )
                if existing is None:
                    raise HTTPException(status_code=404, detail="Memory item not found.")
                cat = cat if cat is not None else existing.category
                fact = fact if fact is not None else existing.fact_text
            personal_memory_service.edit_memory(
                session.token,
                session.session_id,
                memory_id,
                category=cat,
                fact_text=fact,
                approve=payload.approve,
            )
        except HTTPException:
            raise
        except (AuthError, DatabaseError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _memory_payload(session)

    @router.post("/memory/{memory_id}/approve")
    def api_approve_memory(memory_id: str, request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        try:
            personal_memory_service.approve_memory(session.token, session.session_id, memory_id)
        except DuplicateAccountError as exc:
            raise APIError(400, "DUPLICATE_USERNAME", str(exc)) from exc
        except (AuthError, DatabaseError) as exc:
            raise APIError(400, "VALIDATION_ERROR", str(exc)) from exc
        return _memory_payload(session)

    @router.post("/memory/approve-all")
    def api_approve_all_memories(request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        count = personal_memory_service.approve_all_pending(session.token, session.session_id)
        res = _memory_payload(session)
        res["approved_count"] = count
        return res

    @router.post("/memory/cleanup")
    def api_cleanup_memories(request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        removed, recat, remaining = personal_memory_service.clean_and_normalize_memories(
            session.token, session.session_id
        )
        res = _memory_payload(session)
        res.update({"removed": removed, "recategorized": recat, "remaining": remaining})
        return res

    @router.delete("/memory/{memory_id}")
    def api_delete_memory(memory_id: str, request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        try:
            personal_memory_service.delete_memory(session.token, session.session_id, memory_id)
        except DuplicateAccountError as exc:
            raise APIError(400, "DUPLICATE_USERNAME", str(exc)) from exc
        except (AuthError, DatabaseError) as exc:
            raise APIError(400, "VALIDATION_ERROR", str(exc)) from exc
        return _memory_payload(session)

    @router.delete("/memory")
    def api_clear_all_memories(request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        count = personal_memory_service.clear_all_memories(session.token, session.session_id)
        res = _memory_payload(session)
        res["deleted_count"] = count
        return res

    @router.post("/memory/pending/confirm")
    def api_confirm_pending_memory(request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        personal_memory_service.confirm_pending_action(session.token, session.session_id)
        return _memory_payload(session)

    @router.post("/memory/pending/reject")
    def api_reject_pending_memory(request: Request) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        personal_memory_service.reject_pending_action(session.token, session.session_id)
        return _memory_payload(session)

    # ------------------------------------------------------------------
    # Account Management Endpoints (Registered Accounts Only)
    # ------------------------------------------------------------------

    @router.get("/account")
    def api_get_account(request: Request) -> dict[str, Any]:
        session, _, _ = _require_session(request)
        if not session.is_authenticated:
            raise HTTPException(
                status_code=403,
                detail="Account management is available for registered student accounts only.",
            )
        try:
            profile = auth_service.get_current_user_profile(
                session.token, session_id=session.session_id
            )
        except AuthorizationError as exc:
            raise APIError(403, "GUEST_FORBIDDEN", str(exc)) from exc
        return {
            "user_id": profile.user_id,
            "username": profile.username,
            "display_name": profile.display_name,
            "created_at": profile.created_at,
        }

    @router.patch("/account/display-name")
    def api_update_display_name(
        payload: DisplayNameUpdateRequest, request: Request
    ) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        if not session.is_authenticated:
            raise APIError(
                403,
                "GUEST_FORBIDDEN",
                "Guest sessions cannot modify account settings.",
            )
        try:
            updated_sess, profile = auth_service.update_display_name(
                session.token, session.session_id, display_name=payload.display_name
            )
        except AuthorizationError as exc:
            raise APIError(403, "GUEST_FORBIDDEN", str(exc)) from exc
        except (AuthError, DatabaseError) as exc:
            raise APIError(400, "VALIDATION_ERROR", str(exc)) from exc
        return {
            "user": _serialize_user(updated_sess),
            "created_at": profile.created_at,
        }

    @router.patch("/account/username")
    def api_update_username(
        payload: UsernameUpdateRequest, request: Request
    ) -> dict[str, Any]:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        if not session.is_authenticated:
            raise APIError(
                403,
                "GUEST_FORBIDDEN",
                "Guest sessions cannot modify account settings.",
            )
        try:
            updated_sess, profile = auth_service.update_username(
                session.token,
                session.session_id,
                new_username=payload.username,
                current_password=payload.current_password,
            )
        except AuthorizationError as exc:
            raise APIError(403, "GUEST_FORBIDDEN", str(exc)) from exc
        except LoginThrottledError as exc:
            raise APIError(429, "RATE_LIMITED", str(exc)) from exc
        except InvalidCredentialsError as exc:
            raise APIError(401, "INVALID_CURRENT_PASSWORD", str(exc)) from exc
        except DuplicateAccountError as exc:
            raise APIError(409, "DUPLICATE_USERNAME", str(exc)) from exc
        except (AuthError, DatabaseError) as exc:
            raise APIError(400, "VALIDATION_ERROR", str(exc)) from exc
        return {
            "user": _serialize_user(updated_sess),
            "created_at": profile.created_at,
        }

    @router.post("/account/password")
    def api_change_password(
        payload: ChangePasswordRequest, request: Request
    ) -> JSONResponse:
        _require_csrf(request)
        session, _, _ = _require_session(request)
        if not session.is_authenticated:
            raise APIError(
                403,
                "GUEST_FORBIDDEN",
                "Guest sessions cannot modify account settings.",
            )
        try:
            auth_service.change_password(
                session.token,
                session.session_id,
                current_password=payload.current_password,
                new_password=payload.new_password,
                confirm_password=payload.confirm_password,
            )
        except AuthorizationError as exc:
            raise APIError(403, "GUEST_FORBIDDEN", str(exc)) from exc
        except LoginThrottledError as exc:
            raise APIError(429, "RATE_LIMITED", str(exc)) from exc
        except InvalidCredentialsError as exc:
            raise APIError(401, "INVALID_CURRENT_PASSWORD", str(exc)) from exc
        except (AuthError, DatabaseError) as exc:
            raise APIError(400, "VALIDATION_ERROR", str(exc)) from exc

        _clear_token_state(session.token)
        resp = JSONResponse({"ok": True, "require_relogin": True})
        _clear_auth_cookie(resp, request)
        return resp

    return router
