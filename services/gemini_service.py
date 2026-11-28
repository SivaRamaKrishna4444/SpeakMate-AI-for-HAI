"""Gemini conversation service and shared Gemini client helpers for SpeakMate AI."""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from google import genai
from google.genai import errors, types

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

try:
    import httpx2
except ImportError:  # pragma: no cover
    httpx2 = None  # type: ignore[assignment]

from config import ConfigurationError, Settings, load_settings
from utils.practice_modes import DEFAULT_PRACTICE_MODE, get_practice_mode

logger = logging.getLogger("speakmate.gemini")

TUTOR_SYSTEM_INSTRUCTION = (
    "You are SpeakMate AI, a supportive English tutor for college students. "
    "Reply in clear, natural, beginner-friendly English (2-3 short sentences). "
    "Remember earlier chat details and do not repeat questions you already asked. "
    "If there is a clear grammar mistake, briefly model the natural phrasing. "
    "End with exactly one simple follow-up question."
)


def build_conversation_system_instruction(
    practice_mode: str | None = DEFAULT_PRACTICE_MODE,
    base_instruction: str = TUTOR_SYSTEM_INSTRUCTION,
) -> str:
    """Attach selected practice mode role and scenario guidance without extra API calls."""
    mode = get_practice_mode(practice_mode)
    return (
        f"{base_instruction}\n\n"
        f"Active Practice Mode: {mode.name}\n"
        f"Your Role: {mode.ai_role}\n"
        f"Mode Guidelines: {mode.role_instructions}"
    )

# Timeout / budget settings (HttpOptions.timeout is in milliseconds).
PER_ATTEMPT_TIMEOUT_MS = 10_000
OVERALL_REQUEST_DEADLINE_S = 20.0
MIN_FALLBACK_BUDGET_MS = 2_000
DEFAULT_MAX_OUTPUT_TOKENS = 200
MAX_HISTORY_MESSAGES = 12  # First exchange (2) + most recent 10 messages (5 turns).
MAX_ABANDONED_WORKERS = 2

# Only transient availability/timeout errors are eligible for a single fallback model.
FALLBACK_ELIGIBLE_STATUS_CODES = frozenset({503, 504})

_TIMEOUT_CLASSES: list[type[BaseException]] = [TimeoutError, concurrent.futures.TimeoutError]
if httpx is not None:
    _TIMEOUT_CLASSES.append(httpx.TimeoutException)
if httpx2 is not None:
    _TIMEOUT_CLASSES.append(httpx2.TimeoutException)
TIMEOUT_EXCEPTION_TYPES: tuple[type[BaseException], ...] = tuple(_TIMEOUT_CLASSES)

T = TypeVar("T")

_EXECUTOR_LOCK = threading.Lock()
_REQUEST_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=4,
    thread_name_prefix="speakmate-gemini",
)
_ACTIVE_ABANDONED_CALLS = 0


class GeminiServiceError(RuntimeError):
    """User-safe error raised when a Gemini conversation request fails."""


def is_timeout_exception(exc: BaseException) -> bool:
    """Return True if exc is a Python, concurrent, httpx, or httpx2 timeout."""
    return isinstance(exc, TIMEOUT_EXCEPTION_TYPES)


def create_genai_client(
    api_key: str,
    *,
    timeout_ms: int = PER_ATTEMPT_TIMEOUT_MS,
) -> genai.Client:
    """Create a reusable Gemini SDK client with explicit timeout and no auto-retries."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def close_genai_client_safely(client: Any | None) -> None:
    """Close an SDK-owned genai.Client without raising during cleanup."""
    if client is None:
        return
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def run_with_hard_deadline(
    operation: Callable[[], T],
    timeout_s: float,
    *,
    on_timeout: Callable[[], None] | None = None,
) -> T:
    """Run a blocking SDK call under a strict wall-clock deadline."""
    global _ACTIVE_ABANDONED_CALLS

    if timeout_s <= 0:
        raise TimeoutError("Request deadline expired before starting request.")

    with _EXECUTOR_LOCK:
        if _ACTIVE_ABANDONED_CALLS >= MAX_ABANDONED_WORKERS:
            raise TimeoutError(
                "Too many stalled background requests are still closing."
            )

    done_event = threading.Event()
    timed_out_flag = threading.Event()

    def _wrapped() -> T:
        global _ACTIVE_ABANDONED_CALLS
        try:
            return operation()
        finally:
            done_event.set()
            if timed_out_flag.is_set():
                with _EXECUTOR_LOCK:
                    _ACTIVE_ABANDONED_CALLS = max(0, _ACTIVE_ABANDONED_CALLS - 1)

    future = _REQUEST_EXECUTOR.submit(_wrapped)
    try:
        return future.result(timeout=timeout_s)
    except concurrent.futures.TimeoutError as exc:
        if not done_event.is_set():
            timed_out_flag.set()
            with _EXECUTOR_LOCK:
                _ACTIVE_ABANDONED_CALLS += 1
        future.cancel()
        if on_timeout is not None:
            on_timeout()
        raise TimeoutError(
            f"Operation exceeded wall-clock deadline ({timeout_s:.2f}s)."
        ) from exc


def _extract_text_content(raw_content: Any) -> str:
    """Normalize Gradio/history message content into plain text."""
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(p.strip() for p in parts if p and p.strip()).strip()
    return ""


def bound_conversation_history(
    history: Sequence[Mapping[str, Any]] | None,
    max_messages: int = MAX_HISTORY_MESSAGES,
) -> list[dict[str, str]]:
    """Keep recent conversation bounded while preserving the opening session turn."""
    normalized: list[dict[str, str]] = []
    for entry in history or ():
        role_raw = str(entry.get("role", "")).strip().lower()
        text = _extract_text_content(entry.get("content"))
        if not text:
            continue
        if role_raw == "user":
            role = "user"
        elif role_raw in ("assistant", "model"):
            role = "model"
        else:
            continue
        normalized.append({"role": role, "content": text})

    if max_messages <= 0:
        return []
    if len(normalized) <= max_messages:
        return normalized
    if max_messages <= 2:
        return normalized[-max_messages:]

    # Preserve the opening exchange (important user context) plus recent turns.
    anchor_count = 2
    recent_count = max_messages - anchor_count
    return normalized[:anchor_count] + normalized[-recent_count:]


def build_gemini_contents(
    history: Sequence[Mapping[str, Any]] | None,
    user_message: str,
    *,
    max_history_messages: int = MAX_HISTORY_MESSAGES,
) -> list[types.Content]:
    """Convert bounded chat history and the new student message into Gemini turns."""
    bounded = bound_conversation_history(history, max_messages=max_history_messages)
    contents: list[types.Content] = [
        types.Content(
            role=item["role"],
            parts=[types.Part(text=item["content"])],
        )
        for item in bounded
    ]
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part(text=user_message)],
        )
    )
    return contents


def classify_api_error(exc: errors.APIError) -> tuple[str, int | None]:
    """Return (error_category, status_code) without exposing sensitive payloads."""
    code = getattr(exc, "code", None)
    if code in (401, 403):
        return ("auth_error", code)
    if code == 429:
        return ("quota_exhausted", code)
    if code == 503:
        return ("model_overloaded", code)
    if code == 504:
        return ("gateway_timeout", code)
    if code == 404:
        return ("model_not_found", code)
    if code == 408:
        return ("request_timeout", code)
    return ("api_error", code)


def format_api_error(exc: errors.APIError) -> str:
    """Translate a Gemini APIError into a clear, secret-free user message."""
    category, code = classify_api_error(exc)
    if category == "auth_error":
        return (
            "Gemini API authentication failed. Please check GEMINI_API_KEY in your "
            ".env file and try again."
        )
    if category == "quota_exhausted":
        return (
            "Gemini API rate limit or quota was reached (HTTP 429). Please wait a "
            "moment before sending another message."
        )
    if category == "model_overloaded":
        return (
            "The Gemini model is currently overloaded (HTTP 503). Please try again "
            "shortly."
        )
    if category in ("gateway_timeout", "request_timeout"):
        return (
            f"The Gemini request timed out (HTTP {code}). Please try sending your "
            "message again."
        )
    if category == "model_not_found":
        return (
            "The configured Gemini model was not found (HTTP 404). Please check "
            "GEMINI_MODEL in your .env file."
        )
    return f"Gemini API request failed (HTTP {code or 'unknown'}). Please try again."


def log_request_outcome(
    *,
    model: str,
    duration_s: float,
    success: bool,
    operation: str = "gemini_request",
    error_category: str | None = None,
    status_code: int | None = None,
) -> None:
    """Log only operation, model, duration, outcome, error category, and status code."""
    if success:
        logger.info(
            "%s model=%s duration_s=%.3f status=success",
            operation,
            model,
            duration_s,
        )
    else:
        logger.warning(
            "%s model=%s duration_s=%.3f status=failure "
            "error_category=%s status_code=%s",
            operation,
            model,
            duration_s,
            error_category or "unknown",
            status_code if status_code is not None else "none",
        )


class GeminiConversationService:
    """Reusable conversation wrapper around the official google-genai SDK."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        system_instruction: str = TUTOR_SYSTEM_INSTRUCTION,
        timeout_ms: int = PER_ATTEMPT_TIMEOUT_MS,
        overall_deadline_s: float = OVERALL_REQUEST_DEADLINE_S,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        max_history_messages: int = MAX_HISTORY_MESSAGES,
    ) -> None:
        self.settings = settings or load_settings(require_api_key=True, require_model=True)
        self.model = self.settings.gemini_model
        self.fallback_model = (
            self.settings.gemini_fallback_model
            if self.settings.gemini_fallback_model != self.model
            else ""
        )
        self.system_instruction = system_instruction
        self.timeout_ms = timeout_ms
        self.overall_deadline_s = overall_deadline_s
        self.max_output_tokens = max_output_tokens
        self.max_history_messages = max_history_messages
        self._owns_client = client is None
        self._client_lock = threading.Lock()
        self._client = client or create_genai_client(
            self.settings.gemini_api_key,
            timeout_ms=self.timeout_ms,
        )

    @property
    def client(self) -> Any:
        """Expose the reusable Gemini SDK client for sibling services."""
        with self._client_lock:
            return self._client

    def reset_owned_client(self) -> None:
        """Close and recreate an SDK-owned client after a stalled network timeout."""
        if not self._owns_client:
            return
        with self._client_lock:
            old_client = self._client
            self._client = create_genai_client(
                self.settings.gemini_api_key,
                timeout_ms=self.timeout_ms,
            )
        close_genai_client_safely(old_client)

    def _build_request_config(
        self,
        attempt_timeout_ms: int,
        *,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
        temperature: float = 0.6,
        response_mime_type: str | None = None,
        response_schema: Any | None = None,
    ) -> types.GenerateContentConfig:
        """Build a low-latency GenerateContentConfig for one request attempt."""
        kwargs: dict[str, Any] = {
            "system_instruction": (
                system_instruction
                if system_instruction is not None
                else self.system_instruction
            ),
            "temperature": temperature,
            "max_output_tokens": (
                max_output_tokens
                if max_output_tokens is not None
                else self.max_output_tokens
            ),
            "thinking_config": types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            ),
            "http_options": types.HttpOptions(
                timeout=attempt_timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        }
        if response_mime_type is not None:
            kwargs["response_mime_type"] = response_mime_type
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
        return types.GenerateContentConfig(**kwargs)

    def _invoke_once(
        self,
        model_name: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        attempt_timeout_ms: int,
        *,
        operation: str = "gemini_request",
    ) -> Any:
        """Execute one non-retried SDK call under a strict wall-clock deadline."""
        active_client = self.client
        wall_timeout_s = max(0.05, attempt_timeout_ms / 1000.0)
        started = time.perf_counter()

        try:
            response = run_with_hard_deadline(
                lambda: active_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                ),
                wall_timeout_s,
                on_timeout=self.reset_owned_client,
            )
        except errors.APIError as exc:
            duration_s = time.perf_counter() - started
            category, code = classify_api_error(exc)
            log_request_outcome(
                operation=operation,
                model=model_name,
                duration_s=duration_s,
                success=False,
                error_category=category,
                status_code=code,
            )
            raise
        except Exception as exc:
            duration_s = time.perf_counter() - started
            if is_timeout_exception(exc):
                log_request_outcome(
                    operation=operation,
                    model=model_name,
                    duration_s=duration_s,
                    success=False,
                    error_category="client_timeout",
                    status_code=None,
                )
                raise TimeoutError("Gemini request timed out.") from exc
            log_request_outcome(
                operation=operation,
                model=model_name,
                duration_s=duration_s,
                success=False,
                error_category="network_or_transport_error",
                status_code=None,
            )
            raise

        duration_s = time.perf_counter() - started
        raw_text = (getattr(response, "text", None) or "").strip()
        parsed_obj = getattr(response, "parsed", None)
        if not raw_text and parsed_obj is None:
            log_request_outcome(
                operation=operation,
                model=model_name,
                duration_s=duration_s,
                success=False,
                error_category="empty_response",
                status_code=None,
            )
            raise GeminiServiceError(
                "SpeakMate AI received an empty reply from Gemini. Please try rephrasing "
                "your message."
            )

        log_request_outcome(
            operation=operation,
            model=model_name,
            duration_s=duration_s,
            success=True,
        )
        return response

    def _call_model(
        self,
        model_name: str,
        contents: list[types.Content],
        attempt_timeout_ms: int,
    ) -> str:
        """Execute a single plain-text conversation request."""
        config = self._build_request_config(attempt_timeout_ms)
        response = self._invoke_once(model_name, contents, config, attempt_timeout_ms)
        reply_text = (getattr(response, "text", None) or "").strip()
        if not reply_text:
            raise GeminiServiceError(
                "SpeakMate AI received an empty reply from Gemini. Please try rephrasing "
                "your message."
            )
        return reply_text

    def generate_raw_with_fallback(
        self,
        contents: list[types.Content],
        *,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
        temperature: float = 0.6,
        response_mime_type: str | None = None,
        response_schema: Any | None = None,
        operation: str = "gemini_request",
    ) -> tuple[Any, str, int]:
        """Run one Gemini request with at most one bounded fallback attempt.

        Returns (sdk_response, model_used, attempts_made).
        """
        deadline = time.monotonic() + self.overall_deadline_s
        primary_timeout_ms = min(
            self.timeout_ms,
            max(1, int(self.overall_deadline_s * 1000)),
        )
        attempts_made = 0

        primary_config = self._build_request_config(
            primary_timeout_ms,
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            response_mime_type=response_mime_type,
            response_schema=response_schema,
        )

        try:
            attempts_made += 1
            response = self._invoke_once(
                self.model,
                contents,
                primary_config,
                primary_timeout_ms,
                operation=operation,
            )
            return response, self.model, attempts_made
        except errors.APIError as exc:
            _, code = classify_api_error(exc)
            # Never retry or fallback on auth errors (401/403) or exhausted quota (429).
            if code not in FALLBACK_ELIGIBLE_STATUS_CODES or not self.fallback_model:
                raise GeminiServiceError(format_api_error(exc)) from exc
        except TimeoutError as exc:
            if not self.fallback_model:
                raise GeminiServiceError(
                    "The Gemini request timed out. Please try sending your message again."
                ) from exc
        except (GeminiServiceError, ConfigurationError):
            raise
        except Exception as exc:
            raise GeminiServiceError(
                "Could not reach the Gemini service. Please check your internet "
                "connection and try again."
            ) from exc

        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if remaining_ms < MIN_FALLBACK_BUDGET_MS:
            raise GeminiServiceError(
                "The Gemini model took too long to respond. Please try again in a few "
                "seconds."
            )

        fallback_timeout_ms = min(self.timeout_ms, remaining_ms)
        fallback_config = self._build_request_config(
            fallback_timeout_ms,
            system_instruction=system_instruction,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            response_mime_type=response_mime_type,
            response_schema=response_schema,
        )
        try:
            attempts_made += 1
            response = self._invoke_once(
                self.fallback_model,
                contents,
                fallback_config,
                fallback_timeout_ms,
                operation=operation,
            )
            return response, self.fallback_model, attempts_made
        except errors.APIError as exc:
            raise GeminiServiceError(format_api_error(exc)) from exc
        except TimeoutError as exc:
            raise GeminiServiceError(
                "Both the primary and fallback Gemini models timed out. Please try "
                "again in a few seconds."
            ) from exc
        except GeminiServiceError:
            raise
        except Exception as exc:
            raise GeminiServiceError(
                "The fallback Gemini model could not be reached. Please try again."
            ) from exc

    def generate_reply(
        self,
        student_message: str,
        history: Sequence[Mapping[str, Any]] | None = None,
        *,
        practice_mode: str | None = DEFAULT_PRACTICE_MODE,
    ) -> str:
        """Generate a fast, context-aware English tutor reply with bounded fallback."""
        cleaned_message = (student_message or "").strip()
        if not cleaned_message:
            raise GeminiServiceError("Please enter a message before sending.")

        contents = build_gemini_contents(
            history,
            cleaned_message,
            max_history_messages=self.max_history_messages,
        )
        system_instruction = build_conversation_system_instruction(
            practice_mode,
            base_instruction=self.system_instruction,
        )
        response, _, _ = self.generate_raw_with_fallback(
            contents,
            system_instruction=system_instruction,
        )
        reply_text = (getattr(response, "text", None) or "").strip()
        if not reply_text:
            raise GeminiServiceError(
                "SpeakMate AI received an empty reply from Gemini. Please try rephrasing "
                "your message."
            )
        return reply_text
