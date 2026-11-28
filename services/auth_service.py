"""Student authentication, password security, throttling, and server sessions (Phase 9A)."""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Callable, Literal

from data.database import DuplicateUsernameError, UserProfile, UserStore

logger = logging.getLogger("speakmate.auth")

# Documented scrypt parameters:
# N=16384 (2^14), r=8, p=1 requires ~16 MiB RAM (128 * N * r * p) per key derivation.
# maxmem=64 MiB accommodates OpenSSL's internal allocation overhead safely.
SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 64
SCRYPT_MAXMEM = 64 * 1024 * 1024
SALT_BYTES = 16

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,29}$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128
MAX_DISPLAY_NAME_LENGTH = 50

DEFAULT_MAX_LOGIN_ATTEMPTS = 5
DEFAULT_ATTEMPT_WINDOW_SECONDS = 900.0
DEFAULT_LOCKOUT_SECONDS = 30.0
DEFAULT_SESSION_TTL_SECONDS = 86400.0

_DUMMY_SALT_HEX = "00" * SALT_BYTES


class AuthError(ValueError):
    """Base user-facing error for authentication, validation, and session checks."""


class AuthValidationError(AuthError):
    """Raised when registration or login input fails validation."""


class DuplicateAccountError(AuthError):
    """Raised when attempting to register a username that already exists."""


class InvalidCredentialsError(AuthError):
    """Raised when username or password verification fails."""


class LoginThrottledError(AuthError):
    """Raised when temporary login throttling is active for an account."""


class AuthorizationError(AuthError):
    """Raised when an unauthenticated, guest, expired, or unauthorized session acts."""


@dataclass(frozen=True)
class AuthSession:
    """Trusted server-side session record keyed in RAM by an opaque session token."""

    token: str = field(repr=False)
    mode: Literal["guest", "authenticated"]
    user_id: str | None
    username: str | None
    display_name: str
    session_id: str
    created_at: float
    last_seen_at: float

    @property
    def is_authenticated(self) -> bool:
        return self.mode == "authenticated" and bool(self.user_id)

    @property
    def is_guest(self) -> bool:
        return self.mode == "guest" and self.user_id is None


def format_scrypt_params(
    *,
    n: int = SCRYPT_N,
    r: int = SCRYPT_R,
    p: int = SCRYPT_P,
    dklen: int = SCRYPT_DKLEN,
) -> str:
    """Serialize scrypt parameters for forward-compatible per-account storage."""
    return f"scrypt:n={n}:r={r}:p={p}:dklen={dklen}"


def parse_scrypt_params(params_str: str) -> tuple[int, int, int, int]:
    """Parse stored scrypt parameters safely, validating expected structure."""
    cleaned = (params_str or "").strip()
    parts = cleaned.split(":")
    if not parts or parts[0] != "scrypt":
        raise ValueError("Unsupported password hash algorithm.")
    parsed: dict[str, int] = {}
    for item in parts[1:]:
        if "=" not in item:
            raise ValueError("Malformed password hash parameter.")
        key, raw_val = item.split("=", 1)
        parsed[key] = int(raw_val)
    n = parsed.get("n", SCRYPT_N)
    r = parsed.get("r", SCRYPT_R)
    p = parsed.get("p", SCRYPT_P)
    dklen = parsed.get("dklen", SCRYPT_DKLEN)
    if n < 1024 or (n & (n - 1)) != 0 or r < 1 or p < 1 or dklen < 16 or dklen > 128:
        raise ValueError("Out-of-bounds scrypt parameters.")
    return n, r, p, dklen


def hash_password(
    password: str,
    *,
    salt_bytes: bytes | None = None,
) -> tuple[str, str, str]:
    """Derive salted scrypt password hash, hex salt, and algorithm parameters."""
    raw_salt = salt_bytes if salt_bytes is not None else secrets.token_bytes(SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=raw_salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        maxmem=SCRYPT_MAXMEM,
        dklen=SCRYPT_DKLEN,
    )
    return derived.hex(), raw_salt.hex(), format_scrypt_params()


def verify_password(
    password: str,
    stored_hash_hex: str,
    stored_salt_hex: str,
    hash_params: str,
) -> bool:
    """Verify a password against stored scrypt hash & salt in constant time."""
    if not password or not stored_hash_hex or not stored_salt_hex:
        return False
    try:
        n, r, p, dklen = parse_scrypt_params(hash_params)
        salt = bytes.fromhex(stored_salt_hex)
        expected = bytes.fromhex(stored_hash_hex)
    except (ValueError, TypeError):
        return False

    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=max(SCRYPT_MAXMEM, 256 * n * r * p),
        dklen=dklen,
    )
    return hmac.compare_digest(derived, expected)


def validate_username(username: str | None) -> tuple[str, str]:
    """Validate and normalize a student username -> (display_username, normalized)."""
    cleaned = (username or "").strip()
    if not cleaned:
        raise AuthValidationError("Please enter a username.")
    if not USERNAME_PATTERN.fullmatch(cleaned):
        raise AuthValidationError(
            "Username must be 3-30 characters, start with a letter or number, "
            "and contain only letters, numbers, '.', '_', or '-'."
        )
    return cleaned, cleaned.lower()


def validate_display_name(display_name: str | None) -> str:
    """Validate a student's display name for safe rendering."""
    cleaned = (display_name or "").strip()
    if not cleaned:
        raise AuthValidationError("Please enter your display name.")
    if len(cleaned) > MAX_DISPLAY_NAME_LENGTH:
        raise AuthValidationError(
            f"Display name must be {MAX_DISPLAY_NAME_LENGTH} characters or fewer."
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise AuthValidationError("Display name contains invalid control characters.")
    return cleaned


def validate_registration_passwords(
    password: str | None,
    confirm_password: str | None,
) -> str:
    """Validate password strength and confirmation match without stripping edge spaces."""
    raw = password if isinstance(password, str) else ""
    confirm = confirm_password if isinstance(confirm_password, str) else ""

    if not raw or not raw.strip():
        raise AuthValidationError("Please choose a password (minimum 8 characters).")
    if "\x00" in raw:
        raise AuthValidationError("Password contains an invalid character.")
    if len(raw) < MIN_PASSWORD_LENGTH:
        raise AuthValidationError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )
    if len(raw) > MAX_PASSWORD_LENGTH:
        raise AuthValidationError(
            f"Password must be {MAX_PASSWORD_LENGTH} characters or fewer."
        )
    if not confirm:
        raise AuthValidationError("Please confirm your password.")
    if not hmac.compare_digest(raw.encode("utf-8"), confirm.encode("utf-8")):
        raise AuthValidationError(
            "Passwords do not match. Please enter the same password in both fields."
        )
    return raw


@dataclass
class _AttemptRecord:
    failures: list[float] = field(default_factory=list)
    locked_until: float = 0.0


class LoginThrottler:
    """In-memory per-account consecutive failure throttler."""

    def __init__(
        self,
        *,
        max_attempts: int = DEFAULT_MAX_LOGIN_ATTEMPTS,
        window_seconds: float = DEFAULT_ATTEMPT_WINDOW_SECONDS,
        lockout_seconds: float = DEFAULT_LOCKOUT_SECONDS,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_attempts = max(1, int(max_attempts))
        self._window_seconds = max(1.0, float(window_seconds))
        self._lockout_seconds = max(1.0, float(lockout_seconds))
        self._time_fn = time_fn
        self._lock = threading.Lock()
        self._records: dict[str, _AttemptRecord] = {}

    def check_allowed(self, key: str) -> None:
        """Raise LoginThrottledError if temporary lockout is still active."""
        if not key:
            return
        now = self._time_fn()
        with self._lock:
            rec = self._records.get(key)
            if rec is None:
                return
            if rec.locked_until > now:
                remaining = int(max(1, round(rec.locked_until - now)))
                raise LoginThrottledError(
                    f"Too many failed login attempts. Please wait {remaining} second(s) and try again."
                )
            if rec.locked_until > 0.0 and rec.locked_until <= now:
                rec.locked_until = 0.0
                rec.failures = [ts for ts in rec.failures if now - ts <= self._window_seconds]

    def record_failure(self, key: str) -> None:
        """Record a failed login attempt and activate lockout when threshold is reached."""
        if not key:
            return
        now = self._time_fn()
        with self._lock:
            rec = self._records.setdefault(key, _AttemptRecord())
            rec.failures = [ts for ts in rec.failures if now - ts <= self._window_seconds]
            rec.failures.append(now)
            if len(rec.failures) >= self._max_attempts:
                rec.locked_until = now + self._lockout_seconds
                rec.failures.clear()

    def reset(self, key: str) -> None:
        """Clear failure history after a successful authentication."""
        if not key:
            return
        with self._lock:
            self._records.pop(key, None)


class AuthService:
    """Account registration, credential login, guest access, and server sessions."""

    def __init__(
        self,
        user_store: UserStore,
        *,
        throttler: LoginThrottler | None = None,
        session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._user_store = user_store
        self._time_fn = time_fn
        self._throttler = throttler or LoginThrottler(time_fn=time_fn)
        self._session_ttl_seconds = max(60.0, float(session_ttl_seconds))
        self._session_lock = threading.Lock()
        self._sessions: dict[str, AuthSession] = {}
        self._exchange_codes: dict[str, tuple[str, float]] = {}

    @property
    def user_store(self) -> UserStore:
        """Expose underlying store abstraction cleanly."""
        return self._user_store

    def _prune_expired_sessions_locked(self, now: float) -> None:
        expired_tokens = [
            tok
            for tok, sess in self._sessions.items()
            if (now - sess.last_seen_at) > self._session_ttl_seconds
        ]
        for tok in expired_tokens:
            self._sessions.pop(tok, None)

    def _create_session(
        self,
        *,
        mode: Literal["guest", "authenticated"],
        session_id: str,
        user_id: str | None,
        username: str | None,
        display_name: str,
    ) -> AuthSession:
        cleaned_sid = (session_id or "").strip()
        if not cleaned_sid:
            raise AuthorizationError("Missing server session identifier.")
        now = self._time_fn()
        token = secrets.token_urlsafe(32)
        session = AuthSession(
            token=token,
            mode=mode,
            user_id=user_id,
            username=username,
            display_name=display_name,
            session_id=cleaned_sid,
            created_at=now,
            last_seen_at=now,
        )
        with self._session_lock:
            self._prune_expired_sessions_locked(now)
            self._sessions[token] = session
        if mode == "authenticated" and user_id and hasattr(self._user_store, "create_persistent_session"):
            now_dt = datetime.now(timezone.utc)
            exp_dt = now_dt + timedelta(seconds=self._session_ttl_seconds)
            try:
                self._user_store.create_persistent_session(
                    token_hash=self._hash_token(token),
                    user_id=user_id,
                    active_mode="Everyday Conversation",
                    active_conversation_id="",
                    created_at=now_dt.isoformat(),
                    expires_at=exp_dt.isoformat(),
                )
            except Exception:
                logger.warning("persistent_session_write_failed")
        return session

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def register_account(
        self,
        *,
        username: str | None,
        display_name: str | None,
        password: str | None,
        confirm_password: str | None,
        session_id: str,
    ) -> AuthSession:
        """Validate inputs, hash password with scrypt + salt, persist user, and start session."""
        cleaned_username, normalized = validate_username(username)
        cleaned_display = validate_display_name(display_name)
        valid_password = validate_registration_passwords(password, confirm_password)

        existing = self._user_store.get_credentials_by_username(normalized)
        if existing is not None:
            logger.info("auth_event=register status=duplicate_username")
            raise DuplicateAccountError(
                "That username is already taken. Please choose another username or log in."
            )

        pw_hash, salt_hex, hash_params = hash_password(valid_password)
        user_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()

        try:
            profile = self._user_store.create_user(
                user_id=user_id,
                username=cleaned_username,
                username_normalized=normalized,
                display_name=cleaned_display,
                password_hash=pw_hash,
                password_salt=salt_hex,
                hash_params=hash_params,
                created_at=created_at,
            )
        except DuplicateUsernameError as exc:
            logger.info("auth_event=register status=duplicate_username")
            raise DuplicateAccountError(str(exc)) from exc

        logger.info("auth_event=register status=success user_id=%s", profile.user_id)
        return self._create_session(
            mode="authenticated",
            session_id=session_id,
            user_id=profile.user_id,
            username=profile.username,
            display_name=profile.display_name,
        )

    def login(
        self,
        *,
        username: str | None,
        password: str | None,
        session_id: str,
    ) -> AuthSession:
        """Verify student credentials safely and establish a server-side session."""
        raw_username = (username or "").strip()
        raw_password = password if isinstance(password, str) else ""
        if not raw_username or not raw_password:
            raise AuthValidationError("Please enter both your username and password.")

        normalized = raw_username.lower()
        self._throttler.check_allowed(normalized)

        record = self._user_store.get_credentials_by_username(normalized)
        if record is None:
            # Perform dummy scrypt derivation to reduce username-existence timing differences.
            verify_password(
                raw_password,
                "00" * SCRYPT_DKLEN,
                _DUMMY_SALT_HEX,
                format_scrypt_params(),
            )
            self._throttler.record_failure(normalized)
            logger.info("auth_event=login status=failure reason=invalid_credentials")
            raise InvalidCredentialsError("Invalid username or password.")

        if not verify_password(
            raw_password,
            record.password_hash,
            record.password_salt,
            record.hash_params,
        ):
            self._throttler.record_failure(normalized)
            logger.info(
                "auth_event=login status=failure reason=invalid_credentials user_id=%s",
                record.user_id,
            )
            raise InvalidCredentialsError("Invalid username or password.")

        self._throttler.reset(normalized)
        logger.info("auth_event=login status=success user_id=%s", record.user_id)
        return self._create_session(
            mode="authenticated",
            session_id=session_id,
            user_id=record.user_id,
            username=record.username,
            display_name=record.display_name,
        )

    def start_guest_session(self, session_id: str) -> AuthSession:
        """Start an isolated temporary guest session with no database persistence."""
        session = self._create_session(
            mode="guest",
            session_id=session_id,
            user_id=None,
            username=None,
            display_name="Guest",
        )
        logger.info("auth_event=guest_start status=success")
        return session

    def get_active_session(
        self,
        token: str | None,
        session_id: str | None,
    ) -> AuthSession | None:
        """Resolve a trusted server-side session bound to the current Gradio session_id."""
        cleaned_token = token.strip() if isinstance(token, str) else ""
        cleaned_sid = session_id.strip() if isinstance(session_id, str) else ""
        if not cleaned_token or not cleaned_sid:
            return None

        now = self._time_fn()
        with self._session_lock:
            session = self._sessions.get(cleaned_token)
            if session is None:
                return None
            if (now - session.last_seen_at) > self._session_ttl_seconds:
                self._sessions.pop(cleaned_token, None)
                return None
            if not hmac.compare_digest(session.session_id, cleaned_sid):
                return None
            updated = replace(session, last_seen_at=now)
            self._sessions[cleaned_token] = updated
            return updated

    def require_active_session(
        self,
        token: str | None,
        session_id: str | None,
    ) -> AuthSession:
        """Return active server session or raise AuthorizationError (fail-closed)."""
        session = self.get_active_session(token, session_id)
        if session is None:
            raise AuthorizationError(
                "Please sign in or choose Continue as Guest before practicing."
            )
        return session

    def get_current_user_profile(
        self,
        token: str | None,
        *,
        session_id: str | None,
    ) -> UserProfile:
        """Fetch only the currently authenticated server session's user profile."""
        session = self.require_active_session(token, session_id)
        if not session.is_authenticated or not session.user_id:
            raise AuthorizationError("Guest sessions do not have a registered account profile.")
        profile = self._user_store.get_profile_by_user_id(session.user_id)
        if profile is None:
            raise AuthorizationError("Authenticated user profile no longer exists.")
        return profile

    def authorize_user_access(
        self,
        token: str | None,
        target_user_id: str | None,
        *,
        session_id: str | None,
    ) -> UserProfile:
        """Ensure the caller owns `target_user_id` via trusted server session identity only."""
        profile = self.get_current_user_profile(token, session_id=session_id)
        cleaned_target = (target_user_id or "").strip()
        if not cleaned_target or not hmac.compare_digest(profile.user_id, cleaned_target):
            logger.warning("auth_event=authorize status=denied")
            raise AuthorizationError("Unauthorized: you cannot access another student's account data.")
        return profile

    def revoke_session(self, token: str | None) -> bool:
        """Invalidate a server session token immediately (used on logout & identity change)."""
        cleaned_token = token.strip() if isinstance(token, str) else ""
        if not cleaned_token:
            return False
        with self._session_lock:
            removed = self._sessions.pop(cleaned_token, None)
            stale_codes = [c for c, (tok, _) in self._exchange_codes.items() if tok == cleaned_token]
            for c in stale_codes:
                self._exchange_codes.pop(c, None)
        if hasattr(self._user_store, "revoke_persistent_session"):
            try:
                self._user_store.revoke_persistent_session(
                    self._hash_token(cleaned_token),
                    datetime.now(timezone.utc).isoformat(),
                )
            except Exception:
                logger.warning("persistent_session_revoke_failed")
        if removed is not None:
            logger.info("auth_event=logout status=success mode=%s", removed.mode)
            return True
        return False

    def issue_cookie_exchange_code(self, token: str | None) -> str:
        """Issue a short-lived single-use exchange code to set an HttpOnly cookie safely."""
        cleaned_token = token.strip() if isinstance(token, str) else ""
        if not cleaned_token:
            return ""
        now = self._time_fn()
        with self._session_lock:
            sess = self._sessions.get(cleaned_token)
            if sess is None or not sess.is_authenticated:
                return ""
            expired = [c for c, (_, exp) in self._exchange_codes.items() if exp <= now]
            for c in expired:
                self._exchange_codes.pop(c, None)
            code = secrets.token_urlsafe(24)
            self._exchange_codes[code] = (cleaned_token, now + 30.0)
            return code

    def consume_cookie_exchange_code(self, code: str | None) -> str | None:
        """Consume a single-use exchange code and return the authenticated session token."""
        cleaned = code.strip() if isinstance(code, str) else ""
        if not cleaned:
            return None
        now = self._time_fn()
        with self._session_lock:
            entry = self._exchange_codes.pop(cleaned, None)
            if entry is None:
                return None
            token, exp = entry
            if exp <= now:
                return None
            sess = self._sessions.get(token)
            if sess is None or not sess.is_authenticated:
                return None
            return token

    def update_active_context(
        self,
        token: str | None,
        *,
        active_mode: str | None = None,
        active_conversation_id: str | None = None,
    ) -> None:
        """Persist active mode & conversation ID on authenticated session for refresh restore."""
        cleaned_token = token.strip() if isinstance(token, str) else ""
        if not cleaned_token or not hasattr(self._user_store, "update_persistent_session"):
            return
        with self._session_lock:
            sess = self._sessions.get(cleaned_token)
            if sess is None or not sess.is_authenticated:
                return
        now_dt = datetime.now(timezone.utc)
        exp_dt = now_dt + timedelta(seconds=self._session_ttl_seconds)
        try:
            self._user_store.update_persistent_session(
                self._hash_token(cleaned_token),
                last_seen_at=now_dt.isoformat(),
                expires_at=exp_dt.isoformat(),
                active_mode=active_mode,
                active_conversation_id=active_conversation_id,
            )
        except Exception:
            logger.warning("persistent_session_context_update_failed")

    def restore_session_from_cookie(
        self,
        cookie_token: str | None,
        new_session_id: str | None,
    ) -> tuple[AuthSession, str, str] | None:
        """Restore an authenticated session from an HttpOnly cookie on browser refresh."""
        cleaned_token = cookie_token.strip() if isinstance(cookie_token, str) else ""
        cleaned_sid = new_session_id.strip() if isinstance(new_session_id, str) else ""
        if not cleaned_token or not cleaned_sid:
            return None
        if not hasattr(self._user_store, "get_persistent_session"):
            return None
        try:
            row = self._user_store.get_persistent_session(self._hash_token(cleaned_token))
        except Exception:
            return None
        if not row or row.get("revoked_at"):
            return None
        try:
            exp_dt = datetime.fromisoformat(str(row["expires_at"]).replace("Z", "+00:00"))
        except ValueError:
            return None
        now_dt = datetime.now(timezone.utc)
        if exp_dt <= now_dt:
            try:
                self._user_store.revoke_persistent_session(
                    self._hash_token(cleaned_token), now_dt.isoformat()
                )
            except Exception:
                pass
            return None

        now_mono = self._time_fn()
        restored = AuthSession(
            token=cleaned_token,
            mode="authenticated",
            user_id=str(row["user_id"]),
            username=str(row["username"]),
            display_name=str(row["display_name"]),
            session_id=cleaned_sid,
            created_at=now_mono,
            last_seen_at=now_mono,
        )
        with self._session_lock:
            self._prune_expired_sessions_locked(now_mono)
            self._sessions[cleaned_token] = restored
        try:
            new_exp = now_dt + timedelta(seconds=self._session_ttl_seconds)
            self._user_store.update_persistent_session(
                self._hash_token(cleaned_token),
                last_seen_at=now_dt.isoformat(),
                expires_at=new_exp.isoformat(),
            )
        except Exception:
            pass
        return (
            restored,
            str(row.get("active_mode") or "Everyday Conversation"),
            str(row.get("active_conversation_id") or ""),
        )

    def resolve_cookie_session(
        self, cookie_token: str | None
    ) -> tuple[AuthSession, str, str] | None:
        """Resolve an active RAM (guest/auth) or DB-backed authenticated session from a cookie."""
        cleaned = cookie_token.strip() if isinstance(cookie_token, str) else ""
        if not cleaned:
            return None
        now_mono = self._time_fn()
        with self._session_lock:
            existing = self._sessions.get(cleaned)
            if existing is not None:
                if (now_mono - existing.last_seen_at) > self._session_ttl_seconds:
                    self._sessions.pop(cleaned, None)
                    existing = None
                else:
                    updated = replace(existing, last_seen_at=now_mono)
                    self._sessions[cleaned] = updated
                    existing = updated
        if existing is not None:
            if existing.is_guest:
                return existing, "Everyday Conversation", ""
            # Fetch persisted active context if available
            if hasattr(self._user_store, "get_persistent_session"):
                try:
                    row = self._user_store.get_persistent_session(self._hash_token(cleaned))
                    if row is not None:
                        if row.get("revoked_at"):
                            with self._session_lock:
                                self._sessions.pop(cleaned, None)
                            return None
                        return (
                            existing,
                            str(row.get("active_mode") or "Everyday Conversation"),
                            str(row.get("active_conversation_id") or ""),
                        )
                except Exception:
                    pass
            return existing, "Everyday Conversation", ""

        # Not in RAM: restore authenticated session from DB using a new session_id
        return self.restore_session_from_cookie(cleaned, uuid.uuid4().hex)

    def update_display_name(
        self,
        token: str | None,
        session_id: str | None,
        *,
        display_name: str | None,
    ) -> tuple[AuthSession, UserProfile]:
        """Update the authenticated user's display name (guests denied)."""
        profile = self.get_current_user_profile(token, session_id=session_id)
        cleaned_display = validate_display_name(display_name)
        updated_profile = self._user_store.update_user_display_name(
            profile.user_id, cleaned_display
        )
        cleaned_tok = token.strip() if isinstance(token, str) else ""
        with self._session_lock:
            sess = self._sessions.get(cleaned_tok)
            if sess is not None:
                sess = replace(sess, display_name=updated_profile.display_name)
                self._sessions[cleaned_tok] = sess
        return sess, updated_profile

    def update_username(
        self,
        token: str | None,
        session_id: str | None,
        *,
        new_username: str | None,
        current_password: str | None,
    ) -> tuple[AuthSession, UserProfile]:
        """Verify current password, validate uniqueness, and update username."""
        profile = self.get_current_user_profile(token, session_id=session_id)
        throttle_key = f"pwcheck:{profile.user_id}"
        self._throttler.check_allowed(throttle_key)
        raw_pw = current_password if isinstance(current_password, str) else ""
        if not raw_pw:
            raise AuthValidationError("Please enter your current password to change username.")
        creds = self._user_store.get_credentials_by_user_id(profile.user_id)
        if creds is None or not verify_password(
            raw_pw, creds.password_hash, creds.password_salt, creds.hash_params
        ):
            self._throttler.record_failure(throttle_key)
            raise InvalidCredentialsError("Current password is incorrect.")
        self._throttler.reset(throttle_key)

        cleaned_user, normalized = validate_username(new_username)
        if normalized != creds.username.lower():
            existing = self._user_store.get_credentials_by_username(normalized)
            if existing is not None and existing.user_id != profile.user_id:
                raise DuplicateAccountError(
                    "That username is already taken. Please choose another username."
                )

        try:
            updated_profile = self._user_store.update_user_username(
                profile.user_id, cleaned_user, normalized
            )
        except DuplicateUsernameError as exc:
            raise DuplicateAccountError(str(exc)) from exc

        cleaned_tok = token.strip() if isinstance(token, str) else ""
        with self._session_lock:
            sess = self._sessions.get(cleaned_tok)
            if sess is not None:
                sess = replace(sess, username=updated_profile.username)
                self._sessions[cleaned_tok] = sess
        logger.info("auth_event=username_updated user_id=%s", profile.user_id)
        return sess, updated_profile

    def change_password(
        self,
        token: str | None,
        session_id: str | None,
        *,
        current_password: str | None,
        new_password: str | None,
        confirm_password: str | None,
    ) -> None:
        """Verify current password, update scrypt hash, and revoke all active sessions."""
        profile = self.get_current_user_profile(token, session_id=session_id)
        throttle_key = f"pwcheck:{profile.user_id}"
        self._throttler.check_allowed(throttle_key)
        raw_cur = current_password if isinstance(current_password, str) else ""
        if not raw_cur:
            raise AuthValidationError("Please enter your current password.")
        creds = self._user_store.get_credentials_by_user_id(profile.user_id)
        if creds is None or not verify_password(
            raw_cur, creds.password_hash, creds.password_salt, creds.hash_params
        ):
            self._throttler.record_failure(throttle_key)
            raise InvalidCredentialsError("Current password is incorrect.")
        self._throttler.reset(throttle_key)

        valid_new = validate_registration_passwords(new_password, confirm_password)
        pw_hash, salt_hex, hash_params = hash_password(valid_new)
        self._user_store.update_user_password(
            profile.user_id,
            password_hash=pw_hash,
            password_salt=salt_hex,
            hash_params=hash_params,
        )

        # Revoke all RAM & persistent sessions for this user so fresh login is required
        with self._session_lock:
            user_tokens = [
                tok for tok, s in self._sessions.items() if s.user_id == profile.user_id
            ]
            for tok in user_tokens:
                self._sessions.pop(tok, None)
            stale_codes = [
                c for c, (tok, _) in self._exchange_codes.items() if tok in user_tokens
            ]
            for c in stale_codes:
                self._exchange_codes.pop(c, None)

        if hasattr(self._user_store, "revoke_all_persistent_sessions_for_user"):
            self._user_store.revoke_all_persistent_sessions_for_user(
                profile.user_id, datetime.now(timezone.utc).isoformat()
            )
        logger.info("auth_event=password_changed user_id=%s", profile.user_id)
