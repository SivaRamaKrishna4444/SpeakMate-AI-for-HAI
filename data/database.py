"""Modular SQLite database foundation and Phase 9B persistence for SpeakMate AI."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol

from config import resolve_database_path

USERS_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    username_normalized TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    password_salt TEXT NOT NULL,
    hash_params TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_users_username_normalized
    ON users (username_normalized);
"""

PHASE9B_SCHEMA = """
CREATE TABLE IF NOT EXISTS practice_conversations (
    conversation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    practice_mode TEXT NOT NULL,
    title TEXT NOT NULL,
    opening_message TEXT NOT NULL,
    turn_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_turn_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_user_mode_updated
    ON practice_conversations (user_id, practice_mode, updated_at DESC);

CREATE TABLE IF NOT EXISTS conversation_turns (
    turn_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES practice_conversations(conversation_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    practice_mode TEXT NOT NULL,
    client_turn_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    input_mode TEXT NOT NULL CHECK (input_mode IN ('typed', 'spoken')),
    user_text TEXT NOT NULL,
    original_transcript TEXT,
    assistant_reply TEXT NOT NULL,
    corrected_sentence TEXT,
    encouragement TEXT NOT NULL DEFAULT '',
    model_used TEXT NOT NULL DEFAULT '',
    parse_warning TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE (conversation_id, client_turn_id)
);
CREATE INDEX IF NOT EXISTS idx_turns_conv_idx
    ON conversation_turns (conversation_id, turn_index ASC);
CREATE INDEX IF NOT EXISTS idx_turns_user_created
    ON conversation_turns (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS turn_feedback_records (
    feedback_id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL UNIQUE REFERENCES conversation_turns(turn_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    practice_mode TEXT NOT NULL,
    grammar_corrections_json TEXT NOT NULL,
    vocabulary_suggestions_json TEXT NOT NULL,
    fluency_tips_json TEXT NOT NULL,
    personalized_exercise TEXT,
    pronunciation_observations_json TEXT NOT NULL,
    difficult_sounds_json TEXT NOT NULL,
    stress_tips_json TEXT NOT NULL,
    pronunciation_exercise TEXT,
    observations_available INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_user_created
    ON turn_feedback_records (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS speech_metric_records (
    metric_id TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL UNIQUE REFERENCES conversation_turns(turn_id) ON DELETE CASCADE,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    practice_mode TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    recording_duration_seconds REAL,
    estimated_wpm REAL,
    filler_count INTEGER NOT NULL DEFAULT 0,
    filler_frequencies_json TEXT NOT NULL,
    repetition_events INTEGER NOT NULL DEFAULT 0,
    additional_repeated_word_count INTEGER NOT NULL DEFAULT 0,
    repeated_words_json TEXT NOT NULL,
    acoustic_available INTEGER NOT NULL DEFAULT 0,
    active_speech_duration_seconds REAL,
    silence_duration_seconds REAL,
    internal_pause_count INTEGER,
    total_internal_pause_duration_seconds REAL,
    average_internal_pause_duration_seconds REAL,
    longest_internal_pause_duration_seconds REAL,
    speech_activity_ratio REAL,
    speech_to_silence_ratio REAL,
    clipping_detected INTEGER NOT NULL DEFAULT 0,
    quality_warnings_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_speech_metrics_user_created
    ON speech_metric_records (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS learning_memory_items (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    item_type TEXT NOT NULL,
    item_key TEXT NOT NULL,
    sample_original TEXT NOT NULL DEFAULT '',
    sample_corrected TEXT NOT NULL DEFAULT '',
    explanation_or_meaning TEXT NOT NULL DEFAULT '',
    occurrence_count INTEGER NOT NULL DEFAULT 1,
    last_turn_id TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    UNIQUE (user_id, item_type, item_key)
);
CREATE INDEX IF NOT EXISTS idx_memory_user_type_count
    ON learning_memory_items (user_id, item_type, occurrence_count DESC, last_seen_at DESC);
"""

PHASE9B1_SCHEMA = """
CREATE TABLE IF NOT EXISTS user_memory_settings (
    user_id TEXT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    personal_memory_enabled INTEGER NOT NULL DEFAULT 1,
    memory_mode TEXT NOT NULL DEFAULT 'ask_before_saving',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS personal_memories (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    category TEXT NOT NULL CHECK (
        category IN (
            'preferred_name',
            'hobby',
            'interest',
            'education',
            'career_goal',
            'learning_preference'
        )
    ),
    fact_text TEXT NOT NULL,
    normalized_key TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'approved')),
    source_mode TEXT NOT NULL DEFAULT '',
    source_turn_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (user_id, normalized_key)
);
CREATE INDEX IF NOT EXISTS idx_personal_mem_user_status
    ON personal_memories (user_id, status, updated_at DESC);

CREATE TABLE IF NOT EXISTS deleted_personal_memories (
    block_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    normalized_key TEXT NOT NULL,
    category TEXT NOT NULL,
    fact_lower TEXT NOT NULL,
    deleted_at TEXT NOT NULL,
    UNIQUE (user_id, normalized_key)
);
CREATE INDEX IF NOT EXISTS idx_deleted_mem_user_key
    ON deleted_personal_memories (user_id, normalized_key);
"""

AUTH_SESSIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    active_mode TEXT NOT NULL DEFAULT 'Everyday Conversation',
    active_conversation_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    revoked_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_auth_sessions_user_expires
    ON auth_sessions (user_id, expires_at DESC);
"""


class DatabaseError(RuntimeError):
    """Raised when a database operation fails safely without exposing internals."""


class DuplicateUsernameError(ValueError):
    """Raised when attempting to register an already existing username."""


class LearningRecordNotFoundError(LookupError):
    """Raised when a conversation or record does not exist for the authenticated user."""


@dataclass(frozen=True)
class UserProfile:
    """Public student account identity safe for session and UI display."""

    user_id: str
    username: str
    display_name: str
    created_at: str


@dataclass(frozen=True)
class UserCredentialsRecord:
    """Internal student credential record with sensitive hash fields hidden from repr."""

    user_id: str
    username: str
    display_name: str
    password_hash: str = field(repr=False)
    password_salt: str = field(repr=False)
    hash_params: str = field(repr=False)
    created_at: str

    def to_profile(self) -> UserProfile:
        """Return a safe public profile stripping password hash and salt."""
        return UserProfile(
            user_id=self.user_id,
            username=self.username,
            display_name=self.display_name,
            created_at=self.created_at,
        )


@dataclass(frozen=True)
class ConversationSummary:
    """Metadata summary of a saved student practice conversation."""

    conversation_id: str
    user_id: str
    practice_mode: str
    title: str
    opening_message: str
    turn_count: int
    created_at: str
    updated_at: str
    last_turn_at: str


@dataclass(frozen=True)
class SavedTurnRecord:
    """Persisted turn with its feedback and optional speech measurements."""

    turn_id: str
    conversation_id: str
    practice_mode: str
    turn_index: int
    input_mode: str
    user_text: str
    original_transcript: str | None
    assistant_reply: str
    corrected_sentence: str | None
    encouragement: str
    model_used: str
    parse_warning: str
    created_at: str
    feedback: dict[str, Any]
    speech_metrics: dict[str, Any] | None


@dataclass(frozen=True)
class SavedTurnWritePayload:
    """Normalized turn + feedback + optional speech metrics to persist atomically."""

    user_id: str
    conversation_id: str | None
    practice_mode: str
    opening_message: str
    title: str
    client_turn_id: str
    input_mode: str
    user_text: str
    original_transcript: str | None
    assistant_reply: str
    corrected_sentence: str | None
    encouragement: str
    model_used: str
    parse_warning: str
    created_at: str
    grammar_corrections: list[dict[str, Any]]
    vocabulary_suggestions: list[dict[str, Any]]
    fluency_tips: list[str]
    personalized_exercise: str | None
    pronunciation_observations: list[str]
    difficult_sounds: list[str]
    stress_tips: list[str]
    pronunciation_exercise: str | None
    observations_available: bool
    speech_metrics: dict[str, Any] | None = None


@dataclass(frozen=True)
class SavedTurnResult:
    """Result returned after saving (or deduplicating) a completed turn."""

    conversation_id: str
    turn_id: str
    created: bool


@dataclass(frozen=True)
class LearningMemoryEntry:
    """Persisted aggregated learning signal derived from saved feedback."""

    item_type: str
    item_key: str
    sample_original: str
    sample_corrected: str
    explanation_or_meaning: str
    occurrence_count: int
    last_seen_at: str


@dataclass(frozen=True)
class PersonalMemoryRecord:
    """Persisted personal student fact with explicit approval status."""

    memory_id: str
    user_id: str
    category: str
    fact_text: str
    normalized_key: str
    status: str  # "pending" or "approved"
    source_mode: str
    source_turn_id: str
    created_at: str
    updated_at: str


class UserStore(Protocol):
    """Abstract user storage contract so SQLite can be swapped for a hosted DB later."""

    def initialize(self) -> None:
        """Ensure required tables and indexes exist."""

    def create_user(
        self,
        *,
        user_id: str,
        username: str,
        username_normalized: str,
        display_name: str,
        password_hash: str,
        password_salt: str,
        hash_params: str,
        created_at: str,
    ) -> UserProfile:
        """Persist a new user account and return its safe public profile."""

    def get_credentials_by_username(
        self, username_normalized: str
    ) -> UserCredentialsRecord | None:
        """Look up a user's credential record by normalized username."""

    def get_profile_by_user_id(self, user_id: str) -> UserProfile | None:
        """Look up a user's public profile by internal unique user_id."""


class LearningStore(Protocol):
    """Abstract Phase 9B persistence contract for conversations, feedback, metrics, memory."""

    def save_completed_turn(self, payload: SavedTurnWritePayload) -> SavedTurnResult:
        """Atomically save a turn, feedback, optional speech metrics, and memory."""

    def list_conversations_for_user(
        self,
        user_id: str,
        *,
        practice_mode: str | None = None,
        limit: int = 50,
    ) -> list[ConversationSummary]:
        """List saved conversations owned by `user_id`."""

    def get_latest_conversation_for_mode(
        self, user_id: str, practice_mode: str
    ) -> tuple[ConversationSummary, list[SavedTurnRecord]] | None:
        """Return latest saved conversation and ordered turns for `(user_id, practice_mode)`."""

    def get_conversation_for_user(
        self, user_id: str, conversation_id: str
    ) -> tuple[ConversationSummary, list[SavedTurnRecord]]:
        """Return conversation and ordered turns if owned by `user_id`."""

    def delete_conversation_for_user(self, user_id: str, conversation_id: str) -> None:
        """Delete one conversation owned by `user_id` and recompute derived memory."""

    def rename_conversation_for_user(
        self, user_id: str, conversation_id: str, new_title: str
    ) -> str:
        """Rename one conversation owned by `user_id` and return the saved title."""

    def delete_all_learning_data_for_user(self, user_id: str) -> int:
        """Delete all saved learning records for `user_id` without removing the account."""

    def get_learning_memory_for_user(self, user_id: str) -> list[LearningMemoryEntry]:
        """Return derived learning memory items for `user_id`."""

    def get_user_turns_with_details(self, user_id: str) -> list[SavedTurnRecord]:
        """Return all saved turns with feedback and speech metrics for `user_id`."""


def _loads_json_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, TypeError):
        return []


def _loads_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError):
        return {}


class SQLiteUserStore:
    """Thread-safe, parameterized SQLite storage layer for accounts and learning records."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = resolve_database_path(db_path)
        self._init_lock = threading.Lock()
        self._initialized = False
        self.initialize()

    @property
    def db_path(self) -> str:
        """Return the resolved SQLite database file path."""
        return self._db_path

    def _ensure_parent_directory(self) -> None:
        if self._db_path != ":memory:" and not self._db_path.startswith("file:"):
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection with transaction commit/rollback and guaranteed close."""
        self._ensure_parent_directory()
        conn = sqlite3.connect(self._db_path, timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            try:
                conn.execute("PRAGMA journal_mode = WAL")
            except sqlite3.OperationalError:
                pass
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        """Initialize or non-destructively migrate SQLite schema idempotently."""
        with self._init_lock:
            try:
                with self._connection() as conn:
                    conn.executescript(USERS_TABLE_SCHEMA)
                    conn.executescript(PHASE9B_SCHEMA)
                    conn.executescript(PHASE9B1_SCHEMA)
                    conn.executescript(AUTH_SESSIONS_SCHEMA)
                    existing_cols = {
                        str(row["name"])
                        for row in conn.execute(
                            "PRAGMA table_info(user_memory_settings)"
                        ).fetchall()
                    }
                    if "memory_mode" not in existing_cols:
                        conn.execute(
                            """
                            ALTER TABLE user_memory_settings
                            ADD COLUMN memory_mode TEXT NOT NULL DEFAULT 'ask_before_saving'
                            """
                        )
                        conn.execute(
                            """
                            UPDATE user_memory_settings
                            SET memory_mode = CASE
                                WHEN personal_memory_enabled = 0 THEN 'off'
                                ELSE 'ask_before_saving'
                            END
                            """
                        )
                self._initialized = True
            except sqlite3.Error as exc:
                raise DatabaseError(
                    "Unable to initialize the SpeakMate AI database."
                ) from exc

    def create_user(
        self,
        *,
        user_id: str,
        username: str,
        username_normalized: str,
        display_name: str,
        password_hash: str,
        password_salt: str,
        hash_params: str,
        created_at: str,
    ) -> UserProfile:
        """Insert a new student account inside a transaction using parameterized SQL."""
        if not self._initialized:
            self.initialize()
        try:
            with self._connection() as conn:
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id,
                        username,
                        username_normalized,
                        display_name,
                        password_hash,
                        password_salt,
                        hash_params,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        username,
                        username_normalized,
                        display_name,
                        password_hash,
                        password_salt,
                        hash_params,
                        created_at,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateUsernameError(
                "That username is already taken. Please choose another username or log in."
            ) from exc
        except sqlite3.Error as exc:
            raise DatabaseError(
                "Unable to create the student account due to a database error."
            ) from exc

        return UserProfile(
            user_id=user_id,
            username=username,
            display_name=display_name,
            created_at=created_at,
        )

    def create_persistent_session(
        self,
        *,
        token_hash: str,
        user_id: str,
        active_mode: str,
        active_conversation_id: str,
        created_at: str,
        expires_at: str,
    ) -> None:
        """Persist a hashed authenticated session token for refresh survival."""
        if not self._initialized:
            self.initialize()
        try:
            with self._connection() as conn:
                conn.execute(
                    """
                    INSERT INTO auth_sessions (
                        token_hash, user_id, active_mode, active_conversation_id,
                        created_at, expires_at, last_seen_at, revoked_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        token_hash,
                        user_id,
                        active_mode,
                        active_conversation_id,
                        created_at,
                        expires_at,
                        created_at,
                    ),
                )
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to persist authentication session.") from exc

    def get_persistent_session(self, token_hash: str) -> dict[str, Any] | None:
        """Look up a persistent authenticated session joined with user profile."""
        if not self._initialized:
            self.initialize()
        cleaned = (token_hash or "").strip()
        if not cleaned:
            return None
        try:
            with self._connection() as conn:
                row = conn.execute(
                    """
                    SELECT
                        s.token_hash, s.user_id, s.active_mode, s.active_conversation_id,
                        s.created_at, s.expires_at, s.last_seen_at, s.revoked_at,
                        u.username, u.display_name
                    FROM auth_sessions s
                    JOIN users u ON u.user_id = s.user_id
                    WHERE s.token_hash = ?
                    LIMIT 1
                    """,
                    (cleaned,),
                ).fetchone()
                return dict(row) if row is not None else None
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to look up authentication session.") from exc

    def update_persistent_session(
        self,
        token_hash: str,
        *,
        last_seen_at: str | None = None,
        expires_at: str | None = None,
        active_mode: str | None = None,
        active_conversation_id: str | None = None,
    ) -> None:
        """Update activity timestamp or active mode/conversation on a persistent session."""
        if not self._initialized:
            self.initialize()
        cleaned = (token_hash or "").strip()
        if not cleaned:
            return
        fields: list[str] = []
        params: list[Any] = []
        if last_seen_at is not None:
            fields.append("last_seen_at = ?")
            params.append(last_seen_at)
        if expires_at is not None:
            fields.append("expires_at = ?")
            params.append(expires_at)
        if active_mode is not None:
            fields.append("active_mode = ?")
            params.append(active_mode)
        if active_conversation_id is not None:
            fields.append("active_conversation_id = ?")
            params.append(active_conversation_id)
        if not fields:
            return
        params.append(cleaned)
        try:
            with self._connection() as conn:
                conn.execute(
                    f"UPDATE auth_sessions SET {', '.join(fields)} WHERE token_hash = ? AND revoked_at IS NULL",
                    tuple(params),
                )
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to update authentication session.") from exc

    def revoke_persistent_session(self, token_hash: str, revoked_at: str) -> None:
        """Mark a persistent session revoked so it can never be restored after logout."""
        if not self._initialized:
            self.initialize()
        cleaned = (token_hash or "").strip()
        if not cleaned:
            return
        try:
            with self._connection() as conn:
                conn.execute(
                    """
                    UPDATE auth_sessions
                    SET revoked_at = ?
                    WHERE token_hash = ? AND revoked_at IS NULL
                    """,
                    (revoked_at, cleaned),
                )
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to revoke authentication session.") from exc

    def revoke_all_persistent_sessions_for_user(
        self, user_id: str, revoked_at: str
    ) -> int:
        """Revoke all active persistent sessions for `user_id` (e.g. on password change)."""
        if not self._initialized:
            self.initialize()
        cleaned = (user_id or "").strip()
        if not cleaned:
            return 0
        try:
            with self._connection() as conn:
                cur = conn.execute(
                    """
                    UPDATE auth_sessions
                    SET revoked_at = ?
                    WHERE user_id = ? AND revoked_at IS NULL
                    """,
                    (revoked_at, cleaned),
                )
                return int(cur.rowcount or 0)
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to revoke user sessions.") from exc

    def get_credentials_by_user_id(self, user_id: str) -> UserCredentialsRecord | None:
        """Fetch stored credentials by internal immutable `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned = (user_id or "").strip()
        if not cleaned:
            return None
        try:
            with self._connection() as conn:
                row = conn.execute(
                    """
                    SELECT
                        user_id,
                        username,
                        display_name,
                        password_hash,
                        password_salt,
                        hash_params,
                        created_at
                    FROM users
                    WHERE user_id = ?
                    LIMIT 1
                    """,
                    (cleaned,),
                ).fetchone()
                if row is None:
                    return None
                return UserCredentialsRecord(
                    user_id=str(row["user_id"]),
                    username=str(row["username"]),
                    display_name=str(row["display_name"]),
                    password_hash=str(row["password_hash"]),
                    password_salt=str(row["password_salt"]),
                    hash_params=str(row["hash_params"]),
                    created_at=str(row["created_at"]),
                )
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to look up student credentials.") from exc

    def list_user_profiles(self) -> list[UserProfile]:
        """List non-sensitive account profiles (user_id, username, display_name, created_at)."""
        if not self._initialized:
            self.initialize()
        try:
            with self._connection() as conn:
                rows = conn.execute(
                    """
                    SELECT user_id, username, display_name, created_at
                    FROM users
                    ORDER BY created_at ASC, username ASC
                    """
                ).fetchall()
                return [
                    UserProfile(
                        user_id=str(row["user_id"]),
                        username=str(row["username"]),
                        display_name=str(row["display_name"]),
                        created_at=str(row["created_at"]),
                    )
                    for row in rows
                ]
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to list student profiles.") from exc

    def update_user_display_name(self, user_id: str, display_name: str) -> UserProfile:
        """Update display name for `user_id` without altering user_id or learning data."""
        if not self._initialized:
            self.initialize()
        cleaned = (user_id or "").strip()
        if not cleaned:
            raise DatabaseError("Invalid user identifier.")
        try:
            with self._connection() as conn:
                cur = conn.execute(
                    "UPDATE users SET display_name = ? WHERE user_id = ?",
                    (display_name, cleaned),
                )
                if cur.rowcount == 0:
                    raise DatabaseError("Account not found.")
                row = conn.execute(
                    "SELECT user_id, username, display_name, created_at FROM users WHERE user_id = ? LIMIT 1",
                    (cleaned,),
                ).fetchone()
                return UserProfile(
                    user_id=str(row["user_id"]),
                    username=str(row["username"]),
                    display_name=str(row["display_name"]),
                    created_at=str(row["created_at"]),
                )
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to update display name.") from exc

    def update_user_username(
        self, user_id: str, username: str, username_normalized: str
    ) -> UserProfile:
        """Update username for `user_id` while enforcing case-insensitive uniqueness."""
        if not self._initialized:
            self.initialize()
        cleaned = (user_id or "").strip()
        if not cleaned:
            raise DatabaseError("Invalid user identifier.")
        try:
            with self._connection() as conn:
                cur = conn.execute(
                    """
                    UPDATE users
                    SET username = ?, username_normalized = ?
                    WHERE user_id = ?
                    """,
                    (username, username_normalized, cleaned),
                )
                if cur.rowcount == 0:
                    raise DatabaseError("Account not found.")
                row = conn.execute(
                    "SELECT user_id, username, display_name, created_at FROM users WHERE user_id = ? LIMIT 1",
                    (cleaned,),
                ).fetchone()
                return UserProfile(
                    user_id=str(row["user_id"]),
                    username=str(row["username"]),
                    display_name=str(row["display_name"]),
                    created_at=str(row["created_at"]),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateUsernameError(
                "That username is already taken. Please choose another username."
            ) from exc
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to update username.") from exc

    def update_user_password(
        self,
        user_id: str,
        *,
        password_hash: str,
        password_salt: str,
        hash_params: str,
    ) -> None:
        """Update salted scrypt password credentials for `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned = (user_id or "").strip()
        if not cleaned:
            raise DatabaseError("Invalid user identifier.")
        try:
            with self._connection() as conn:
                cur = conn.execute(
                    """
                    UPDATE users
                    SET password_hash = ?, password_salt = ?, hash_params = ?
                    WHERE user_id = ?
                    """,
                    (password_hash, password_salt, hash_params, cleaned),
                )
                if cur.rowcount == 0:
                    raise DatabaseError("Account not found.")
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to update password.") from exc

    def get_credentials_by_username(
        self, username_normalized: str
    ) -> UserCredentialsRecord | None:
        """Fetch stored credentials by normalized username via parameterized SQL."""
        if not self._initialized:
            self.initialize()
        cleaned = (username_normalized or "").strip().lower()
        if not cleaned:
            return None
        try:
            with self._connection() as conn:
                row = conn.execute(
                    """
                    SELECT
                        user_id,
                        username,
                        display_name,
                        password_hash,
                        password_salt,
                        hash_params,
                        created_at
                    FROM users
                    WHERE username_normalized = ?
                    LIMIT 1
                    """,
                    (cleaned,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to query student account records.") from exc

        if row is None:
            return None
        return UserCredentialsRecord(
            user_id=row["user_id"],
            username=row["username"],
            display_name=row["display_name"],
            password_hash=row["password_hash"],
            password_salt=row["password_salt"],
            hash_params=row["hash_params"],
            created_at=row["created_at"],
        )

    def get_profile_by_user_id(self, user_id: str) -> UserProfile | None:
        """Fetch public profile by unique internal user_id without exposing hash or salt."""
        if not self._initialized:
            self.initialize()
        cleaned_id = (user_id or "").strip()
        if not cleaned_id:
            return None
        try:
            with self._connection() as conn:
                row = conn.execute(
                    """
                    SELECT user_id, username, display_name, created_at
                    FROM users
                    WHERE user_id = ?
                    LIMIT 1
                    """,
                    (cleaned_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to query student profile records.") from exc

        if row is None:
            return None
        return UserProfile(
            user_id=row["user_id"],
            username=row["username"],
            display_name=row["display_name"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _rebuild_learning_memory_for_user_conn(
        conn: sqlite3.Connection, user_id: str
    ) -> None:
        """Recompute derived learning_memory_items atomically from remaining saved feedback."""
        conn.execute("DELETE FROM learning_memory_items WHERE user_id = ?", (user_id,))
        rows = conn.execute(
            """
            SELECT
                turn_id,
                grammar_corrections_json,
                vocabulary_suggestions_json,
                personalized_exercise,
                difficult_sounds_json,
                stress_tips_json,
                pronunciation_exercise,
                observations_available,
                created_at
            FROM turn_feedback_records
            WHERE user_id = ?
            ORDER BY created_at ASC, rowid ASC
            """,
            (user_id,),
        ).fetchall()

        # Aggregate keyed by (item_type, item_key)
        aggregated: dict[tuple[str, str], dict[str, Any]] = {}

        def _upsert_item(
            item_type: str,
            item_key: str,
            sample_original: str,
            sample_corrected: str,
            explanation_or_meaning: str,
            turn_id: str,
            created_at: str,
        ) -> None:
            key = (item_type, item_key)
            existing = aggregated.get(key)
            if existing is None:
                aggregated[key] = {
                    "sample_original": sample_original,
                    "sample_corrected": sample_corrected,
                    "explanation_or_meaning": explanation_or_meaning,
                    "occurrence_count": 1,
                    "last_turn_id": turn_id,
                    "last_seen_at": created_at,
                }
            else:
                existing["occurrence_count"] += 1
                existing["sample_original"] = sample_original or existing["sample_original"]
                existing["sample_corrected"] = sample_corrected or existing["sample_corrected"]
                existing["explanation_or_meaning"] = (
                    explanation_or_meaning or existing["explanation_or_meaning"]
                )
                existing["last_turn_id"] = turn_id
                existing["last_seen_at"] = created_at

        for row in rows:
            turn_id = str(row["turn_id"])
            created_at = str(row["created_at"])

            for g in _loads_json_list(row["grammar_corrections_json"]):
                if not isinstance(g, dict):
                    continue
                orig = str(g.get("original") or "").strip()
                corr = str(g.get("corrected") or "").strip()
                expl = str(g.get("explanation") or "").strip()
                if orig and corr:
                    g_key = f"{orig.lower()} => {corr.lower()}"
                    _upsert_item("grammar", g_key, orig, corr, expl, turn_id, created_at)

            for v in _loads_json_list(row["vocabulary_suggestions_json"]):
                if not isinstance(v, dict):
                    continue
                orig_w = str(v.get("original_word") or "").strip()
                sugg_w = str(v.get("suggested_word") or "").strip()
                meaning = str(v.get("meaning") or "").strip()
                if sugg_w:
                    v_key = sugg_w.lower()
                    _upsert_item("vocabulary", v_key, orig_w, sugg_w, meaning, turn_id, created_at)

            if row["observations_available"]:
                for sound in _loads_json_list(row["difficult_sounds_json"]):
                    cleaned_sound = str(sound or "").strip()
                    if cleaned_sound:
                        _upsert_item(
                            "pronunciation",
                            cleaned_sound.lower(),
                            cleaned_sound,
                            "",
                            "Detected speech clarity focus",
                            turn_id,
                            created_at,
                        )
                for tip in _loads_json_list(row["stress_tips_json"]):
                    cleaned_tip = str(tip or "").strip()
                    if cleaned_tip:
                        _upsert_item(
                            "pronunciation",
                            f"tip:{cleaned_tip.lower()[:80]}",
                            "",
                            "",
                            cleaned_tip,
                            turn_id,
                            created_at,
                        )

            exercise = str(row["personalized_exercise"] or "").strip()
            if exercise:
                _upsert_item(
                    "exercise",
                    exercise.lower()[:120],
                    "",
                    "",
                    exercise,
                    turn_id,
                    created_at,
                )

        if aggregated:
            conn.executemany(
                """
                INSERT INTO learning_memory_items (
                    memory_id,
                    user_id,
                    item_type,
                    item_key,
                    sample_original,
                    sample_corrected,
                    explanation_or_meaning,
                    occurrence_count,
                    last_turn_id,
                    last_seen_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        uuid.uuid4().hex,
                        user_id,
                        item_type,
                        item_key,
                        vals["sample_original"],
                        vals["sample_corrected"],
                        vals["explanation_or_meaning"],
                        vals["occurrence_count"],
                        vals["last_turn_id"],
                        vals["last_seen_at"],
                    )
                    for (item_type, item_key), vals in aggregated.items()
                ],
            )

    def save_completed_turn(self, payload: SavedTurnWritePayload) -> SavedTurnResult:
        """Persist a completed turn, feedback, speech metrics, and memory atomically."""
        if not self._initialized:
            self.initialize()

        cleaned_user_id = (payload.user_id or "").strip()
        if not cleaned_user_id:
            raise DatabaseError("Cannot save turn without a valid user_id.")

        cleaned_client_turn_id = (payload.client_turn_id or "").strip() or uuid.uuid4().hex

        try:
            with self._connection() as conn:
                conv_id = (payload.conversation_id or "").strip()
                if conv_id:
                    conv_row = conn.execute(
                        """
                        SELECT conversation_id, practice_mode, turn_count
                        FROM practice_conversations
                        WHERE conversation_id = ? AND user_id = ?
                        LIMIT 1
                        """,
                        (conv_id, cleaned_user_id),
                    ).fetchone()
                    if conv_row is None:
                        raise LearningRecordNotFoundError(
                            "Conversation not found for this student account."
                        )
                    if conv_row["practice_mode"] != payload.practice_mode:
                        raise DatabaseError(
                            "Conversation practice mode does not match turn mode."
                        )
                    dup_row = conn.execute(
                        """
                        SELECT turn_id
                        FROM conversation_turns
                        WHERE conversation_id = ? AND client_turn_id = ? AND user_id = ?
                        LIMIT 1
                        """,
                        (conv_id, cleaned_client_turn_id, cleaned_user_id),
                    ).fetchone()
                    if dup_row is not None:
                        return SavedTurnResult(
                            conversation_id=conv_id,
                            turn_id=str(dup_row["turn_id"]),
                            created=False,
                        )
                    next_turn_index = int(conv_row["turn_count"]) + 1
                else:
                    # Global idempotency guard even before conversation_id is assigned to UI state
                    global_dup = conn.execute(
                        """
                        SELECT conversation_id, turn_id
                        FROM conversation_turns
                        WHERE user_id = ? AND client_turn_id = ?
                        LIMIT 1
                        """,
                        (cleaned_user_id, cleaned_client_turn_id),
                    ).fetchone()
                    if global_dup is not None:
                        return SavedTurnResult(
                            conversation_id=str(global_dup["conversation_id"]),
                            turn_id=str(global_dup["turn_id"]),
                            created=False,
                        )
                    conv_id = uuid.uuid4().hex
                    next_turn_index = 1
                    conn.execute(
                        """
                        INSERT INTO practice_conversations (
                            conversation_id,
                            user_id,
                            practice_mode,
                            title,
                            opening_message,
                            turn_count,
                            created_at,
                            updated_at,
                            last_turn_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            conv_id,
                            cleaned_user_id,
                            payload.practice_mode,
                            payload.title,
                            payload.opening_message,
                            0,
                            payload.created_at,
                            payload.created_at,
                            payload.created_at,
                        ),
                    )

                turn_id = uuid.uuid4().hex
                conn.execute(
                    """
                    INSERT INTO conversation_turns (
                        turn_id,
                        conversation_id,
                        user_id,
                        practice_mode,
                        client_turn_id,
                        turn_index,
                        input_mode,
                        user_text,
                        original_transcript,
                        assistant_reply,
                        corrected_sentence,
                        encouragement,
                        model_used,
                        parse_warning,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        turn_id,
                        conv_id,
                        cleaned_user_id,
                        payload.practice_mode,
                        cleaned_client_turn_id,
                        next_turn_index,
                        payload.input_mode,
                        payload.user_text,
                        payload.original_transcript,
                        payload.assistant_reply,
                        payload.corrected_sentence,
                        payload.encouragement,
                        payload.model_used,
                        payload.parse_warning,
                        payload.created_at,
                    ),
                )

                conn.execute(
                    """
                    UPDATE practice_conversations
                    SET turn_count = ?, updated_at = ?, last_turn_at = ?
                    WHERE conversation_id = ? AND user_id = ?
                    """,
                    (
                        next_turn_index,
                        payload.created_at,
                        payload.created_at,
                        conv_id,
                        cleaned_user_id,
                    ),
                )

                conn.execute(
                    """
                    INSERT INTO turn_feedback_records (
                        feedback_id,
                        turn_id,
                        user_id,
                        practice_mode,
                        grammar_corrections_json,
                        vocabulary_suggestions_json,
                        fluency_tips_json,
                        personalized_exercise,
                        pronunciation_observations_json,
                        difficult_sounds_json,
                        stress_tips_json,
                        pronunciation_exercise,
                        observations_available,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex,
                        turn_id,
                        cleaned_user_id,
                        payload.practice_mode,
                        json.dumps(payload.grammar_corrections, ensure_ascii=True),
                        json.dumps(payload.vocabulary_suggestions, ensure_ascii=True),
                        json.dumps(payload.fluency_tips, ensure_ascii=True),
                        payload.personalized_exercise,
                        json.dumps(payload.pronunciation_observations, ensure_ascii=True),
                        json.dumps(payload.difficult_sounds, ensure_ascii=True),
                        json.dumps(payload.stress_tips, ensure_ascii=True),
                        payload.pronunciation_exercise,
                        1 if payload.observations_available else 0,
                        payload.created_at,
                    ),
                )

                if payload.speech_metrics is not None and payload.input_mode == "spoken":
                    sm = payload.speech_metrics
                    conn.execute(
                        """
                        INSERT INTO speech_metric_records (
                            metric_id,
                            turn_id,
                            user_id,
                            practice_mode,
                            word_count,
                            recording_duration_seconds,
                            estimated_wpm,
                            filler_count,
                            filler_frequencies_json,
                            repetition_events,
                            additional_repeated_word_count,
                            repeated_words_json,
                            acoustic_available,
                            active_speech_duration_seconds,
                            silence_duration_seconds,
                            internal_pause_count,
                            total_internal_pause_duration_seconds,
                            average_internal_pause_duration_seconds,
                            longest_internal_pause_duration_seconds,
                            speech_activity_ratio,
                            speech_to_silence_ratio,
                            clipping_detected,
                            quality_warnings_json,
                            created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            uuid.uuid4().hex,
                            turn_id,
                            cleaned_user_id,
                            payload.practice_mode,
                            int(sm.get("word_count") or 0),
                            sm.get("recording_duration_seconds"),
                            sm.get("estimated_wpm"),
                            int(sm.get("filler_count") or 0),
                            json.dumps(sm.get("filler_frequencies") or {}, ensure_ascii=True),
                            int(sm.get("repetition_events") or 0),
                            int(sm.get("additional_repeated_word_count") or 0),
                            json.dumps(sm.get("repeated_words") or [], ensure_ascii=True),
                            1 if sm.get("acoustic_available") else 0,
                            sm.get("active_speech_duration_seconds"),
                            sm.get("silence_duration_seconds"),
                            sm.get("internal_pause_count"),
                            sm.get("total_internal_pause_duration_seconds"),
                            sm.get("average_internal_pause_duration_seconds"),
                            sm.get("longest_internal_pause_duration_seconds"),
                            sm.get("speech_activity_ratio"),
                            sm.get("speech_to_silence_ratio"),
                            1 if sm.get("clipping_detected") else 0,
                            json.dumps(sm.get("quality_warnings") or [], ensure_ascii=True),
                            payload.created_at,
                        ),
                    )

                self._rebuild_learning_memory_for_user_conn(conn, cleaned_user_id)
                return SavedTurnResult(
                    conversation_id=conv_id,
                    turn_id=turn_id,
                    created=True,
                )
        except (LearningRecordNotFoundError, DatabaseError):
            raise
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to save completed conversation turn.") from exc

    @staticmethod
    def _row_to_conversation_summary(row: sqlite3.Row) -> ConversationSummary:
        return ConversationSummary(
            conversation_id=str(row["conversation_id"]),
            user_id=str(row["user_id"]),
            practice_mode=str(row["practice_mode"]),
            title=str(row["title"]),
            opening_message=str(row["opening_message"]),
            turn_count=int(row["turn_count"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            last_turn_at=str(row["last_turn_at"]),
        )

    @staticmethod
    def _row_to_saved_turn(row: sqlite3.Row) -> SavedTurnRecord:
        feedback = {
            "grammar_corrections": _loads_json_list(row["grammar_corrections_json"]),
            "vocabulary_suggestions": _loads_json_list(row["vocabulary_suggestions_json"]),
            "fluency_tips": _loads_json_list(row["fluency_tips_json"]),
            "personalized_exercise": row["personalized_exercise"],
            "pronunciation_observations": _loads_json_list(row["pronunciation_observations_json"]),
            "difficult_words_or_sounds": _loads_json_list(row["difficult_sounds_json"]),
            "stress_and_rhythm_tips": _loads_json_list(row["stress_tips_json"]),
            "pronunciation_exercise": row["pronunciation_exercise"],
            "observations_available": bool(row["observations_available"]),
        }
        speech_metrics: dict[str, Any] | None = None
        if row["metric_id"] is not None:
            speech_metrics = {
                "word_count": int(row["word_count"]),
                "recording_duration_seconds": row["recording_duration_seconds"],
                "estimated_wpm": row["estimated_wpm"],
                "filler_count": int(row["filler_count"]),
                "filler_frequencies": _loads_json_dict(row["filler_frequencies_json"]),
                "repetition_events": int(row["repetition_events"]),
                "additional_repeated_word_count": int(row["additional_repeated_word_count"]),
                "repeated_words": _loads_json_list(row["repeated_words_json"]),
                "acoustic_available": bool(row["acoustic_available"]),
                "active_speech_duration_seconds": row["active_speech_duration_seconds"],
                "silence_duration_seconds": row["silence_duration_seconds"],
                "internal_pause_count": row["internal_pause_count"],
                "total_internal_pause_duration_seconds": row["total_internal_pause_duration_seconds"],
                "average_internal_pause_duration_seconds": row["average_internal_pause_duration_seconds"],
                "longest_internal_pause_duration_seconds": row["longest_internal_pause_duration_seconds"],
                "speech_activity_ratio": row["speech_activity_ratio"],
                "speech_to_silence_ratio": row["speech_to_silence_ratio"],
                "clipping_detected": bool(row["clipping_detected"]),
                "quality_warnings": _loads_json_list(row["quality_warnings_json"]),
            }
        return SavedTurnRecord(
            turn_id=str(row["turn_id"]),
            conversation_id=str(row["conversation_id"]),
            practice_mode=str(row["practice_mode"]),
            turn_index=int(row["turn_index"]),
            input_mode=str(row["input_mode"]),
            user_text=str(row["user_text"]),
            original_transcript=row["original_transcript"],
            assistant_reply=str(row["assistant_reply"]),
            corrected_sentence=row["corrected_sentence"],
            encouragement=str(row["encouragement"] or ""),
            model_used=str(row["model_used"] or ""),
            parse_warning=str(row["parse_warning"] or ""),
            created_at=str(row["created_at"]),
            feedback=feedback,
            speech_metrics=speech_metrics,
        )

    def list_conversations_for_user(
        self,
        user_id: str,
        *,
        practice_mode: str | None = None,
        limit: int = 50,
    ) -> list[ConversationSummary]:
        """List saved conversations owned strictly by `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            return []
        safe_limit = max(1, min(200, int(limit)))
        try:
            with self._connection() as conn:
                if practice_mode:
                    rows = conn.execute(
                        """
                        SELECT *
                        FROM practice_conversations
                        WHERE user_id = ? AND practice_mode = ?
                        ORDER BY updated_at DESC, rowid DESC
                        LIMIT ?
                        """,
                        (cleaned_user_id, practice_mode, safe_limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT *
                        FROM practice_conversations
                        WHERE user_id = ?
                        ORDER BY updated_at DESC, rowid DESC
                        LIMIT ?
                        """,
                        (cleaned_user_id, safe_limit),
                    ).fetchall()
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to list saved conversations.") from exc
        return [self._row_to_conversation_summary(r) for r in rows]

    def _fetch_turns_for_conversation_conn(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        conversation_id: str,
    ) -> list[SavedTurnRecord]:
        rows = conn.execute(
            """
            SELECT
                t.*,
                f.grammar_corrections_json,
                f.vocabulary_suggestions_json,
                f.fluency_tips_json,
                f.personalized_exercise,
                f.pronunciation_observations_json,
                f.difficult_sounds_json,
                f.stress_tips_json,
                f.pronunciation_exercise,
                f.observations_available,
                s.metric_id,
                s.word_count,
                s.recording_duration_seconds,
                s.estimated_wpm,
                s.filler_count,
                s.filler_frequencies_json,
                s.repetition_events,
                s.additional_repeated_word_count,
                s.repeated_words_json,
                s.acoustic_available,
                s.active_speech_duration_seconds,
                s.silence_duration_seconds,
                s.internal_pause_count,
                s.total_internal_pause_duration_seconds,
                s.average_internal_pause_duration_seconds,
                s.longest_internal_pause_duration_seconds,
                s.speech_activity_ratio,
                s.speech_to_silence_ratio,
                s.clipping_detected,
                s.quality_warnings_json
            FROM conversation_turns t
            LEFT JOIN turn_feedback_records f
                ON f.turn_id = t.turn_id AND f.user_id = t.user_id
            LEFT JOIN speech_metric_records s
                ON s.turn_id = t.turn_id AND s.user_id = t.user_id
            WHERE t.conversation_id = ? AND t.user_id = ?
            ORDER BY t.turn_index ASC, t.rowid ASC
            """,
            (conversation_id, user_id),
        ).fetchall()
        return [self._row_to_saved_turn(r) for r in rows]

    def get_latest_conversation_for_mode(
        self, user_id: str, practice_mode: str
    ) -> tuple[ConversationSummary, list[SavedTurnRecord]] | None:
        """Return latest saved conversation and ordered turns for `(user_id, practice_mode)`."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            return None
        try:
            with self._connection() as conn:
                conv_row = conn.execute(
                    """
                    SELECT *
                    FROM practice_conversations
                    WHERE user_id = ? AND practice_mode = ?
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT 1
                    """,
                    (cleaned_user_id, practice_mode),
                ).fetchone()
                if conv_row is None:
                    return None
                summary = self._row_to_conversation_summary(conv_row)
                turns = self._fetch_turns_for_conversation_conn(
                    conn, cleaned_user_id, summary.conversation_id
                )
                return summary, turns
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to load latest mode conversation.") from exc

    def get_conversation_for_user(
        self, user_id: str, conversation_id: str
    ) -> tuple[ConversationSummary, list[SavedTurnRecord]]:
        """Load one saved conversation only if owned by `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        cleaned_conv_id = (conversation_id or "").strip()
        if not cleaned_user_id or not cleaned_conv_id:
            raise LearningRecordNotFoundError("Conversation not found.")
        try:
            with self._connection() as conn:
                conv_row = conn.execute(
                    """
                    SELECT *
                    FROM practice_conversations
                    WHERE conversation_id = ? AND user_id = ?
                    LIMIT 1
                    """,
                    (cleaned_conv_id, cleaned_user_id),
                ).fetchone()
                if conv_row is None:
                    raise LearningRecordNotFoundError(
                        "Conversation not found or access denied."
                    )
                summary = self._row_to_conversation_summary(conv_row)
                turns = self._fetch_turns_for_conversation_conn(
                    conn, cleaned_user_id, summary.conversation_id
                )
                return summary, turns
        except LearningRecordNotFoundError:
            raise
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to load saved conversation.") from exc

    def delete_conversation_for_user(self, user_id: str, conversation_id: str) -> None:
        """Delete one conversation owned by `user_id` and rebuild derived memory."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        cleaned_conv_id = (conversation_id or "").strip()
        if not cleaned_user_id or not cleaned_conv_id:
            raise LearningRecordNotFoundError("Conversation not found.")
        try:
            with self._connection() as conn:
                cur = conn.execute(
                    """
                    DELETE FROM practice_conversations
                    WHERE conversation_id = ? AND user_id = ?
                    """,
                    (cleaned_conv_id, cleaned_user_id),
                )
                if cur.rowcount == 0:
                    raise LearningRecordNotFoundError(
                        "Conversation not found or access denied."
                    )
                self._rebuild_learning_memory_for_user_conn(conn, cleaned_user_id)
        except LearningRecordNotFoundError:
            raise
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to delete conversation.") from exc

    def rename_conversation_for_user(
        self, user_id: str, conversation_id: str, new_title: str
    ) -> str:
        """Rename one conversation owned by `user_id` and return the saved title."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        cleaned_conv_id = (conversation_id or "").strip()
        if not cleaned_user_id or not cleaned_conv_id:
            raise LearningRecordNotFoundError("Conversation not found.")
        cleaned_title = "".join(
            ch if ch >= " " and ch != "\x7f" else " " for ch in str(new_title or "")
        )
        cleaned_title = " ".join(cleaned_title.split()).strip()
        if not cleaned_title:
            raise ValueError("Conversation title cannot be empty.")
        if len(cleaned_title) > 60:
            cleaned_title = cleaned_title[:60].rstrip()
        try:
            with self._connection() as conn:
                cur = conn.execute(
                    """
                    UPDATE practice_conversations
                    SET title = ?
                    WHERE conversation_id = ? AND user_id = ?
                    """,
                    (cleaned_title, cleaned_conv_id, cleaned_user_id),
                )
                if cur.rowcount == 0:
                    raise LearningRecordNotFoundError(
                        "Conversation not found or access denied."
                    )
            return cleaned_title
        except (LearningRecordNotFoundError, ValueError):
            raise
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to rename conversation.") from exc

    def delete_all_learning_data_for_user(self, user_id: str) -> int:
        """Delete all saved learning history, feedback, metrics, and memory for `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            return 0
        try:
            with self._connection() as conn:
                conn.execute(
                    "DELETE FROM personal_memories WHERE user_id = ?",
                    (cleaned_user_id,),
                )
                conn.execute(
                    "DELETE FROM learning_memory_items WHERE user_id = ?",
                    (cleaned_user_id,),
                )
                conn.execute(
                    "DELETE FROM speech_metric_records WHERE user_id = ?",
                    (cleaned_user_id,),
                )
                conn.execute(
                    "DELETE FROM turn_feedback_records WHERE user_id = ?",
                    (cleaned_user_id,),
                )
                conn.execute(
                    "DELETE FROM conversation_turns WHERE user_id = ?",
                    (cleaned_user_id,),
                )
                cur = conn.execute(
                    "DELETE FROM practice_conversations WHERE user_id = ?",
                    (cleaned_user_id,),
                )
                return int(cur.rowcount)
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to delete saved learning data.") from exc

    def get_learning_memory_for_user(self, user_id: str) -> list[LearningMemoryEntry]:
        """Return derived learning memory items owned by `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            return []
        try:
            with self._connection() as conn:
                rows = conn.execute(
                    """
                    SELECT
                        item_type,
                        item_key,
                        sample_original,
                        sample_corrected,
                        explanation_or_meaning,
                        occurrence_count,
                        last_seen_at
                    FROM learning_memory_items
                    WHERE user_id = ?
                    ORDER BY occurrence_count DESC, last_seen_at DESC, rowid DESC
                    """,
                    (cleaned_user_id,),
                ).fetchall()
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to read learning memory records.") from exc
        return [
            LearningMemoryEntry(
                item_type=str(r["item_type"]),
                item_key=str(r["item_key"]),
                sample_original=str(r["sample_original"]),
                sample_corrected=str(r["sample_corrected"]),
                explanation_or_meaning=str(r["explanation_or_meaning"]),
                occurrence_count=int(r["occurrence_count"]),
                last_seen_at=str(r["last_seen_at"]),
            )
            for r in rows
        ]

    def get_user_turns_with_details(self, user_id: str) -> list[SavedTurnRecord]:
        """Return all persisted turns, feedback, and speech metrics for `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            return []
        try:
            with self._connection() as conn:
                rows = conn.execute(
                    """
                    SELECT
                        t.*,
                        f.grammar_corrections_json,
                        f.vocabulary_suggestions_json,
                        f.fluency_tips_json,
                        f.personalized_exercise,
                        f.pronunciation_observations_json,
                        f.difficult_sounds_json,
                        f.stress_tips_json,
                        f.pronunciation_exercise,
                        f.observations_available,
                        s.metric_id,
                        s.word_count,
                        s.recording_duration_seconds,
                        s.estimated_wpm,
                        s.filler_count,
                        s.filler_frequencies_json,
                        s.repetition_events,
                        s.additional_repeated_word_count,
                        s.repeated_words_json,
                        s.acoustic_available,
                        s.active_speech_duration_seconds,
                        s.silence_duration_seconds,
                        s.internal_pause_count,
                        s.total_internal_pause_duration_seconds,
                        s.average_internal_pause_duration_seconds,
                        s.longest_internal_pause_duration_seconds,
                        s.speech_activity_ratio,
                        s.speech_to_silence_ratio,
                        s.clipping_detected,
                        s.quality_warnings_json
                    FROM conversation_turns t
                    LEFT JOIN turn_feedback_records f
                        ON f.turn_id = t.turn_id AND f.user_id = t.user_id
                    LEFT JOIN speech_metric_records s
                        ON s.turn_id = t.turn_id AND s.user_id = t.user_id
                    WHERE t.user_id = ?
                    ORDER BY t.created_at ASC, t.rowid ASC
                    """,
                    (cleaned_user_id,),
                ).fetchall()
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to load student turn history.") from exc
        return [self._row_to_saved_turn(r) for r in rows]

    @staticmethod
    def _row_to_personal_memory(row: sqlite3.Row) -> PersonalMemoryRecord:
        return PersonalMemoryRecord(
            memory_id=str(row["memory_id"]),
            user_id=str(row["user_id"]),
            category=str(row["category"]),
            fact_text=str(row["fact_text"]),
            normalized_key=str(row["normalized_key"]),
            status=str(row["status"]),
            source_mode=str(row["source_mode"] or ""),
            source_turn_id=str(row["source_turn_id"] or ""),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def get_personal_memory_mode(self, user_id: str) -> str:
        """Return persistent memory mode ('smart_auto_save', 'ask_before_saving', or 'off')."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            return "ask_before_saving"
        try:
            with self._connection() as conn:
                row = conn.execute(
                    """
                    SELECT personal_memory_enabled, memory_mode
                    FROM user_memory_settings
                    WHERE user_id = ?
                    LIMIT 1
                    """,
                    (cleaned_user_id,),
                ).fetchone()
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to read personal memory setting.") from exc
        if row is None:
            return "ask_before_saving"
        if not bool(row["personal_memory_enabled"]):
            return "off"
        mode = str(row["memory_mode"] or "ask_before_saving").strip().lower()
        if mode in ("smart_auto_save", "ask_before_saving", "off"):
            return mode
        return "ask_before_saving"

    def set_personal_memory_mode(
        self, user_id: str, memory_mode: str, updated_at: str
    ) -> str:
        """Persist hybrid personal memory mode ('smart_auto_save', 'ask_before_saving', or 'off')."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            raise DatabaseError("Missing user_id for memory settings.")
        normalized = str(memory_mode or "ask_before_saving").strip().lower()
        if normalized not in ("smart_auto_save", "ask_before_saving", "off"):
            normalized = "ask_before_saving"
        enabled_val = 0 if normalized == "off" else 1
        try:
            with self._connection() as conn:
                conn.execute(
                    """
                    INSERT INTO user_memory_settings (
                        user_id, personal_memory_enabled, memory_mode, updated_at
                    )
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        personal_memory_enabled = excluded.personal_memory_enabled,
                        memory_mode = excluded.memory_mode,
                        updated_at = excluded.updated_at
                    """,
                    (cleaned_user_id, enabled_val, normalized, updated_at),
                )
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to update personal memory setting.") from exc
        return normalized

    def get_personal_memory_enabled(self, user_id: str) -> bool:
        """Return whether personal memory is enabled for `user_id` (defaults True)."""
        return self.get_personal_memory_mode(user_id) != "off"

    def set_personal_memory_enabled(
        self, user_id: str, enabled: bool, updated_at: str
    ) -> bool:
        """Persist personal memory enabled/disabled flag for `user_id`."""
        current = self.get_personal_memory_mode(user_id)
        if not enabled:
            self.set_personal_memory_mode(user_id, "off", updated_at)
            return False
        next_mode = current if current in ("smart_auto_save", "ask_before_saving") else "ask_before_saving"
        self.set_personal_memory_mode(user_id, next_mode, updated_at)
        return True

    def list_personal_memories(
        self,
        user_id: str,
        *,
        status: str | None = None,
    ) -> list[PersonalMemoryRecord]:
        """List personal memories strictly owned by `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            return []
        try:
            with self._connection() as conn:
                if status in ("pending", "approved"):
                    rows = conn.execute(
                        """
                        SELECT *
                        FROM personal_memories
                        WHERE user_id = ? AND status = ?
                        ORDER BY updated_at DESC, rowid DESC
                        """,
                        (cleaned_user_id, status),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT *
                        FROM personal_memories
                        WHERE user_id = ?
                        ORDER BY
                            CASE status WHEN 'pending' THEN 0 ELSE 1 END,
                            updated_at DESC,
                            rowid DESC
                        """,
                        (cleaned_user_id,),
                    ).fetchall()
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to load personal memories.") from exc
        return [self._row_to_personal_memory(r) for r in rows]

    def is_personal_memory_deleted(
        self, user_id: str, category: str, fact_text: str
    ) -> bool:
        """Return True if `(category, fact_text)` has an active deletion tombstone for `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        cleaned_fact = " ".join((fact_text or "").split()).strip()
        if not cleaned_user_id or not cleaned_fact:
            return False
        fact_lower = cleaned_fact.lower()
        norm_key = f"{category}:{fact_lower}"
        try:
            with self._connection() as conn:
                row = conn.execute(
                    """
                    SELECT 1
                    FROM deleted_personal_memories
                    WHERE user_id = ? AND (normalized_key = ? OR (category = ? AND fact_lower = ?))
                    LIMIT 1
                    """,
                    (cleaned_user_id, norm_key, category, fact_lower),
                ).fetchone()
                return row is not None
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to inspect deleted personal memories.") from exc

    def upsert_personal_memory(
        self,
        user_id: str,
        *,
        category: str,
        fact_text: str,
        status: str,
        source_mode: str = "",
        source_turn_id: str = "",
        now_iso: str,
        allow_unblock: bool = False,
    ) -> PersonalMemoryRecord | None:
        """Create or update a personal memory fact unless previously deleted/rejected."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        cleaned_fact = " ".join((fact_text or "").split()).strip()
        if not cleaned_user_id or not cleaned_fact:
            return None
        fact_lower = cleaned_fact.lower()
        norm_key = f"{category}:{fact_lower}"

        try:
            with self._connection() as conn:
                blocked = conn.execute(
                    """
                    SELECT 1
                    FROM deleted_personal_memories
                    WHERE user_id = ? AND (normalized_key = ? OR (category = ? AND fact_lower = ?))
                    LIMIT 1
                    """,
                    (cleaned_user_id, norm_key, category, fact_lower),
                ).fetchone()
                if blocked is not None:
                    if not allow_unblock:
                        return None
                    conn.execute(
                        """
                        DELETE FROM deleted_personal_memories
                        WHERE user_id = ? AND (normalized_key = ? OR (category = ? AND fact_lower = ?))
                        """,
                        (cleaned_user_id, norm_key, category, fact_lower),
                    )

                existing = conn.execute(
                    """
                    SELECT *
                    FROM personal_memories
                    WHERE user_id = ? AND normalized_key = ?
                    LIMIT 1
                    """,
                    (cleaned_user_id, norm_key),
                ).fetchone()
                if existing is not None:
                    next_status = (
                        "approved"
                        if (existing["status"] == "approved" or status == "approved")
                        else "pending"
                    )
                    conn.execute(
                        """
                        UPDATE personal_memories
                        SET fact_text = ?, status = ?, updated_at = ?
                        WHERE memory_id = ? AND user_id = ?
                        """,
                        (
                            cleaned_fact,
                            next_status,
                            now_iso,
                            existing["memory_id"],
                            cleaned_user_id,
                        ),
                    )
                    updated_row = conn.execute(
                        "SELECT * FROM personal_memories WHERE memory_id = ? AND user_id = ?",
                        (existing["memory_id"], cleaned_user_id),
                    ).fetchone()
                    return self._row_to_personal_memory(updated_row)

                # If explicitly approving a new preferred_name, replace prior approved preferred_name
                # only when explicitly approved (pending preferred_name waits until user confirms).
                if category == "preferred_name" and status == "approved":
                    conn.execute(
                        """
                        DELETE FROM personal_memories
                        WHERE user_id = ? AND category = 'preferred_name' AND status = 'approved'
                        """,
                        (cleaned_user_id,),
                    )

                memory_id = uuid.uuid4().hex
                conn.execute(
                    """
                    INSERT INTO personal_memories (
                        memory_id,
                        user_id,
                        category,
                        fact_text,
                        normalized_key,
                        status,
                        source_mode,
                        source_turn_id,
                        created_at,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        cleaned_user_id,
                        category,
                        cleaned_fact,
                        norm_key,
                        status,
                        source_mode,
                        source_turn_id,
                        now_iso,
                        now_iso,
                    ),
                )
                created_row = conn.execute(
                    "SELECT * FROM personal_memories WHERE memory_id = ? AND user_id = ?",
                    (memory_id, cleaned_user_id),
                ).fetchone()
                return self._row_to_personal_memory(created_row)
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to store personal memory record.") from exc

    def approve_personal_memory(
        self, user_id: str, memory_id: str, now_iso: str
    ) -> PersonalMemoryRecord:
        """Approve a single personal memory owned by `user_id`."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        cleaned_mem_id = (memory_id or "").strip()
        try:
            with self._connection() as conn:
                row = conn.execute(
                    """
                    SELECT *
                    FROM personal_memories
                    WHERE memory_id = ? AND user_id = ?
                    LIMIT 1
                    """,
                    (cleaned_mem_id, cleaned_user_id),
                ).fetchone()
                if row is None:
                    raise LearningRecordNotFoundError(
                        "Personal memory not found or access denied."
                    )
                if row["category"] == "preferred_name":
                    conn.execute(
                        """
                        DELETE FROM personal_memories
                        WHERE user_id = ? AND category = 'preferred_name'
                            AND status = 'approved' AND memory_id != ?
                        """,
                        (cleaned_user_id, cleaned_mem_id),
                    )
                conn.execute(
                    """
                    UPDATE personal_memories
                    SET status = 'approved', updated_at = ?
                    WHERE memory_id = ? AND user_id = ?
                    """,
                    (now_iso, cleaned_mem_id, cleaned_user_id),
                )
                updated = conn.execute(
                    "SELECT * FROM personal_memories WHERE memory_id = ? AND user_id = ?",
                    (cleaned_mem_id, cleaned_user_id),
                ).fetchone()
                return self._row_to_personal_memory(updated)
        except LearningRecordNotFoundError:
            raise
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to approve personal memory.") from exc

    def approve_all_pending_personal_memories(self, user_id: str, now_iso: str) -> int:
        """Approve all pending memories for `user_id`, keeping latest preferred_name cleanly."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            return 0
        try:
            with self._connection() as conn:
                pending_names = conn.execute(
                    """
                    SELECT memory_id
                    FROM personal_memories
                    WHERE user_id = ? AND category = 'preferred_name' AND status = 'pending'
                    ORDER BY updated_at DESC, rowid DESC
                    """,
                    (cleaned_user_id,),
                ).fetchall()
                if pending_names:
                    keep_id = str(pending_names[0]["memory_id"])
                    conn.execute(
                        """
                        DELETE FROM personal_memories
                        WHERE user_id = ? AND category = 'preferred_name' AND memory_id != ?
                        """,
                        (cleaned_user_id, keep_id),
                    )
                cur = conn.execute(
                    """
                    UPDATE personal_memories
                    SET status = 'approved', updated_at = ?
                    WHERE user_id = ? AND status = 'pending'
                    """,
                    (now_iso, cleaned_user_id),
                )
                return int(cur.rowcount)
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to approve pending personal memories.") from exc

    def update_personal_memory(
        self,
        user_id: str,
        memory_id: str,
        *,
        category: str,
        fact_text: str,
        approve: bool,
        now_iso: str,
    ) -> PersonalMemoryRecord:
        """Edit an existing user-owned personal memory cleanly."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        cleaned_mem_id = (memory_id or "").strip()
        cleaned_fact = " ".join((fact_text or "").split()).strip()
        if not cleaned_fact:
            raise ValueError("Edited memory text cannot be empty.")
        fact_lower = cleaned_fact.lower()
        norm_key = f"{category}:{fact_lower}"
        try:
            with self._connection() as conn:
                existing = conn.execute(
                    "SELECT * FROM personal_memories WHERE memory_id = ? AND user_id = ? LIMIT 1",
                    (cleaned_mem_id, cleaned_user_id),
                ).fetchone()
                if existing is None:
                    raise LearningRecordNotFoundError(
                        "Personal memory not found or access denied."
                    )
                conn.execute(
                    """
                    DELETE FROM deleted_personal_memories
                    WHERE user_id = ? AND normalized_key = ?
                    """,
                    (cleaned_user_id, norm_key),
                )
                # Remove any duplicate entry with same target norm_key on different memory_id.
                conn.execute(
                    """
                    DELETE FROM personal_memories
                    WHERE user_id = ? AND normalized_key = ? AND memory_id != ?
                    """,
                    (cleaned_user_id, norm_key, cleaned_mem_id),
                )
                next_status = (
                    "approved" if (approve or existing["status"] == "approved") else "pending"
                )
                if category == "preferred_name" and next_status == "approved":
                    conn.execute(
                        """
                        DELETE FROM personal_memories
                        WHERE user_id = ? AND category = 'preferred_name'
                            AND status = 'approved' AND memory_id != ?
                        """,
                        (cleaned_user_id, cleaned_mem_id),
                    )
                conn.execute(
                    """
                    UPDATE personal_memories
                    SET category = ?, fact_text = ?, normalized_key = ?,
                        status = ?, updated_at = ?
                    WHERE memory_id = ? AND user_id = ?
                    """,
                    (
                        category,
                        cleaned_fact,
                        norm_key,
                        next_status,
                        now_iso,
                        cleaned_mem_id,
                        cleaned_user_id,
                    ),
                )
                updated = conn.execute(
                    "SELECT * FROM personal_memories WHERE memory_id = ? AND user_id = ?",
                    (cleaned_mem_id, cleaned_user_id),
                ).fetchone()
                return self._row_to_personal_memory(updated)
        except LearningRecordNotFoundError:
            raise
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to update personal memory.") from exc

    def delete_personal_memory(
        self, user_id: str, memory_id: str, now_iso: str
    ) -> PersonalMemoryRecord:
        """Delete a memory owned by `user_id` and tombstone it against auto-recreation."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        cleaned_mem_id = (memory_id or "").strip()
        try:
            with self._connection() as conn:
                row = conn.execute(
                    "SELECT * FROM personal_memories WHERE memory_id = ? AND user_id = ? LIMIT 1",
                    (cleaned_mem_id, cleaned_user_id),
                ).fetchone()
                if row is None:
                    raise LearningRecordNotFoundError(
                        "Personal memory not found or access denied."
                    )
                record = self._row_to_personal_memory(row)
                conn.execute(
                    "DELETE FROM personal_memories WHERE memory_id = ? AND user_id = ?",
                    (cleaned_mem_id, cleaned_user_id),
                )
                conn.execute(
                    """
                    INSERT INTO deleted_personal_memories (
                        block_id, user_id, normalized_key, category, fact_lower, deleted_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_id, normalized_key) DO UPDATE SET
                        deleted_at = excluded.deleted_at
                    """,
                    (
                        uuid.uuid4().hex,
                        cleaned_user_id,
                        record.normalized_key,
                        record.category,
                        record.fact_text.lower(),
                        now_iso,
                    ),
                )
                return record
        except LearningRecordNotFoundError:
            raise
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to delete personal memory.") from exc

    def delete_all_personal_memories(self, user_id: str, now_iso: str) -> int:
        """Delete all personal memories for `user_id` and tombstone existing entries."""
        if not self._initialized:
            self.initialize()
        cleaned_user_id = (user_id or "").strip()
        if not cleaned_user_id:
            return 0
        try:
            with self._connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM personal_memories WHERE user_id = ?",
                    (cleaned_user_id,),
                ).fetchall()
                for row in rows:
                    conn.execute(
                        """
                        INSERT INTO deleted_personal_memories (
                            block_id, user_id, normalized_key, category, fact_lower, deleted_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(user_id, normalized_key) DO UPDATE SET
                            deleted_at = excluded.deleted_at
                        """,
                        (
                            uuid.uuid4().hex,
                            cleaned_user_id,
                            str(row["normalized_key"]),
                            str(row["category"]),
                            str(row["fact_text"]).lower(),
                            now_iso,
                        ),
                    )
                cur = conn.execute(
                    "DELETE FROM personal_memories WHERE user_id = ?",
                    (cleaned_user_id,),
                )
                return int(cur.rowcount)
        except sqlite3.Error as exc:
            raise DatabaseError("Unable to clear personal memories.") from exc
