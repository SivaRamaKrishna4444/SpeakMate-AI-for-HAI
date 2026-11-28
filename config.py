"""Secure configuration management for SpeakMate AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent
ENV_FILE_PATH: Path = PROJECT_ROOT / ".env"

DEFAULT_PRIMARY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "gemini-3.1-flash-lite"
DEFAULT_DB_PATH: Path = PROJECT_ROOT / "data" / "speakmate.db"


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


def resolve_database_path(raw_path: str | Path | None = None) -> str:
    """Resolve SQLite database path from explicit argument, env var, or default."""
    candidate = str(raw_path).strip() if raw_path is not None else os.getenv("SPEAKMATE_DB_PATH", "").strip()
    if not candidate:
        return str(DEFAULT_DB_PATH)
    if candidate == ":memory:" or candidate.startswith("file:"):
        return candidate
    path = Path(candidate)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return str(path)


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings loaded from environment variables."""

    gemini_api_key: str = field(repr=False)
    gemini_model: str
    gemini_fallback_model: str = ""
    gemini_tts_model: str = ""
    database_path: str = ""

    def __str__(self) -> str:
        key_status = "configured" if self.gemini_api_key else "missing"
        db_display = self.database_path or str(DEFAULT_DB_PATH)
        return (
            f"Settings(gemini_api_key=<{key_status}>, "
            f"gemini_model={self.gemini_model!r}, "
            f"gemini_fallback_model={self.gemini_fallback_model!r}, "
            f"gemini_tts_model={self.gemini_tts_model!r}, "
            f"database_path={db_display!r})"
        )


def load_settings(
    env_path: Path | None = None,
    *,
    require_api_key: bool = True,
    require_model: bool = True,
    require_tts_model: bool = False,
) -> Settings:
    """Load settings from `.env` and process environment without exposing secrets."""
    target_env = env_path if env_path is not None else ENV_FILE_PATH
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "").strip()
    gemini_fallback_model = os.getenv(
        "GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL
    ).strip()
    gemini_tts_model = os.getenv("GEMINI_TTS_MODEL", "").strip()
    database_path = resolve_database_path()

    missing: list[str] = []
    if require_api_key and not api_key:
        missing.append("GEMINI_API_KEY")
    if require_model and not gemini_model:
        missing.append("GEMINI_MODEL")
    if require_tts_model and not gemini_tts_model:
        missing.append("GEMINI_TTS_MODEL")

    if missing:
        missing_vars = ", ".join(missing)
        raise ConfigurationError(
            f"Missing required configuration variable(s): {missing_vars}. "
            f"Please set them in {target_env.name} before running SpeakMate AI."
        )

    if gemini_fallback_model == gemini_model:
        gemini_fallback_model = ""

    return Settings(
        gemini_api_key=api_key,
        gemini_model=gemini_model,
        gemini_fallback_model=gemini_fallback_model,
        gemini_tts_model=gemini_tts_model,
        database_path=database_path,
    )
