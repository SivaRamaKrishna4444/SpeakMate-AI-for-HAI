"""Secure local developer CLI to reset a student account password in SQLite.

Usage (Windows PowerShell):
    python scripts/reset_password.py
    python scripts/reset_password.py --username first_test
    python scripts/reset_password.py --list

Local CLI only. Never prints or logs passwords, salts, hashes, or tokens.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import resolve_database_path  # noqa: E402
from data.database import DatabaseError, SQLiteUserStore, UserProfile  # noqa: E402
from services.auth_service import (  # noqa: E402
    AuthError,
    hash_password,
    validate_registration_passwords,
)


def _format_accounts(profiles: list[UserProfile]) -> list[str]:
    lines = ["Existing accounts:"]
    for idx, prof in enumerate(profiles, start=1):
        created = (prof.created_at or "")[:10] or "unknown"
        lines.append(
            f"  {idx}. username={prof.username} | display_name={prof.display_name} | created={created}"
        )
    return lines


def run_reset_cli(
    argv: list[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    getpass_fn: Callable[[str], str] = getpass.getpass,
    out_fn: Callable[[str], None] = print,
    err_fn: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr),
) -> int:
    """Execute the interactive local password-reset workflow."""
    parser = argparse.ArgumentParser(
        description="Secure local SpeakMate AI developer password-reset utility."
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Optional path to SQLite database (defaults to SPEAKMATE_DB_PATH or data/speakmate.db).",
    )
    parser.add_argument(
        "--username",
        default=None,
        help="Target username to reset (case-insensitive).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List existing usernames and display names and exit.",
    )
    args = parser.parse_args(argv)

    db_path = Path(resolve_database_path(args.db))
    if not db_path.is_file():
        err_fn(f"Database file not found: {db_path}")
        return 1

    store = SQLiteUserStore(db_path=db_path)
    try:
        profiles = store.list_user_profiles()
    except DatabaseError as exc:
        err_fn(f"Database error: {exc}")
        return 1

    if not profiles:
        out_fn("No registered accounts found in the database.")
        return 0 if args.list else 1

    for line in _format_accounts(profiles):
        out_fn(line)

    if args.list:
        return 0

    raw_username = args.username if args.username is not None else input_fn("Enter username to reset: ")
    selected_norm = (raw_username or "").strip().lower()
    if not selected_norm:
        err_fn("Aborted: username cannot be empty.")
        return 1

    target = next((p for p in profiles if p.username.lower() == selected_norm), None)
    if target is None:
        err_fn(f"Account not found for username: {(raw_username or '').strip()}")
        return 1

    new_pw = getpass_fn("Enter new password (hidden): ")
    confirm_pw = getpass_fn("Confirm new password (hidden): ")

    try:
        valid_pw = validate_registration_passwords(new_pw, confirm_pw)
    except AuthError as exc:
        err_fn(f"Validation failed: {exc}")
        return 1

    confirm_text = input_fn(
        f"Type 'RESET' to confirm password reset for '{target.username}' ({target.display_name}): "
    )
    if (confirm_text or "").strip() != "RESET":
        out_fn("Password reset cancelled. No changes were made.")
        return 1

    pw_hash, salt_hex, hash_params = hash_password(valid_pw)
    try:
        store.update_user_password(
            target.user_id,
            password_hash=pw_hash,
            password_salt=salt_hex,
            hash_params=hash_params,
        )
        revoked_count = store.revoke_all_persistent_sessions_for_user(
            target.user_id,
            datetime.now(timezone.utc).isoformat(),
        )
    except DatabaseError as exc:
        err_fn(f"Failed to reset password: {exc}")
        return 1

    out_fn(
        f"Password updated for '{target.username}' (revoked {revoked_count} active session(s))."
    )
    return 0


def main() -> int:
    return run_reset_cli()


if __name__ == "__main__":
    raise SystemExit(main())
