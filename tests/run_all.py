"""Reproducible project-local regression test runner for SpeakMate AI.

Runs syntax compilation across all project Python files followed by all
mocked unit/integration test suites in deterministic order.

Usage (Windows PowerShell):
    & "C:\\Users\\Siva Rama Krishna\\AppData\\Local\\Programs\\Python\\Python312\\python.exe" tests\\run_all.py
"""

from __future__ import annotations

import py_compile
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_SUITES: tuple[str, ...] = (
    "tests/test_app_and_service.py",
    "tests/test_speech_service.py",
    "tests/test_text_analysis.py",
    "tests/test_feedback_service.py",
    "tests/test_acoustic_and_pronunciation.py",
    "tests/test_practice_modes.py",
    "tests/test_speech_playback.py",
    "tests/test_auth_and_db.py",
    "tests/test_phase9b_persistence_memory_progress.py",
    "tests/test_phase9b1_personal_memory_greetings.py",
    "tests/test_phase9b2_memory_reliability.py",
    "tests/test_phase9b3_hybrid_memory_and_conversation.py",
    "tests/test_phase9b4_natural_conversation.py",
    "tests/test_phase9b5_accuracy_and_greetings.py",
    "tests/test_phase10a_conversation_navigation.py",
    "tests/test_phase10b_appearance_and_layout.py",
    "tests/test_phase10d_api.py",
    "tests/test_phase10e_frontend.py",
    "tests/test_reset_password_cli.py",
)


def compile_project_python() -> int:
    py_files = sorted(
        p
        for p in PROJECT_ROOT.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    )
    for path in py_files:
        py_compile.compile(str(path), doraise=True)
    print(f"PY_COMPILE OK ({len(py_files)} files)")
    return len(py_files)


def main() -> int:
    compile_project_python()
    failures: list[str] = []
    for suite in TEST_SUITES:
        print(f"\n=== SUITE: {suite} ===")
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / suite)],
            cwd=str(PROJECT_ROOT),
        )
        if proc.returncode != 0:
            failures.append(suite)
    print("\n=== SUMMARY ===")
    print(f"Suites run: {len(TEST_SUITES)} | Failed: {len(failures)}")
    if failures:
        print("Failed suites:", ", ".join(failures))
        return 1
    print("ALL SUITES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
