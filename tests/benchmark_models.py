"""Manual latency comparison script for SpeakMate AI (run manually in PowerShell).

Compares up to three Gemini models with one short request each, an explicit
15-second timeout, MINIMAL thinking level, 200 max output tokens, and no retries.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from google import genai
from google.genai import errors, types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ConfigurationError, load_settings  # noqa: E402
from services.gemini_service import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    TUTOR_SYSTEM_INSTRUCTION,
    classify_api_error,
)

MODELS_TO_COMPARE = (
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)
BENCHMARK_TIMEOUT_MS = 15_000
SAMPLE_PROMPT = "Hi, I am practicing spoken English for my college presentation."


def run_manual_latency_benchmark() -> int:
    """Send one short non-retried request per candidate model and print timing."""
    try:
        settings = load_settings(require_api_key=True, require_model=False)
    except ConfigurationError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 1

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            timeout=BENCHMARK_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    print(
        f"Benchmarking {len(MODELS_TO_COMPARE)} models "
        f"(timeout={BENCHMARK_TIMEOUT_MS}ms, attempts=1, thinking_level=MINIMAL, "
        f"max_output_tokens={DEFAULT_MAX_OUTPUT_TOKENS})"
    )
    print("-" * 72)

    config = types.GenerateContentConfig(
        system_instruction=TUTOR_SYSTEM_INSTRUCTION,
        temperature=0.6,
        max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.MINIMAL
        ),
        http_options=types.HttpOptions(
            timeout=BENCHMARK_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    for model_name in MODELS_TO_COMPARE:
        started = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=SAMPLE_PROMPT,
                config=config,
            )
            elapsed = time.perf_counter() - started
            text = (getattr(response, "text", None) or "").strip()
            print(
                f"Model: {model_name:<24} | Status: OK      | "
                f"Duration: {elapsed:6.2f}s | Chars: {len(text)}"
            )
        except errors.APIError as exc:
            elapsed = time.perf_counter() - started
            category, code = classify_api_error(exc)
            print(
                f"Model: {model_name:<24} | Status: FAIL    | "
                f"Duration: {elapsed:6.2f}s | Error: {category} (HTTP {code})"
            )
        except TimeoutError:
            elapsed = time.perf_counter() - started
            print(
                f"Model: {model_name:<24} | Status: TIMEOUT | "
                f"Duration: {elapsed:6.2f}s | Error: client_timeout"
            )
        except Exception as exc:
            elapsed = time.perf_counter() - started
            print(
                f"Model: {model_name:<24} | Status: ERROR   | "
                f"Duration: {elapsed:6.2f}s | Error: {type(exc).__name__}"
            )

    print("-" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_manual_latency_benchmark())
