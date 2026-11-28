"""Gemini API authentication, model discovery, and smoke-test script."""

from __future__ import annotations

import sys
from pathlib import Path

from google import genai
from google.genai import errors, types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ConfigurationError, load_settings  # noqa: E402

EXCLUDED_MODEL_KEYWORDS = (
    "tts",
    "image",
    "imagen",
    "veo",
    "embedding",
    "aqa",
    "bisect",
    "transcribe",
    "live",
    "native-audio",
    "robotics",
    "computer-use",
    "customtools",
    "deep-research",
)

DEPRECATED_MODELS = {
    "gemini-2.5-flash",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
}


def normalize_model_name(raw_name: str) -> str:
    """Strip the `models/` prefix returned by `models.list()`."""
    return raw_name.removeprefix("models/").strip()


def is_general_flash_candidate(model_name: str, supported_actions: list[str]) -> bool:
    """Return True for non-deprecated Gemini Flash models supporting generateContent."""
    lowered = model_name.lower()
    if lowered in DEPRECATED_MODELS:
        return False
    if "gemini" not in lowered or "flash" not in lowered:
        return False
    if "generateContent" not in supported_actions:
        return False
    return not any(keyword in lowered for keyword in EXCLUDED_MODEL_KEYWORDS)


def rank_flash_candidates(candidates: list[str]) -> list[str]:
    """Order discovered Flash candidates from preferred to fallback."""
    stable = [
        c
        for c in candidates
        if not any(tag in c.lower() for tag in ("preview", "exp", "latest"))
    ]
    pool = stable if stable else candidates
    non_lite = sorted((c for c in pool if "lite" not in c.lower()), reverse=True)
    lite = sorted((c for c in pool if "lite" in c.lower()), reverse=True)
    return non_lite + lite


def verify_gemini_connection() -> int:
    """Verify API authentication, list Flash models, and run one small generation."""
    try:
        settings = load_settings(require_api_key=True, require_model=False)
    except ConfigurationError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        return 1

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    print("1. Listing available Gemini models...")
    try:
        models = list(client.models.list())
    except errors.APIError as exc:
        print(f"API ERROR while listing models (code={exc.code}): {exc.message}")
        return 1
    except Exception as exc:
        print(f"UNEXPECTED ERROR while listing models: {exc}")
        return 1

    flash_candidates: list[str] = []
    print("\nAvailable Gemini Flash models supporting generateContent:")
    for model in models:
        name = normalize_model_name(model.name or "")
        actions = list(model.supported_actions or [])
        if "gemini" in name.lower() and "flash" in name.lower() and "generateContent" in actions:
            print(
                f"  - {name} | display={model.display_name!r} | "
                f"in={model.input_token_limit} | out={model.output_token_limit}"
            )
            if is_general_flash_candidate(name, actions):
                flash_candidates.append(name)

    if settings.gemini_model:
        candidate_order = [settings.gemini_model]
    else:
        candidate_order = rank_flash_candidates(flash_candidates)

    if not candidate_order:
        print("\nERROR: No suitable Gemini Flash model found for generateContent.")
        return 1

    print(f"\n2. Candidate Flash models (in priority order): {candidate_order}")
    for candidate in candidate_order:
        print(f"3. Sending one small text generation request to {candidate}...")
        try:
            response = client.models.generate_content(
                model=candidate,
                contents="Reply with one short friendly greeting for an English learner.",
                config=types.GenerateContentConfig(max_output_tokens=128),
            )
        except errors.APIError as exc:
            print(f"API ERROR for {candidate} (code={exc.code}): {exc.message}")
            # Never retry quota or auth errors; only try next model on temporary 503/504 overload.
            if exc.code in (503, 504) and not settings.gemini_model:
                continue
            return 1
        except Exception as exc:
            print(f"UNEXPECTED ERROR for {candidate}: {exc}")
            return 1

        response_text = (response.text or "").strip()
        if not response_text:
            print(f"ERROR: {candidate} returned an empty response.")
            return 1

        print(f"Model used: {candidate}")
        print(f"Model response: {response_text}")
        return 0

    print("ERROR: All candidate Flash models failed to respond.")
    return 1


if __name__ == "__main__":
    raise SystemExit(verify_gemini_connection())
