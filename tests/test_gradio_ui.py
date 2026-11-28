"""Manual Gradio Blocks UI construction check (run in normal PowerShell).

Kept separate from `tests/test_speech_service.py` because `gr.Blocks()` stalls
inside the network-isolated Antigravity sandbox.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from services.gemini_service import GeminiConversationService  # noqa: E402
from services.speech_service import GeminiSpeechService  # noqa: E402


class _NoopClient:
    models = None


def _dummy_settings() -> Settings:
    return Settings(
        gemini_api_key="dummy-test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-3.1-flash-lite",
        gemini_tts_model="",
    )


class TestGradioUIBuild(unittest.TestCase):
    def test_gradio_blocks_ui_builds_without_launching_server(self) -> None:
        settings = _dummy_settings()
        demo = speakmate_app.build_app(
            service=GeminiConversationService(settings=settings, client=_NoopClient()),
            speech_service=GeminiSpeechService(settings=settings, client=_NoopClient()),
        )
        self.assertEqual(demo.title, "SpeakMate AI")
        self.assertEqual(demo.delete_cache, (300, 600))


if __name__ == "__main__":
    unittest.main(verbosity=2)
