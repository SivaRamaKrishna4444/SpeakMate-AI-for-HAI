"""Mocked unit tests for SpeakMate AI microphone speech transcription and workflow.

Note: Gradio `gr.Blocks()` construction is separated into `tests/test_gradio_ui.py`
because `gr.Blocks()` stalls in the network-isolated Antigravity sandbox.
"""

from __future__ import annotations

import io
import logging
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import httpx2
import numpy as np
from google.genai import errors, types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from services.gemini_service import GeminiConversationService  # noqa: E402
from services.speech_service import (  # noqa: E402
    AUDIO_PER_ATTEMPT_TIMEOUT_MS,
    TRANSCRIPTION_MAX_OUTPUT_TOKENS,
    UNINTELLIGIBLE_TOKEN,
    GeminiSpeechService,
    SpeechServiceError,
    prepare_audio_input,
)


class _FakeModels:
    def __init__(self, responses=None, side_effects=None, delay_s: float = 0.0) -> None:
        self.responses = list(responses or [])
        self.side_effects = list(side_effects or [])
        self.delay_s = delay_s
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.side_effects:
            outcome = self.side_effects.pop(0)
            if callable(outcome):
                outcome = outcome()
            if isinstance(outcome, BaseException):
                raise outcome
            return SimpleNamespace(text=outcome)
        text = self.responses.pop(0) if self.responses else "Hello I am practicing English."
        return SimpleNamespace(text=text)


class _FakeClient:
    def __init__(self, models) -> None:
        self.models = models


def _dummy_settings(
    primary: str = "gemini-3.5-flash-lite",
    fallback: str = "gemini-3.1-flash-lite",
) -> Settings:
    return Settings(
        gemini_api_key="dummy-test-key",
        gemini_model=primary,
        gemini_fallback_model=fallback,
        gemini_tts_model="",
    )


def _write_wav(
    path: Path,
    *,
    duration_s: float = 1.0,
    sample_rate: int = 16000,
    amplitude: int = 1200,
) -> Path:
    n_samples = int(sample_rate * duration_s)
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    pcm = (np.sin(2.0 * np.pi * 440.0 * t) * amplitude).astype(np.int16)
    with wave.open(str(path), "wb") as wav_out:
        wav_out.setnchannels(1)
        wav_out.setsampwidth(2)
        wav_out.setframerate(sample_rate)
        wav_out.writeframes(pcm.tobytes())
    return path


class TestSpeechService(unittest.TestCase):
    def test_missing_recording_rejected_without_api_call(self) -> None:
        fake_models = _FakeModels()
        speech = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        for missing_val in (None, "", "   "):
            with self.assertRaises(SpeechServiceError) as ctx:
                speech.transcribe_audio(missing_val)
            self.assertIn("no recording", str(ctx.exception).lower())
        self.assertEqual(len(fake_models.calls), 0)

    def test_empty_or_invalid_audio_rejected_without_api_call(self) -> None:
        fake_models = _FakeModels()
        speech = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            empty_file = tmp_dir / "empty.wav"
            empty_file.write_bytes(b"")
            with self.assertRaises(SpeechServiceError):
                speech.transcribe_audio(str(empty_file))

            corrupt_wav = tmp_dir / "bad.wav"
            corrupt_wav.write_bytes(b"not-a-valid-wav-header")
            with self.assertRaises(SpeechServiceError):
                speech.transcribe_audio(str(corrupt_wav))

            silent_wav = _write_wav(tmp_dir / "silent.wav", duration_s=1.0, amplitude=0)
            with self.assertRaises(SpeechServiceError):
                speech.transcribe_audio(str(silent_wav))

            too_long_wav = _write_wav(tmp_dir / "long.wav", duration_s=61.0, amplitude=500)
            with self.assertRaises(SpeechServiceError) as ctx:
                speech.transcribe_audio(str(too_long_wav))
            self.assertIn("60", str(ctx.exception))

            bad_ext = tmp_dir / "notes.txt"
            bad_ext.write_text("hello", encoding="utf-8")
            with self.assertRaises(SpeechServiceError):
                speech.transcribe_audio(str(bad_ext))

        self.assertEqual(len(fake_models.calls), 0)

    def test_successful_audio_transcription_and_safe_diagnostic_logs(self) -> None:
        verbatim = "Um, yesterday I goed to the, uh, library for study."
        fake_models = _FakeModels(responses=[verbatim])
        speech = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = _write_wav(Path(tmp) / "sample.wav", duration_s=1.5)
            with self.assertLogs("speakmate.gemini", level=logging.INFO) as captured:
                result = speech.transcribe_audio(str(wav_path))

        self.assertEqual(result.transcript, verbatim)
        self.assertAlmostEqual(result.duration_seconds or 0.0, 1.5, places=2)
        self.assertEqual(result.model_used, "gemini-3.5-flash-lite")
        self.assertEqual(result.mime_type, "audio/wav")

        joined_logs = "\n".join(captured.output)
        self.assertIn("speech_transcription_started", joined_logs)
        self.assertIn("speech_audio_preparation_completed", joined_logs)
        self.assertIn("speech_model_request_started", joined_logs)
        self.assertIn("speech_model_response_received", joined_logs)
        self.assertIn("status=success", joined_logs)
        self.assertNotIn(verbatim, joined_logs)
        self.assertNotIn("dummy-test-key", joined_logs)

        call = fake_models.calls[0]
        self.assertEqual(call["config"].max_output_tokens, TRANSCRIPTION_MAX_OUTPUT_TOKENS)
        self.assertEqual(call["config"].temperature, 0.0)
        self.assertEqual(
            call["config"].thinking_config.thinking_level,
            types.ThinkingLevel.MINIMAL,
        )
        self.assertEqual(call["config"].http_options.timeout, AUDIO_PER_ATTEMPT_TIMEOUT_MS)
        self.assertEqual(call["config"].http_options.retry_options.attempts, 1)

    def test_empty_or_unintelligible_transcription_raises_error(self) -> None:
        for raw_text in ("   ", UNINTELLIGIBLE_TOKEN):
            fake_models = _FakeModels(responses=[raw_text])
            speech = GeminiSpeechService(
                settings=_dummy_settings(),
                client=_FakeClient(fake_models),
            )
            with tempfile.TemporaryDirectory() as tmp:
                wav_path = _write_wav(Path(tmp) / "sample.wav", duration_s=1.0)
                with self.assertRaises(SpeechServiceError) as ctx:
                    speech.transcribe_audio(str(wav_path))
                self.assertIn("no clear english speech", str(ctx.exception).lower())

    def test_audio_mime_handling_for_wav_mp3_and_numpy_tuple(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wav_path = _write_wav(tmp_dir / "clip.wav", duration_s=1.0)
            prepared_wav = prepare_audio_input(str(wav_path))
            self.assertEqual(prepared_wav.mime_type, "audio/wav")
            self.assertAlmostEqual(prepared_wav.duration_seconds or 0.0, 1.0, places=2)

            mp3_path = tmp_dir / "clip.mp3"
            mp3_path.write_bytes(b"ID3dummy-mp3-bytes")
            prepared_mp3 = prepare_audio_input(str(mp3_path))
            self.assertEqual(prepared_mp3.mime_type, "audio/mp3")
            self.assertIsNone(prepared_mp3.duration_seconds)

            sample_rate = 16000
            pcm = (
                np.sin(2.0 * np.pi * 440.0 * np.arange(sample_rate) / sample_rate) * 1000
            ).astype(np.int16)
            prepared_tuple = prepare_audio_input((sample_rate, pcm))
            self.assertEqual(prepared_tuple.mime_type, "audio/wav")
            self.assertAlmostEqual(prepared_tuple.duration_seconds or 0.0, 1.0, places=2)
            with wave.open(io.BytesIO(prepared_tuple.data), "rb") as w:
                self.assertEqual(w.getframerate(), sample_rate)

    def test_gemini_api_error_handling_no_retry_on_auth_or_quota(self) -> None:
        for code, expected_fragment in (
            (401, "authentication failed"),
            (429, "http 429"),
        ):
            err = errors.APIError(code, {"error": {"message": "blocked"}}, None)
            fake_models = _FakeModels(side_effects=[err, "Should not run"])
            speech = GeminiSpeechService(
                settings=_dummy_settings(),
                client=_FakeClient(fake_models),
            )
            with tempfile.TemporaryDirectory() as tmp:
                wav_path = _write_wav(Path(tmp) / "sample.wav", duration_s=1.0)
                with self.assertRaises(SpeechServiceError) as ctx:
                    speech.transcribe_audio(str(wav_path))
            self.assertIn(expected_fragment, str(ctx.exception).lower())
            self.assertEqual(len(fake_models.calls), 1)

    def test_httpx2_read_timeout_triggers_fallback_and_wall_clock_deadline_enforced(self) -> None:
        # 1) httpx2.ReadTimeout must trigger fallback (even though not a TimeoutError subclass).
        fake_models = _FakeModels(
            side_effects=[
                httpx2.ReadTimeout("socket read timed out"),
                "Recovered on fallback model.",
            ]
        )
        speech = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = _write_wav(Path(tmp) / "sample.wav", duration_s=1.0)
            result = speech.transcribe_audio(str(wav_path))
        self.assertEqual(result.transcript, "Recovered on fallback model.")
        self.assertEqual(result.model_used, "gemini-3.1-flash-lite")

        # 2) Slow blocked socket call is cut short by hard wall-clock deadline.
        def slow_hang():
            time.sleep(0.35)
            return "Too late"

        slow_models = _FakeModels(side_effects=[slow_hang, slow_hang])
        bounded_speech = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(slow_models),
            timeout_ms=80,
            overall_deadline_s=0.12,
        )
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = _write_wav(Path(tmp) / "sample.wav", duration_s=1.0)
            with self.assertRaises(SpeechServiceError):
                bounded_speech.transcribe_audio(str(wav_path))
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 0.30)
        # Allow the sleeping mock worker in test to finish cleanly before exit.
        time.sleep(0.30)

    def test_consecutive_transcriptions_and_timeout_recovery(self) -> None:
        fake_models = _FakeModels(
            side_effects=[
                "First recording transcript.",
                httpx2.ReadTimeout("transient stall on second recording"),
                httpx2.ReadTimeout("fallback also stalled"),
                "Third recording succeeded after recovery.",
            ]
        )
        speech = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = _write_wav(Path(tmp) / "sample.wav", duration_s=1.0)
            first = speech.transcribe_audio(str(wav_path))
            self.assertEqual(first.transcript, "First recording transcript.")

            with self.assertRaises(SpeechServiceError):
                speech.transcribe_audio(str(wav_path))

            third = speech.transcribe_audio(str(wav_path))
            self.assertEqual(third.transcript, "Third recording succeeded after recovery.")

    def test_fallback_runs_once_on_503_or_504(self) -> None:
        for code in (503, 504):
            err = errors.APIError(code, {"error": {"message": "busy"}}, None)
            fake_models = _FakeModels(
                side_effects=[err, "Uh, I want to improve my English fluency."]
            )
            speech = GeminiSpeechService(
                settings=_dummy_settings(),
                client=_FakeClient(fake_models),
            )
            with tempfile.TemporaryDirectory() as tmp:
                wav_path = _write_wav(Path(tmp) / "sample.wav", duration_s=1.0)
                result = speech.transcribe_audio(str(wav_path))

            self.assertEqual(result.transcript, "Uh, I want to improve my English fluency.")
            self.assertEqual(result.model_used, "gemini-3.1-flash-lite")
            self.assertEqual(
                [c["model"] for c in fake_models.calls],
                ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
            )


class TestSpeechInteractionWorkflow(unittest.TestCase):
    def test_two_consecutive_ui_transcription_requests(self) -> None:
        speech_models = _FakeModels(
            responses=["First spoken sentence.", "Second spoken sentence."]
        )
        speech_svc = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(speech_models),
        )
        sid = speakmate_app._new_session_id()

        with tempfile.TemporaryDirectory() as tmp:
            wav1 = _write_wav(Path(tmp) / "clip1.wav", duration_s=1.0)
            wav2 = _write_wav(Path(tmp) / "clip2.wav", duration_s=1.2)

            for wav, expected in ((wav1, "First spoken sentence."), (wav2, "Second spoken sentence.")):
                busy, epoch, _, _, send_u, trans_u, send_tr_u = speakmate_app.begin_transcription(
                    str(wav), False, sid
                )
                self.assertTrue(busy)
                self.assertFalse(send_u["interactive"])
                self.assertFalse(trans_u["interactive"])
                self.assertFalse(send_tr_u["interactive"])

                (
                    tr_out,
                    meta_out,
                    err_upd,
                    status_upd,
                    in_flight_after,
                    send_r,
                    trans_r,
                    send_tr_r,
                ) = speakmate_app.execute_transcribe_step(
                    str(wav), busy, sid, epoch, speech_service=speech_svc
                )
                self.assertEqual(tr_out, expected)
                self.assertEqual(meta_out["original_transcript"], expected)
                self.assertFalse(err_upd["visible"])
                self.assertFalse(status_upd["visible"])
                self.assertFalse(in_flight_after)
                self.assertTrue(send_r["interactive"])
                self.assertTrue(trans_r["interactive"])
                self.assertTrue(send_tr_r["interactive"])

    def test_ui_state_recovery_after_api_failure(self) -> None:
        err = errors.APIError(503, {"error": {"message": "busy"}}, None)
        speech_svc = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(_FakeModels(side_effects=[err, err])),
        )
        sid = speakmate_app._new_session_id()
        with tempfile.TemporaryDirectory() as tmp:
            wav = _write_wav(Path(tmp) / "clip.wav", duration_s=1.0)
            busy, epoch, _, _, _, _, _ = speakmate_app.begin_transcription(
                str(wav), False, sid
            )
            (
                tr_out,
                meta_out,
                err_upd,
                status_upd,
                in_flight_after,
                send_r,
                trans_r,
                send_tr_r,
            ) = speakmate_app.execute_transcribe_step(
                str(wav), busy, sid, epoch, speech_service=speech_svc
            )

        self.assertEqual(tr_out, "")
        self.assertEqual(meta_out, {})
        self.assertTrue(err_upd["visible"])
        self.assertFalse(status_upd["visible"])
        self.assertFalse(in_flight_after)
        self.assertTrue(send_r["interactive"])
        self.assertTrue(trans_r["interactive"])
        self.assertTrue(send_tr_r["interactive"])

    def test_stale_request_protection_after_reset(self) -> None:
        sid = speakmate_app._new_session_id()
        speech_svc = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(_FakeModels(responses=["Old stale transcript"])),
        )
        conv_svc = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(_FakeModels(responses=["Old stale reply"])),
        )

        with tempfile.TemporaryDirectory() as tmp:
            wav = _write_wav(Path(tmp) / "clip.wav", duration_s=1.0)
            busy, stale_epoch, _, _, _, _, _ = speakmate_app.begin_transcription(
                str(wav), False, sid
            )
            # User clicks Reset Conversation while the request is in flight.
            speakmate_app.reset_conversation(sid)

            # Stale transcription completion must return gr.skip() for all outputs.
            res_tr = speakmate_app.execute_transcribe_step(
                str(wav), busy, sid, stale_epoch, speech_service=speech_svc
            )
            self.assertEqual(res_tr, tuple(gr.skip() for _ in range(8)))

            # Stale chat completion must also return gr.skip() for all outputs.
            res_chat = speakmate_app.execute_text_step(
                "Old message", [], True, sid, stale_epoch, service=conv_svc
            )
            self.assertEqual(res_chat, tuple(gr.skip() for _ in range(9)))

    def test_original_and_edited_transcripts_preserved_and_sent_to_shared_history(self) -> None:
        speech_models = _FakeModels(responses=["Um, I like play cricket on weekends."])
        conv_models = _FakeModels(
            responses=[
                "Great! You can say 'I like playing cricket on weekends.' Who do you usually play with?"
            ]
        )
        speech_svc = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(speech_models),
        )
        conv_svc = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(conv_models),
        )

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = _write_wav(Path(tmp) / "speech.wav", duration_s=1.2)
            transcript, meta, err_upd = speakmate_app.handle_transcribe_audio(
                str(wav_path), speech_service=speech_svc
            )

        self.assertEqual(transcript, "Um, I like play cricket on weekends.")
        self.assertEqual(meta["original_transcript"], "Um, I like play cricket on weekends.")
        self.assertAlmostEqual(meta["duration_seconds"], 1.2, places=2)
        self.assertFalse(err_upd["visible"])

        edited = "I like playing cricket on weekends."
        existing_history = [
            {"role": "user", "content": "Hi, I am Siva."},
            {"role": "assistant", "content": "Hello Siva! What do you do in your free time?"},
        ]
        new_hist, chatbot_val, next_tr, next_audio, next_meta, send_err = (
            speakmate_app.handle_send_transcript(
                edited,
                existing_history,
                meta,
                service=conv_svc,
            )
        )

        self.assertEqual(len(new_hist), 4)
        self.assertEqual(new_hist, chatbot_val)
        self.assertEqual(new_hist[2], {"role": "user", "content": edited})
        self.assertEqual(next_tr, "")
        self.assertIsNone(next_audio)
        self.assertEqual(next_meta["original_transcript"], "Um, I like play cricket on weekends.")
        self.assertEqual(next_meta["edited_transcript"], edited)
        self.assertFalse(send_err["visible"])

    def test_transcript_preserved_on_conversation_error_for_retry(self) -> None:
        err = errors.APIError(503, {"error": {"message": "busy"}}, None)
        conv_models = _FakeModels(side_effects=[err, err])
        conv_svc = GeminiConversationService(
            settings=_dummy_settings(),
            client=_FakeClient(conv_models),
        )
        meta = {"original_transcript": "Hello there", "duration_seconds": 1.0}
        hist = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]

        new_hist, _, next_tr, _, _, send_err = speakmate_app.handle_send_transcript(
            "Hello there edited", hist, meta, service=conv_svc
        )
        self.assertEqual(new_hist, hist)
        self.assertEqual(next_tr, "Hello there edited")
        self.assertTrue(send_err["visible"])

    def test_clear_recording_clears_speech_inputs_but_keeps_history(self) -> None:
        audio_val, tr_val, meta_val, err_upd, status_upd = speakmate_app.clear_recording()
        self.assertIsNone(audio_val)
        self.assertEqual(tr_val, "")
        self.assertEqual(meta_val, {})
        self.assertFalse(err_upd["visible"])
        self.assertFalse(status_upd["visible"])

    def test_reset_clears_speech_and_conversation_and_invalidates_epoch(self) -> None:
        sid = speakmate_app._new_session_id()
        _, epoch_before, _, _, _, _, _ = speakmate_app.begin_transcription(
            "dummy.wav", False, sid
        )
        self.assertEqual(epoch_before, 0)

        (
            hist,
            chatbot_val,
            msg,
            audio,
            tr,
            meta,
            err_upd,
            status_upd,
            in_flight,
            send_btn,
            trans_btn,
            send_tr_btn,
        ) = speakmate_app.reset_conversation(sid)

        self.assertEqual(hist, [])
        self.assertEqual(chatbot_val, [])
        self.assertEqual(msg, "")
        self.assertIsNone(audio)
        self.assertEqual(tr, "")
        self.assertEqual(meta, {})
        self.assertFalse(err_upd["visible"])
        self.assertFalse(status_upd["visible"])
        self.assertFalse(in_flight)
        self.assertTrue(send_btn["interactive"])
        self.assertTrue(trans_btn["interactive"])
        self.assertTrue(send_tr_btn["interactive"])
        self.assertGreater(speakmate_app._get_session_epoch(sid), epoch_before)

    def test_duplicate_submission_prevention_for_transcription_and_chat(self) -> None:
        sid = speakmate_app._new_session_id()
        busy, _, status_upd, _, send_u, trans_u, send_tr_u = (
            speakmate_app.begin_transcription("audio.wav", True, sid)
        )
        self.assertTrue(busy)
        self.assertIn("Transcribing", status_upd["value"])
        self.assertFalse(send_u["interactive"])
        self.assertFalse(trans_u["interactive"])
        self.assertFalse(send_tr_u["interactive"])

        fake_models = _FakeModels()
        speech_svc = GeminiSpeechService(
            settings=_dummy_settings(),
            client=_FakeClient(fake_models),
        )
        tr_out, meta_out, _ = speakmate_app.handle_transcribe_audio(
            "audio.wav", speech_service=speech_svc, is_in_flight=True
        )
        self.assertEqual(tr_out, "")
        self.assertEqual(meta_out, {})
        self.assertEqual(len(fake_models.calls), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
