"""Lightweight RMS-based local acoustic and pause analysis using NumPy.

Note: These measurements are approximate energy-based estimates computed locally
with zero API calls. They are not scientifically validated clinical or
phonetic fluency assessments.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field

import numpy as np

DEFAULT_FRAME_DURATION_MS = 25.0  # Within 20-30 ms target window.
DEFAULT_MIN_PAUSE_SECONDS = 0.4   # Minimum internal silence run counted as a pause.
MIN_SILENCE_RMS_FLOOR = 0.003     # Approx -50 dBFS floor for very quiet recordings.
CLIPPING_AMPLITUDE_THRESHOLD = 0.99
CLIPPING_MIN_RATIO = 0.005        # 0.5% clipped samples triggers a clipping warning.
CLIPPING_MIN_SAMPLE_COUNT = 10
LOW_VOLUME_PEAK_THRESHOLD = 0.03

ACOUSTIC_APPROXIMATION_DISCLAIMER = (
    "Acoustic measurements are approximate RMS-based estimates (25 ms frames, pauses "
    "of at least 0.4 s), and pronunciation feedback is qualitative AI guidance—not a "
    "scientific fluency score or accent judgment."
)


@dataclass(frozen=True)
class AcousticAnalysisResult:
    """Approximate local acoustic measurements computed from raw audio."""

    available: bool
    recording_duration_seconds: float | None = None
    active_speech_duration_seconds: float = 0.0
    silence_duration_seconds: float = 0.0
    internal_pause_count: int = 0
    total_internal_pause_duration_seconds: float = 0.0
    average_internal_pause_duration_seconds: float = 0.0
    longest_internal_pause_duration_seconds: float = 0.0
    speech_activity_ratio: float | None = None
    speech_to_silence_ratio: float | None = None
    peak_amplitude: float = 0.0
    clipping_detected: bool = False
    clipped_sample_ratio: float = 0.0
    quality_warnings: list[str] = field(default_factory=list)
    unavailability_reason: str = ""


def _decode_wav_pcm_to_float(wav_bytes: bytes) -> tuple[int, np.ndarray]:
    """Decode WAV bytes into (sample_rate, float_array_in_-1_to_1)."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            n_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            n_frames = wav_file.getnframes()
            if sample_rate <= 0 or n_channels <= 0 or n_frames <= 0:
                raise ValueError("Empty WAV stream")
            raw_frames = wav_file.readframes(n_frames)
    except (wave.Error, EOFError, ValueError) as exc:
        raise ValueError("Invalid or empty WAV audio data.") from exc

    if sample_width == 1:
        int_samples = np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32)
        normalized = (int_samples - 128.0) / 128.0
    elif sample_width == 2:
        int_samples = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32)
        normalized = int_samples / 32768.0
    elif sample_width == 3:
        raw_u8 = np.frombuffer(raw_frames, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        normalized = signed.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        int_samples = np.frombuffer(raw_frames, dtype=np.int32).astype(np.float32)
        normalized = int_samples / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes.")

    usable = (normalized.size // n_channels) * n_channels
    if usable <= 0:
        raise ValueError("No usable PCM frames in WAV audio.")
    normalized = normalized[:usable]
    if n_channels > 1:
        normalized = normalized.reshape(-1, n_channels)
    return sample_rate, normalized


def _normalize_array_samples(audio_array: np.ndarray) -> np.ndarray:
    """Normalize arbitrary numeric audio array to float32 in [-1.0, 1.0]."""
    arr = np.asarray(audio_array)
    if arr.size == 0:
        raise ValueError("Empty audio array.")
    if arr.ndim > 2:
        raise ValueError("Audio array has more than 2 dimensions.")

    if np.issubdtype(arr.dtype, np.floating):
        return np.clip(arr.astype(np.float32), -1.0, 1.0)
    if arr.dtype == np.uint8:
        return (arr.astype(np.float32) - 128.0) / 128.0
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        return np.clip(arr.astype(np.float32) / scale, -1.0, 1.0)
    raise ValueError(f"Unsupported audio array dtype: {arr.dtype}")


def analyze_pcm_samples(
    sample_rate: int,
    samples: np.ndarray,
    *,
    frame_duration_ms: float = DEFAULT_FRAME_DURATION_MS,
    min_pause_seconds: float = DEFAULT_MIN_PAUSE_SECONDS,
    silence_rms_threshold: float | None = None,
) -> AcousticAnalysisResult:
    """Compute approximate RMS speech/silence/pause metrics on normalized samples."""
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        return AcousticAnalysisResult(
            available=False,
            unavailability_reason="Acoustic analysis unavailable: invalid sample rate.",
        )

    if frame_duration_ms <= 0 or min_pause_seconds <= 0:
        return AcousticAnalysisResult(
            available=False,
            unavailability_reason="Acoustic analysis unavailable: invalid frame or pause configuration.",
        )

    try:
        norm = _normalize_array_samples(samples)
    except ValueError as exc:
        return AcousticAnalysisResult(
            available=False,
            unavailability_reason=f"Acoustic analysis unavailable: {exc}",
        )

    # Measure clipping and peak across all channels before mono downmix.
    abs_all = np.abs(norm)
    peak_amplitude = float(np.max(abs_all))
    clipped_count = int(np.sum(abs_all >= CLIPPING_AMPLITUDE_THRESHOLD))
    clipped_ratio = float(clipped_count / abs_all.size)
    clipping_detected = bool(
        clipped_count >= CLIPPING_MIN_SAMPLE_COUNT and clipped_ratio >= CLIPPING_MIN_RATIO
    )

    mono = norm.mean(axis=1) if norm.ndim == 2 else norm.reshape(-1)
    n_samples = int(mono.shape[0])
    total_duration = n_samples / float(sample_rate)
    if n_samples == 0 or total_duration <= 0:
        return AcousticAnalysisResult(
            available=False,
            unavailability_reason="Acoustic analysis unavailable: empty audio recording.",
        )

    frame_len = max(1, int(round(sample_rate * (frame_duration_ms / 1000.0))))
    rms_values: list[float] = []
    frame_durations: list[float] = []

    for start in range(0, n_samples, frame_len):
        chunk = mono[start : start + frame_len]
        if chunk.size == 0:
            continue
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
        rms_values.append(rms)
        frame_durations.append(chunk.size / float(sample_rate))

    rms_arr = np.asarray(rms_values, dtype=np.float64)
    dur_arr = np.asarray(frame_durations, dtype=np.float64)
    max_rms = float(np.max(rms_arr)) if rms_arr.size else 0.0

    warnings: list[str] = []
    if clipping_detected:
        warnings.append(
            "Audio clipping detected; lowering microphone gain or speaking slightly "
            "farther from the mic may improve clarity."
        )
    if 0.0 < peak_amplitude < LOW_VOLUME_PEAK_THRESHOLD:
        warnings.append(
            "Very low microphone volume detected; speaking closer to the microphone "
            "may improve transcription and clarity."
        )
    if total_duration < 1.0:
        warnings.append(
            "Short recording (< 1.0 s); pause and fluency estimates may be limited."
        )

    # All-digital-silence or negligible energy recording.
    if max_rms < MIN_SILENCE_RMS_FLOOR:
        warnings.append("No active speech energy detected in the recording.")
        return AcousticAnalysisResult(
            available=True,
            recording_duration_seconds=round(total_duration, 2),
            active_speech_duration_seconds=0.0,
            silence_duration_seconds=round(total_duration, 2),
            internal_pause_count=0,
            total_internal_pause_duration_seconds=0.0,
            average_internal_pause_duration_seconds=0.0,
            longest_internal_pause_duration_seconds=0.0,
            speech_activity_ratio=0.0,
            speech_to_silence_ratio=0.0,
            peak_amplitude=round(peak_amplitude, 4),
            clipping_detected=clipping_detected,
            clipped_sample_ratio=round(clipped_ratio, 4),
            quality_warnings=warnings,
        )

    if silence_rms_threshold is not None and silence_rms_threshold > 0:
        threshold = float(silence_rms_threshold)
    else:
        noise_floor = float(np.percentile(rms_arr, 15))
        speech_ref = float(np.percentile(rms_arr, 90))
        threshold = max(
            MIN_SILENCE_RMS_FLOOR,
            min(speech_ref * 0.25, max(MIN_SILENCE_RMS_FLOOR, noise_floor * 2.5)),
        )

    is_active = rms_arr >= threshold
    active_indices = np.flatnonzero(is_active)

    if active_indices.size == 0:
        active_duration = 0.0
        silence_duration = total_duration
        pause_durations: list[float] = []
    else:
        active_duration = float(np.sum(dur_arr[is_active]))
        silence_duration = max(0.0, total_duration - active_duration)

        first_active = int(active_indices[0])
        last_active = int(active_indices[-1])

        # Inspect silence runs strictly between first_active and last_active so
        # leading and trailing silence are excluded from internal pauses.
        pause_durations = []
        current_silence_dur = 0.0
        for idx in range(first_active, last_active + 1):
            if not is_active[idx]:
                current_silence_dur += float(dur_arr[idx])
            else:
                if current_silence_dur >= min_pause_seconds:
                    pause_durations.append(current_silence_dur)
                current_silence_dur = 0.0

    internal_pause_count = len(pause_durations)
    total_pause_dur = sum(pause_durations)
    avg_pause_dur = (
        total_pause_dur / internal_pause_count if internal_pause_count > 0 else 0.0
    )
    longest_pause_dur = max(pause_durations) if pause_durations else 0.0

    speech_activity_ratio = active_duration / total_duration if total_duration > 0 else None
    speech_to_silence_ratio = (
        active_duration / silence_duration if silence_duration > 0.005 else None
    )

    if total_duration >= 1.0 and speech_activity_ratio is not None and speech_activity_ratio < 0.15:
        warnings.append("Very little active speech detected relative to recording length.")

    return AcousticAnalysisResult(
        available=True,
        recording_duration_seconds=round(total_duration, 2),
        active_speech_duration_seconds=round(active_duration, 2),
        silence_duration_seconds=round(silence_duration, 2),
        internal_pause_count=internal_pause_count,
        total_internal_pause_duration_seconds=round(total_pause_dur, 2),
        average_internal_pause_duration_seconds=round(avg_pause_dur, 2),
        longest_internal_pause_duration_seconds=round(longest_pause_dur, 2),
        speech_activity_ratio=(
            round(speech_activity_ratio, 3) if speech_activity_ratio is not None else None
        ),
        speech_to_silence_ratio=(
            round(speech_to_silence_ratio, 2)
            if speech_to_silence_ratio is not None
            else None
        ),
        peak_amplitude=round(peak_amplitude, 4),
        clipping_detected=clipping_detected,
        clipped_sample_ratio=round(clipped_ratio, 4),
        quality_warnings=warnings,
    )


def analyze_audio_bytes(
    audio_bytes: bytes,
    mime_type: str,
    *,
    frame_duration_ms: float = DEFAULT_FRAME_DURATION_MS,
    min_pause_seconds: float = DEFAULT_MIN_PAUSE_SECONDS,
) -> AcousticAnalysisResult:
    """Analyze inline audio bytes locally when PCM WAV samples are available."""
    if not audio_bytes:
        return AcousticAnalysisResult(
            available=False,
            unavailability_reason="Acoustic analysis unavailable: empty audio bytes.",
        )

    if mime_type != "audio/wav":
        return AcousticAnalysisResult(
            available=False,
            unavailability_reason=(
                f"Detailed RMS acoustic analysis requires WAV audio (received {mime_type})."
            ),
        )

    try:
        sample_rate, samples = _decode_wav_pcm_to_float(audio_bytes)
    except ValueError as exc:
        return AcousticAnalysisResult(
            available=False,
            unavailability_reason=f"Acoustic analysis unavailable: {exc}",
        )

    return analyze_pcm_samples(
        sample_rate,
        samples,
        frame_duration_ms=frame_duration_ms,
        min_pause_seconds=min_pause_seconds,
    )
