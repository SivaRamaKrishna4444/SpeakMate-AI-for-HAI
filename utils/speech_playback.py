"""Browser Web Speech API helpers and safe TTS payload builders (Phase 8).

All spoken responses are synthesized client-side via `window.speechSynthesis` and
`SpeechSynthesisUtterance`, requiring zero external TTS services or API calls.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import gradio as gr

DEFAULT_VOICE_CHOICE = "Browser Default (English)"
DEFAULT_SPEECH_RATE = 1.0
MIN_SPEECH_RATE = 0.75
MAX_SPEECH_RATE = 1.25
SPEECH_RATE_STEP = 0.05

DEFAULT_TTS_STATUS_MD = (
    "_AI Voice Ready: uses your browser's Web Speech API (zero extra API calls)._"
)
UNSUPPORTED_TTS_STATUS_MD = (
    "_Browser speech synthesis (`window.speechSynthesis`) is not supported in this "
    "browser. Text conversation and feedback continue working normally._"
)
NO_VOICES_TTS_STATUS_MD = (
    "_No English browser voices were reported yet. Using browser default fallback; "
    "click Refresh Voices if voices finish loading asynchronously._"
)


def clamp_speech_rate(rate: Any) -> float:
    """Clamp speaking speed safely into [0.75, 1.25], defaulting to 1.0."""
    try:
        numeric = float(rate)
    except (TypeError, ValueError):
        return DEFAULT_SPEECH_RATE
    if numeric != numeric:  # NaN check
        return DEFAULT_SPEECH_RATE
    clamped = max(MIN_SPEECH_RATE, min(MAX_SPEECH_RATE, numeric))
    return round(clamped, 2)


def build_tts_payload(
    text: str | None,
    *,
    should_play: bool,
    epoch: int,
    request_id: str | None = None,
    mode: str = "",
) -> str:
    """Serialize a plain-text AI conversational reply payload safely as JSON."""
    cleaned_text = (text or "").strip()
    can_play = bool(should_play and cleaned_text)
    rid = (
        (request_id or uuid.uuid4().hex)
        if cleaned_text
        else ""
    )
    payload = {
        "request_id": rid,
        "epoch": int(epoch),
        "text": cleaned_text,
        "should_play": can_play,
        "mode": (mode or "").strip(),
    }
    return json.dumps(payload, ensure_ascii=True)


def empty_tts_payload(epoch: int = 0) -> str:
    """Return a non-playing empty TTS payload for reset, errors, or mode switches."""
    return build_tts_payload("", should_play=False, epoch=epoch, request_id="", mode="")


def parse_tts_payload(payload_json: str | None) -> dict[str, Any]:
    """Parse a serialized TTS payload safely, returning safe defaults on invalid data."""
    if not payload_json or not isinstance(payload_json, str):
        return {"request_id": "", "epoch": 0, "text": "", "should_play": False, "mode": ""}
    try:
        data = json.loads(payload_json)
    except (ValueError, TypeError):
        return {"request_id": "", "epoch": 0, "text": "", "should_play": False, "mode": ""}
    if not isinstance(data, dict):
        return {"request_id": "", "epoch": 0, "text": "", "should_play": False, "mode": ""}
    return {
        "request_id": str(data.get("request_id") or ""),
        "epoch": int(data.get("epoch") or 0),
        "text": str(data.get("text") or "").strip(),
        "should_play": bool(data.get("should_play")),
        "mode": str(data.get("mode") or "").strip(),
    }


def parse_english_voices_payload(voices_json: str | None) -> tuple[list[str], bool]:
    """Extract sorted, deduplicated English voice labels from browser payload JSON.

    Returns (voice_choices_including_default, speech_supported).
    """
    choices: list[str] = [DEFAULT_VOICE_CHOICE]
    seen: set[str] = {DEFAULT_VOICE_CHOICE}

    if not voices_json or not isinstance(voices_json, str):
        return choices, True

    try:
        raw = json.loads(voices_json)
    except (ValueError, TypeError):
        return choices, True

    supported = True
    items: list[Any] = []
    if isinstance(raw, dict):
        supported = bool(raw.get("supported", True))
        raw_voices = raw.get("voices")
        if isinstance(raw_voices, list):
            items = raw_voices
    elif isinstance(raw, list):
        items = raw

    for item in items:
        label = ""
        if isinstance(item, dict):
            lang = str(item.get("lang") or "").strip()
            name = str(item.get("name") or "").strip()
            if lang and not lang.lower().startswith("en"):
                continue
            raw_label = str(item.get("label") or "").strip()
            if raw_label:
                label = raw_label
            elif name and lang:
                label = f"{name} ({lang})"
            elif name:
                label = name
        elif isinstance(item, str):
            label = item.strip()

        if label and label not in seen:
            seen.add(label)
            choices.append(label)

    return choices, supported


def resolve_voice_dropdown_update(
    voices_json: str | None,
    current_voice: str | None = DEFAULT_VOICE_CHOICE,
) -> tuple[dict[str, Any], str]:
    """Build Gradio Dropdown update and status message from browser voice payload."""
    choices, supported = parse_english_voices_payload(voices_json)
    cleaned_current = (current_voice or "").strip()
    selected = (
        cleaned_current if cleaned_current in choices else DEFAULT_VOICE_CHOICE
    )
    dropdown_upd = gr.update(choices=choices, value=selected)

    if not supported:
        return dropdown_upd, UNSUPPORTED_TTS_STATUS_MD
    if len(choices) <= 1:
        return dropdown_upd, NO_VOICES_TTS_STATUS_MD
    return dropdown_upd, (
        f"_Loaded {len(choices) - 1} English browser voice(s). Selected: {selected}._"
    )


# Client-side Web Speech API controller (no unsafe string interpolation; all payloads
# enter via Gradio function parameters and JSON.parse, and status uses textContent).
INIT_AND_COLLECT_VOICES_JS = """
(prevVoicesJson, currentVoice) => {
  if (!window.speakmateTTS) {
    const controller = {
      activeToken: 0,
      lastAutoPlayedId: "",
      lastClearedEpoch: 0,
      lastVoicesSignature: "",
      lastStatusText: "AI Voice Ready: uses your browser's Web Speech API.",
      voicesListenerBound: false,

      isSupported() {
        return (
          typeof window !== "undefined" &&
          "speechSynthesis" in window &&
          typeof window.SpeechSynthesisUtterance !== "undefined"
        );
      },

      setStatus(message) {
        if (message) {
          this.lastStatusText = message;
        }
        const container = document.getElementById("speakmate-tts-status");
        if (!container) return;
        const target = container.querySelector(".prose, p") || container;
        target.textContent = message;
      },

      getEnglishVoices() {
        if (!this.isSupported()) return [];
        const all = window.speechSynthesis.getVoices() || [];
        return all
          .filter((v) => v && v.lang && String(v.lang).toLowerCase().startsWith("en"))
          .map((v) => ({
            name: String(v.name || ""),
            lang: String(v.lang || ""),
            label: `${String(v.name || "Voice")} (${String(v.lang || "en")})`,
          }));
      },

      getVoicesPayloadJson() {
        const supported = this.isSupported();
        const voices = supported ? this.getEnglishVoices() : [];
        return JSON.stringify({ supported, voices });
      },

      bindVoicesChanged() {
        if (!this.isSupported() || this.voicesListenerBound) return;
        this.voicesListenerBound = true;
        const refreshIfChanged = () => {
          const payload = this.getVoicesPayloadJson();
          if (payload !== this.lastVoicesSignature) {
            this.lastVoicesSignature = payload;
            const btn = document.getElementById("speakmate-refresh-voices-btn");
            if (btn) btn.click();
          }
        };
        if (typeof window.speechSynthesis.addEventListener === "function") {
          window.speechSynthesis.addEventListener("voiceschanged", refreshIfChanged);
        } else {
          window.speechSynthesis.onvoiceschanged = refreshIfChanged;
        }
      },

      pickVoice(selectedLabel) {
        if (!this.isSupported()) return null;
        const voices = window.speechSynthesis.getVoices() || [];
        const englishVoices = voices.filter(
          (v) => v && v.lang && String(v.lang).toLowerCase().startsWith("en")
        );
        if (selectedLabel && selectedLabel !== "Browser Default (English)") {
          const exact = englishVoices.find(
            (v) => `${v.name} (${v.lang})` === selectedLabel || v.name === selectedLabel
          );
          if (exact) return exact;
        }
        return englishVoices.find((v) => v.default) || englishVoices[0] || null;
      },

      stop(statusText) {
        this.activeToken += 1;
        if (this.isSupported()) {
          try {
            window.speechSynthesis.cancel();
          } catch (e) {}
        }
        if (statusText) {
          this.setStatus(statusText);
        }
        return statusText || "";
      },

      cancelForResetOrSwitch(payloadJson, statusText) {
        try {
          const data = JSON.parse(payloadJson || "{}");
          const ep = Number(data.epoch || 0);
          if (ep > this.lastClearedEpoch) {
            this.lastClearedEpoch = ep;
          }
        } catch (e) {}
        this.lastAutoPlayedId = "";
        return this.stop(statusText);
      },

      speakPayload(payloadJson, autoSpeak, selectedVoice, speedRate, isReplay) {
        let payload = null;
        try {
          payload = JSON.parse(payloadJson || "{}");
        } catch (e) {
          payload = null;
        }
        const text = payload && payload.text ? String(payload.text).trim() : "";
        if (!text) {
          if (isReplay) {
            const msg = "No AI response is available to replay yet.";
            this.setStatus(msg);
            return msg;
          }
          return "";
        }

        const epoch = Number((payload && payload.epoch) || 0);
        if (epoch < this.lastClearedEpoch) {
          return "";
        }

        if (!isReplay) {
          if (!payload.should_play) {
            return "";
          }
          if (!autoSpeak) {
            const msg = "Auto Speak is off. Click Replay Latest Response to listen.";
            this.setStatus(msg);
            return msg;
          }
          if (payload.request_id && payload.request_id === this.lastAutoPlayedId) {
            return "";
          }
          this.lastAutoPlayedId = payload.request_id || "";
        }

        if (!this.isSupported()) {
          const msg = "Browser speech synthesis is unavailable in this browser.";
          this.setStatus(msg);
          return msg;
        }

        const token = ++this.activeToken;
        try {
          window.speechSynthesis.cancel();
        } catch (e) {}

        const utterance = new window.SpeechSynthesisUtterance(text);
        const numericRate = Number(speedRate);
        utterance.rate = Number.isFinite(numericRate)
          ? Math.max(0.75, Math.min(1.25, numericRate))
          : 1.0;

        const chosenVoice = this.pickVoice(selectedVoice);
        if (chosenVoice) {
          utterance.voice = chosenVoice;
          utterance.lang = chosenVoice.lang || "en-US";
        } else {
          utterance.lang = "en-US";
        }

        utterance.onstart = () => {
          if (token !== this.activeToken) return;
          this.setStatus("Speaking AI response...");
        };
        utterance.onend = () => {
          if (token !== this.activeToken) return;
          this.setStatus("AI voice playback finished.");
        };
        utterance.onerror = (event) => {
          if (token !== this.activeToken) return;
          const errCode = event && event.error ? String(event.error) : "";
          if (errCode === "not-allowed") {
            this.setStatus(
              "Automatic playback was blocked by your browser. Click Replay Latest Response to listen."
            );
          } else if (errCode === "canceled" || errCode === "interrupted") {
            this.setStatus("AI voice playback stopped.");
          } else {
            this.setStatus(
              "Voice playback encountered a browser error. You can continue reading or click Replay Latest Response."
            );
          }
        };

        try {
          window.speechSynthesis.speak(utterance);
          return "Speaking AI response...";
        } catch (e) {
          const msg =
            "Automatic playback could not start. Click Replay Latest Response to listen.";
          this.setStatus(msg);
          return msg;
        }
      },
    };
    window.speakmateTTS = controller;
  }

  window.speakmateTTS.bindVoicesChanged();
  const payload = window.speakmateTTS.getVoicesPayloadJson();
  window.speakmateTTS.lastVoicesSignature = payload;
  return [payload, currentVoice];
}
"""

COLLECT_VOICES_JS = """
(prevVoicesJson, currentVoice) => {
  if (!window.speakmateTTS) {
    return [JSON.stringify({ supported: false, voices: [] }), currentVoice];
  }
  const payload = window.speakmateTTS.getVoicesPayloadJson();
  window.speakmateTTS.lastVoicesSignature = payload;
  return [payload, currentVoice];
}
"""

AUTO_SPEAK_JS = """
(payloadJson, autoSpeak, selectedVoice, speedRate) => {
  if (!window.speakmateTTS) return "";
  return window.speakmateTTS.speakPayload(
    payloadJson,
    Boolean(autoSpeak),
    selectedVoice,
    speedRate,
    false
  );
}
"""

REPLAY_LATEST_JS = """
(payloadJson, selectedVoice, speedRate) => {
  if (!window.speakmateTTS) {
    return "Browser speech synthesis is unavailable in this browser.";
  }
  return window.speakmateTTS.speakPayload(
    payloadJson,
    true,
    selectedVoice,
    speedRate,
    true
  );
}
"""

STOP_SPEAKING_JS = """
() => {
  if (!window.speakmateTTS) return "AI voice playback stopped.";
  return window.speakmateTTS.stop("AI voice playback stopped.");
}
"""

STOP_FOR_RECORDING_JS = """
() => {
  if (!window.speakmateTTS) return "";
  return window.speakmateTTS.stop("AI voice stopped for microphone recording.");
}
"""

CANCEL_ON_RESET_JS = """
(payloadJson) => {
  if (!window.speakmateTTS) return "AI voice playback reset.";
  let data = {};
  try {
    data = JSON.parse(payloadJson || "{}");
  } catch (e) {}
  if (data && !data.text && !data.should_play) {
    return window.speakmateTTS.cancelForResetOrSwitch(
      payloadJson,
      "AI voice playback reset."
    );
  }
  return window.speakmateTTS.lastStatusText || "";
}
"""
