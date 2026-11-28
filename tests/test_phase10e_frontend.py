"""Phase 10E tests: Custom HTML/CSS/JS frontend serving, security contracts, and Gradio fallback."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.responses import FileResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as speakmate_app  # noqa: E402
from config import Settings  # noqa: E402
from data.database import SQLiteUserStore  # noqa: E402
from services.auth_service import AuthService  # noqa: E402
from services.feedback_service import GeminiFeedbackService  # noqa: E402
from services.gemini_service import GeminiConversationService  # noqa: E402
from services.learning_service import LearningService  # noqa: E402
from services.personal_memory_service import PersonalMemoryService  # noqa: E402
from services.speech_service import GeminiSpeechService  # noqa: E402


class TestPhase10EFrontend(unittest.TestCase):
    def test_static_files_exist_and_zero_external_deps(self) -> None:
        static_dir = PROJECT_ROOT / "static"
        required = [
            static_dir / "index.html",
            static_dir / "css" / "tokens.css",
            static_dir / "css" / "app.css",
            static_dir / "js" / "api.js",
            static_dir / "js" / "notifications.js",
            static_dir / "js" / "theme.js",
            static_dir / "js" / "audio.js",
            static_dir / "js" / "tts.js",
            static_dir / "js" / "app.js",
        ]
        for path in required:
            self.assertTrue(path.is_file(), f"Missing frontend asset: {path}")

        html_src = (static_dir / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("http://", html_src.lower())
        self.assertNotIn("https://", html_src.lower())
        self.assertNotIn("/gradio", html_src.lower())
        self.assertNotIn("classic gradio", html_src.lower())
        self.assertIn("Speak confidently.", html_src)
        self.assertIn("<svg", html_src)
        self.assertNotIn("tab-login-btn", html_src)
        self.assertNotIn("tab-register-btn", html_src)
        for dom_id in (
            "auth-view",
            "workspace-view",
            "login-form",
            "register-form",
            "show-register-btn",
            "show-login-btn",
            "guest-btn",
            "workspace-init-error",
            "retry-init-btn",
            "chat-messages",
            "composer-pill",
            "composer-status-row",
            "voice-settings-btn",
            "voice-settings-popover",
            "voice-settings-done-btn",
            "voice-settings-backdrop",
            "sidebar-backdrop",
            "mobile-practice-tabs",
            "mobile-tab-chat",
            "mobile-tab-feedback",
            "rec-waveform",
            "mic-record-btn",
            "mic-stop-btn",
            "rec-timer",
            "message-input",
            "send-text-btn",
            "fb-grammar-card",
            "view-progress",
            "view-memory",
            "view-settings",
            "view-account",
            "account-profile-btn",
            "sidebar-avatar",
            "acct-display-form",
            "acct-username-form",
            "acct-password-form",
            "privacy-dialog",
            "confirm-dialog",
            "rename-dialog",
            "toast-region",
        ):
            self.assertIn(f'id="{dom_id}"', html_src)

        for css_file in (static_dir / "css" / "tokens.css", static_dir / "css" / "app.css"):
            css = css_file.read_text(encoding="utf-8").lower()
            self.assertNotIn("@import", css)
            self.assertNotIn("http://", css)
            self.assertNotIn("https://", css)

        app_css = (static_dir / "css" / "app.css").read_text(encoding="utf-8")
        self.assertIn(".sidebar-top", app_css)
        self.assertIn(".sidebar-scroll", app_css)
        self.assertIn("min-height: 0", app_css)
        self.assertIn(".toast-region", app_css)
        self.assertIn(".composer-pill", app_css)
        self.assertIn(".composer-toolbar", app_css)
        self.assertIn(".composer-spacer", app_css)
        self.assertIn("flex-direction: column", app_css)
        self.assertIn("border-radius: 20px", app_css)
        self.assertIn("border: 0", app_css)
        self.assertIn(".voice-popover", app_css)
        self.assertIn(".mobile-practice-tabs", app_css)
        self.assertIn("100dvh", app_css)
        self.assertIn("env(safe-area-inset-bottom)", app_css)
        self.assertIn(".rec-waveform", app_css)
        self.assertEqual(app_css.count("{"), app_css.count("}"))
        self.assertIn("prefers-reduced-motion: reduce", app_css)
        self.assertIn(".field-error", app_css)
        self.assertIn("@media (max-width: 1080px)", app_css)
        self.assertIn("@media (max-width: 768px)", app_css)

    def test_js_security_wav_tts_and_epoch_contracts(self) -> None:
        js_dir = PROJECT_ROOT / "static" / "js"
        api_js = (js_dir / "api.js").read_text(encoding="utf-8")
        theme_js = (js_dir / "theme.js").read_text(encoding="utf-8")
        audio_js = (js_dir / "audio.js").read_text(encoding="utf-8")
        tts_js = (js_dir / "tts.js").read_text(encoding="utf-8")
        app_js = (js_dir / "app.js").read_text(encoding="utf-8")

        self.assertIn('credentials: "same-origin"', api_js)
        self.assertIn("X-Requested-With", api_js)
        self.assertIn("XMLHttpRequest", api_js)

        self.assertIn("speakmate_appearance_v1", theme_js)
        self.assertNotIn("password", theme_js.lower())
        self.assertNotIn("auth_token", theme_js.lower())

        self.assertIn("MAX_SECONDS = 60", audio_js)
        self.assertIn('"RIFF"', audio_js)
        self.assertIn('"WAVE"', audio_js)
        self.assertIn("t.stop()", audio_js)

        self.assertIn("speechSynthesis", tts_js)
        self.assertIn("onvoiceschanged", tts_js)

        self.assertIn("escapeHtml", app_js)
        self.assertIn("expected_epoch", app_js)
        self.assertIn("guardUnsent", app_js)
        self.assertNotIn("localStorage", app_js)

    def test_root_route_serves_index_html_and_gradio_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fe.db"
            store = SQLiteUserStore(db_path=db_path)
            auth = AuthService(user_store=store)
            pm = PersonalMemoryService(user_store=store, auth_service=auth)
            ls = LearningService(
                learning_store=store, auth_service=auth, personal_memory_service=pm
            )
            s = Settings(
                gemini_api_key="k",
                gemini_model="gemini-3.5-flash-lite",
                gemini_fallback_model="gemini-3.1-flash-lite",
                gemini_tts_model="",
            )
            web_app = speakmate_app.create_web_app(
                service=GeminiConversationService(settings=s, client=object()),
                speech_service=GeminiSpeechService(settings=s, client=object()),
                feedback_service=GeminiFeedbackService(settings=s, client=object()),
                auth_service=auth,
                learning_service=ls,
                personal_memory_service=pm,
                include_gradio=False,
            )
            root_route = next(
                (r for r in web_app.routes if getattr(r, "path", None) == "/"),
                None,
            )
            self.assertIsNotNone(root_route)
            resp = root_route.endpoint()
            self.assertIsInstance(resp, FileResponse)
            self.assertTrue(str(resp.path).endswith("index.html"))

            health_route = next(
                (r for r in web_app.routes if getattr(r, "path", None) == "/health"),
                None,
            )
            self.assertIsNotNone(health_route)
            self.assertEqual(health_route.endpoint(), {"status": "ok"})

            # When include_gradio=False (default), /gradio redirects to / and /speakmate-auth/* is off
            gradio_redir = next(
                (r for r in web_app.routes if getattr(r, "path", None) == "/gradio"),
                None,
            )
            self.assertIsNotNone(gradio_redir)
            redir_resp = gradio_redir.endpoint()
            self.assertEqual(redir_resp.status_code, 307)
            self.assertEqual(redir_resp.headers["location"], "/")
            self.assertFalse(
                any(
                    str(getattr(r, "path", "")).startswith("/speakmate-auth/")
                    for r in web_app.routes
                )
            )

        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn('path="/gradio"', app_src)
        self.assertIn("SPEAKMATE_ENABLE_GRADIO", app_src)
        self.assertIn("SPEAKMATE_FORWARDED_ALLOW_IPS", app_src)
        self.assertIn('os.getenv("HOST"', app_src)
        self.assertIn('os.getenv("PORT"', app_src)
        self.assertIn("workers=1", app_src)
        self.assertIn("SPEAKMATE_TRUST_PROXY_HEADERS", app_src)

    def test_global_notifications_dialogs_and_inline_validation_contracts(self) -> None:
        js_dir = PROJECT_ROOT / "static" / "js"
        notif_js = (js_dir / "notifications.js").read_text(encoding="utf-8")
        api_js = (js_dir / "api.js").read_text(encoding="utf-8")
        app_js = (js_dir / "app.js").read_text(encoding="utf-8")
        tts_js = (js_dir / "tts.js").read_text(encoding="utf-8")

        self.assertIn("window.SpeakMateNotify", notif_js)
        self.assertIn("4000", notif_js)
        self.assertIn("5000", notif_js)
        self.assertIn("dedupKey", notif_js)
        self.assertIn("pauseTimer", notif_js)
        self.assertIn("textContent", notif_js)
        self.assertNotIn("innerHTML", notif_js)
        self.assertIn('setAttribute("role"', notif_js)
        self.assertIn("aria-live", notif_js)

        self.assertIn("setUnauthorizedHandler", api_js)
        self.assertIn('code === "SESSION_EXPIRED"', api_js)
        self.assertNotIn('resp.status === 401', api_js)
        self.assertIn("handleSessionExpired", app_js)
        self.assertIn("INVALID_CURRENT_PASSWORD", app_js)
        self.assertIn('$("acct-cur-pw").value = ""', app_js)
        self.assertIn("openConfirmDialog", app_js)
        self.assertIn("openRenameDialog", app_js)
        self.assertIn("openMemoryEditDialog", app_js)
        self.assertIn("editMemory", api_js)
        self.assertIn("safeErrorMessage", app_js)
        self.assertIn("setFieldError", app_js)
        self.assertNotIn("window.confirm", app_js)
        self.assertNotIn("window.prompt", app_js)
        self.assertIn("onNotify", tts_js)

        html_src = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="login-username" class="input input-lg" type="text" autocomplete="username"', html_src)
        self.assertIn('id="login-password" class="input input-lg" type="password" autocomplete="current-password"', html_src)
        self.assertIn('id="acct-username-form" class="card form-stack" autocomplete="off"', html_src)
        self.assertIn('id="acct-username-pw" class="input" type="password" autocomplete="new-password"', html_src)
        self.assertIn('id="memory-edit-dialog"', html_src)
        self.assertIn('id="memory-edit-cat"', html_src)
        self.assertIn('id="memory-edit-fact"', html_src)

    def test_voice_vad_silence_timing_manual_stop_cancellation_and_single_transcription(self) -> None:
        import json
        import shutil
        import subprocess

        js_dir = PROJECT_ROOT / "static" / "js"
        audio_js = (js_dir / "audio.js").read_text(encoding="utf-8")
        app_js = (js_dir / "app.js").read_text(encoding="utf-8")
        html_src = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")

        self.assertIn('id="auto-stop-chk"', html_src)
        self.assertIn('id="silence-duration-slider"', html_src)
        self.assertIn("speakmate_voice_prefs_v1", audio_js)
        self.assertIn("transcribeCurrentRecording", app_js)
        self.assertIn("submitTurn($(\"message-input\").value, state.recordingId)", app_js)
        self.assertIn("setPopoverOpen", app_js)
        self.assertIn("voiceEpoch", app_js)
        self.assertIn("Retry Transcription", app_js)
        self.assertNotIn("localStorage", app_js)

        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "Node.js is required to run audio.js VAD behavioral tests.")

        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const audioSrc = fs.readFileSync(process.argv[1], "utf8");
const storage = new Map();
let tracksStopped = 0;
let tickCb = null;
let intervalCleared = false;
let currentCtx = null;

const sandbox = {
  Float32Array,
  ArrayBuffer,
  DataView,
  Blob: class { constructor(parts, opts) { this.size = parts[0].byteLength; this.type = opts.type; } },
  Date,
  Math,
  Number,
  Boolean,
  String,
  Object,
  JSON,
  navigator: {
    mediaDevices: {
      getUserMedia: async () => ({
        getTracks: () => [{ stop: () => { tracksStopped += 1; } }]
      })
    }
  },
  window: {
    addEventListener: () => {},
    setInterval: (fn) => { tickCb = fn; return 1; },
    clearInterval: () => { intervalCleared = true; },
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
    },
    AudioContext: class {
      constructor() {
        this.sampleRate = 16000;
        currentCtx = this;
      }
      createMediaStreamSource() { return { connect: () => {}, disconnect: () => {} }; }
      createScriptProcessor() {
        const node = { connect: () => {}, disconnect: () => {}, onaudioprocess: null };
        this.proc = node;
        return node;
      }
      close() {}
    }
  }
};
sandbox.window.window = sandbox.window;
vm.runInNewContext(audioSrc, sandbox);
const AudioRec = sandbox.window.SpeakMateAudio;

function makeFrame(amp, len = 1600) {
  const arr = new Float32Array(len);
  for (let i = 0; i < len; i++) arr[i] = (i % 2 === 0 ? amp : -amp);
  return arr;
}

// 1. Silence-only never detects speech or triggers auto-stop
const vad1 = AudioRec._createVadDetector({ autoStopEnabled: true, silenceSeconds: 3 });
for (let i = 0; i < 40; i++) {
  const st = vad1.processFrame(makeFrame(0.001), 100);
  assert.strictEqual(st.shouldAutoStop, false);
}
assert.strictEqual(vad1.hasSpeech(), false);

// 2. Sustained speech + brief 0.5s pause + resumed speech does NOT prematurely stop
const vad2 = AudioRec._createVadDetector({ autoStopEnabled: true, silenceSeconds: 3 });
for (let i = 0; i < 4; i++) vad2.processFrame(makeFrame(0.08), 100); // 400ms speech
assert.strictEqual(vad2.hasSpeech(), true);
for (let i = 0; i < 5; i++) {
  const st = vad2.processFrame(makeFrame(0.001), 100); // 500ms brief pause
  assert.strictEqual(st.shouldAutoStop, false);
}
const resumed = vad2.processFrame(makeFrame(0.08), 100);
assert.strictEqual(resumed.silenceMs, 0);
assert.strictEqual(resumed.state, "speaking");

// 3. Sustained 3.0s silence after speech triggers auto-stop once
let autoStoppedAt = -1;
for (let i = 1; i <= 35; i++) {
  const st = vad2.processFrame(makeFrame(0.001), 100);
  if (st.shouldAutoStop && autoStoppedAt === -1) autoStoppedAt = i * 100;
}
assert.ok(autoStoppedAt >= 3000 && autoStoppedAt <= 3100, "Expected auto-stop at ~3000ms, got " + autoStoppedAt);

// 4. autoStopEnabled: false never auto-stops
const vad3 = AudioRec._createVadDetector({ autoStopEnabled: false, silenceSeconds: 2 });
for (let i = 0; i < 4; i++) vad3.processFrame(makeFrame(0.08), 100);
for (let i = 0; i < 40; i++) {
  assert.strictEqual(vad3.processFrame(makeFrame(0.001), 100).shouldAutoStop, false);
}

// 5. Immediate loud initial speech is NOT treated as noise; quiet mobile speech is detected
const vadImmediate = AudioRec._createVadDetector({ autoStopEnabled: true, silenceSeconds: 3 });
for (let i = 0; i < 4; i++) vadImmediate.processFrame(makeFrame(0.06), 100);
assert.strictEqual(vadImmediate.hasSpeech(), true);

const vadQuiet = AudioRec._createVadDetector({ autoStopEnabled: true, silenceSeconds: 3 });
vadQuiet.processFrame(makeFrame(0.002), 100);
for (let i = 0; i < 4; i++) vadQuiet.processFrame(makeFrame(0.01), 100);
assert.strictEqual(vadQuiet.hasSpeech(), true);

// 6. Preferences clamp 2..5s and persist locally
const saved = AudioRec.savePrefs({ autoStopEnabled: false, silenceSeconds: 9 });
assert.strictEqual(saved.autoStopEnabled, false);
assert.strictEqual(saved.silenceSeconds, 5);
const loaded = AudioRec.getPrefs();
assert.strictEqual(loaded.autoStopEnabled, false);
assert.strictEqual(loaded.silenceSeconds, 5);

// 6. Manual stop + duplicate stop idempotency + cancellation releases tracks
(async () => {
  let stopCount = 0;
  await AudioRec.startRecording(() => {}, () => { stopCount += 1; }, { autoStopEnabled: true, silenceSeconds: 2 });
  currentCtx.proc.onaudioprocess({ inputBuffer: { getChannelData: () => makeFrame(0.08, 4096) } });
  const b1 = AudioRec.stopRecording();
  const b2 = AudioRec.stopRecording();
  assert.ok(b1 && b1.size > 44);
  assert.strictEqual(b1, b2);
  assert.strictEqual(stopCount, 0); // manual stop does not double-fire onAutoStop
  assert.ok(tracksStopped >= 1 && intervalCleared);

  AudioRec.clear();
  assert.strictEqual(AudioRec.getBlob(), null);
  assert.strictEqual(AudioRec.getLastMeta().reason, "cleared");
  console.log(JSON.stringify({ ok: true }));
})();
"""
        proc = subprocess.run(
            [node_bin, "-e", node_script, str(js_dir / "audio.js")],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Node VAD test failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertTrue(json.loads(proc.stdout.strip())["ok"])


if __name__ == "__main__":
    unittest.main()
