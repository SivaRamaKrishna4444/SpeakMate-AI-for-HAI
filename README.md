# SpeakMate AI

Conversational AI for Spoken English Practice — a Human-AI Interaction (HAI) project.

## Tech Stack

- **Python 3.12** (global Python 3.12 on Windows; see setup note below)
- **FastAPI + Uvicorn** (primary custom HTML/CSS/JS workspace at `/`, `/api/*`, `/health`, and `/gradio` fallback)
- **Gradio** (`6.31.0`, preserved at `/gradio`)
- **Google GenAI SDK** (`google-genai==3.0.0`) using **`gemini-3.5-flash-lite`** (primary) and **`gemini-3.1-flash-lite`** (single automatic fallback on `503`/`504`/timeout)
- **NumPy** (local RMS acoustic speech/silence and pause analysis)
- **Web Audio API + Browser Web Speech API** (local 16 kHz PCM WAV capture, adaptive RMS silence detection, and AI voice playback)
- **SQLite** (local persistence for accounts, expiring `HttpOnly` sessions, conversations, feedback, speech metrics, and governed memory)

## Architecture & Key Features

- **Split-Screen Auth & Persistent Sessions:** Login/Register/Guest access with `scrypt` salted password hashing, login & current-password verification throttling (`429`), CSRF header + same-origin validation, and `HttpOnly` + `SameSite=Lax` + `Secure` (under HTTPS / `SPEAKMATE_TRUST_PROXY_HEADERS=1`) cookies.
- **Five Practice Modes:** Everyday Conversation, Job Interview, Travel English, Presentation Practice, and Group Discussion — each opening a fresh conversation by default with mode-tailored AI roles and greetings.
- **Unified Voice & Text Composer:** Two-row rounded composer with **Settings** popover (`2–5s` silence auto-stop toggle, Auto Speak, voice & speed), contextual waveform/timer/silence countdown, automatic transcription on stop (editable before manual **Send**), **Retry Transcription** on failure, and `voiceEpoch` / `AbortController` stale-request protection.
- **Structured English Feedback & Acoustic Metrics:** Single-call JSON tutor reply + grammar corrections, vocabulary upgrades, fluency tips, and practice exercise, paired with local WPM, filler-word, repetition, active speech duration, and internal pause (`>= 0.4s`) metrics plus audio-based pronunciation observations for spoken turns.
- **HAI Memory Architecture (3 Distinct Memory Types):**
  1. **Short-Term Session Context:** Bounded 12-message history anchored to the active mode's opening exchange (never mixed across modes or unrelated chats).
  2. **Cross-Session Learning Memory:** Persisted recurring grammar patterns and vocabulary suggestions summarized compactly into prompts and visualized in **My Progress**.
  3. **Governed Personal Memory:** Non-sensitive facts (`preferred_name`, `hobby`, `interest`, `education`, `career_goal`, `learning_preference`) with 3 user-controlled modes (**Ask Before Saving**, **Smart Auto-Save**, **Personal Memory Off**), full CRUD (**Add**, **Edit**, **Approve**, **Delete**, **Cleanup**, **Clear All**), tombstone exclusions, and topic-relevance filtering.
- **Appearance, Notifications & Account Management:** Light/Dark/Soft/System themes, 6 accents, 4 local fonts, 14–20px text sizing, global ARIA-live toast notifications, accessible centered confirmation/edit dialogs, and **My Account** (display name, password-verified username change, and `scrypt` password change with full session revocation).

## Implemented Phases (Phases 1–11)

- **Phases 1–8:** Configuration, Gemini conversation (`ThinkingLevel.MINIMAL`, `10s/20s` deadlines, `503/504` fallback), native audio transcription + pronunciation (`15s/25s`), combined structured feedback + local text/acoustic analysis, 5 practice modes, and Web Speech TTS.
- **Phase 9 (9A–9B.5):** `scrypt` auth + SQLite persistence, guest RAM isolation, Progress analytics, governed Personal Memory (3 hybrid modes, approval, tombstones, cleanup), name-usage pacing, relevance filtering, and clean local greeting templates.
- **Phase 10 (10A–10H):** Fresh-mode navigation + local titles, Light/Dark/Soft/System themes, persistent `HttpOnly` cookie sessions, modular FastAPI `/api/*` + `/gradio` fallback, custom HTML/CSS/JS frontend, sidebar scroll fix, **My Account**, global toast notifications, and accessible modal dialogs.
- **Phase 11 (11A.1 + Final Release):** Local `scripts/reset_password.py` CLI, server-side history ownership validation, structured `error_code` handling (`SESSION_EXPIRED` vs `INVALID_CURRENT_PASSWORD`), adaptive Web Audio VAD + unified two-row composer, Memory Edit modal, `/health`, and Railway/Render hosting readiness.

## Limitations

- Single-worker in-memory state (`turn_epochs`, `recordings`, and rate-limit counters) requires running with `workers=1` (or sticky sessions/shared store if scaled horizontally).
- Browser Web Speech TTS voice availability depends on the user's OS/browser.
- SQLite is intended for single-instance / small-cohort deployments with a persistent volume.

## Local Setup & Launch (Windows PowerShell)

1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, `GEMINI_MODEL`, and `GEMINI_FALLBACK_MODEL` (plus optional `SPEAKMATE_DB_PATH`).
2. Launch locally using Python 3.12:
   ```powershell
   & "C:\Users\Siva Rama Krishna\AppData\Local\Programs\Python\Python312\python.exe" app.py
   ```
3. Open `http://127.0.0.1:7860` (or `http://127.0.0.1:7860/gradio` for the Gradio fallback).

## Hosting Deployment (Railway / Render)

- **Python Version:** Python `3.12`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `python app.py`
- **Health Check Path:** `/health` (returns `{"status": "ok"}`)
- **Persistent Volume Mount:** Mount a persistent disk (e.g. `/data`) and set `SPEAKMATE_DB_PATH=/data/speakmate.db`.
- **Required Environment Variables:**
  - `GEMINI_API_KEY=<your-key>`
  - `GEMINI_MODEL=gemini-3.5-flash-lite`
  - `GEMINI_FALLBACK_MODEL=gemini-3.1-flash-lite`
  - `SPEAKMATE_DB_PATH=/data/speakmate.db`
  - `SPEAKMATE_TRUST_PROXY_HEADERS=1` (enables `Secure` cookies behind Railway/Render TLS reverse proxies)
  - `HOST=0.0.0.0`
  - `PORT` (automatically injected by Railway/Render; defaults to `7860` locally)
- **Optional Environment Variables:**
  - `SPEAKMATE_ENABLE_GRADIO=0` (disabled by default; `/gradio` redirects to `/` unless set to `1` for local Gradio fallback)
  - `SPEAKMATE_FORWARDED_ALLOW_IPS` (defaults to loopback + private/CGNAT proxy ranges `127.0.0.1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,100.64.0.0/10` when `SPEAKMATE_TRUST_PROXY_HEADERS=1`)
  - `SPEAKMATE_CHAT_RPM=15`, `SPEAKMATE_TRANSCRIBE_RPM=10`, `SPEAKMATE_GUEST_GLOBAL_AI_RPM=60` (per-session & aggregate guest AI rate limits)

## Automated Mocked Tests

Run `py_compile` across all project files and all 19 mocked suites:

```powershell
& "C:\Users\Siva Rama Krishna\AppData\Local\Programs\Python\Python312\python.exe" tests\run_all.py
```

## Local HTTP Smoke Test (Temporary DB + Mocked Gemini)

```powershell
$tmpDb = Join-Path $env:TEMP "speakmate_smoke.db"
& "C:\Users\Siva Rama Krishna\AppData\Local\Programs\Python\Python312\python.exe" -c "
import json, threading, time, urllib.request, uvicorn
from pathlib import Path
from types import SimpleNamespace
import app as speakmate_app
from config import Settings
from data.database import SQLiteUserStore
from services.auth_service import AuthService
from services.feedback_service import GeminiFeedbackService
from services.gemini_service import GeminiConversationService
from services.learning_service import LearningService
from services.personal_memory_service import PersonalMemoryService
from services.speech_service import GeminiSpeechService

class _MockModels:
    def generate_content(self, **kwargs):
        return SimpleNamespace(text=json.dumps({
            'conversation_reply': 'Smoke test reply!',
            'grammar_corrections': [],
            'corrected_sentence': None,
            'vocabulary_suggestions': [],
            'fluency_tips': ['Keep practicing!'],
            'personalized_exercise': None,
            'encouragement': 'Nice work!',
            'personal_memory_candidates': []
        }))

s = Settings(gemini_api_key='smoke', gemini_model='gemini-3.5-flash-lite', gemini_fallback_model='gemini-3.1-flash-lite')
store = SQLiteUserStore(db_path=Path(r'$tmpDb'))
auth = AuthService(user_store=store)
pm = PersonalMemoryService(user_store=store, auth_service=auth)
ls = LearningService(learning_store=store, auth_service=auth, personal_memory_service=pm)
client = SimpleNamespace(models=_MockModels())
web_app = speakmate_app.create_web_app(
    service=GeminiConversationService(settings=s, client=client),
    speech_service=GeminiSpeechService(settings=s, client=client),
    feedback_service=GeminiFeedbackService(settings=s, client=client),
    auth_service=auth, learning_service=ls, personal_memory_service=pm
)
srv = uvicorn.Server(uvicorn.Config(web_app, host='127.0.0.1', port=7869, log_level='warning'))
t = threading.Thread(target=srv.run, daemon=True); t.start(); time.sleep(1.2)
print('GET /health ->', urllib.request.urlopen('http://127.0.0.1:7869/health').status)
print('GET / ->', urllib.request.urlopen('http://127.0.0.1:7869/').status)
print('GET /api/modes ->', urllib.request.urlopen('http://127.0.0.1:7869/api/modes').status)
print('GET /gradio/ ->', urllib.request.urlopen('http://127.0.0.1:7869/gradio/').status)
srv.should_exit = True; t.join(timeout=3)
"
Remove-Item -Force -ErrorAction SilentlyContinue $tmpDb
```
