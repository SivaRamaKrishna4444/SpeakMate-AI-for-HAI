"""Phase 10D tests: FastAPI JSON API foundation, cookie/CSRF security, and Gradio fallback."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest
import wave
from http.cookies import SimpleCookie
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.datastructures import Headers
from starlette.requests import Request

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

CSRF_HEADERS = {"X-Requested-With": "XMLHttpRequest"}


class _FakeModels:
    def __init__(self, responses=None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.responses.pop(0) if self.responses else {}
        if isinstance(item, dict):
            return SimpleNamespace(text=json.dumps(item), parsed=None)
        return SimpleNamespace(text=str(item), parsed=None)


class _FakeClient:
    def __init__(self, models) -> None:
        self.models = models


def _dummy_settings() -> Settings:
    return Settings(
        gemini_api_key="dummy-test-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-3.1-flash-lite",
        gemini_tts_model="",
    )


def _wav_bytes() -> bytes:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    pcm16 = (np.sin(2.0 * np.pi * 440.0 * t) * 8000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _fb_json(reply: str, *, cands=None) -> dict:
    return {
        "conversation_reply": reply,
        "grammar_corrections": [],
        "corrected_sentence": "I practice English daily.",
        "vocabulary_suggestions": [],
        "fluency_tips": ["Keep speaking clearly."],
        "personalized_exercise": "Practice past tense verbs.",
        "encouragement": "Great effort!",
        "personal_memory_candidates": cands or [],
    }


class _ApiResp:
    def __init__(self, status_code: int, body: Any, headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}

    def json(self) -> Any:
        return self._body


class _LocalFastAPIClient:
    """In-process FastAPI route dispatcher (avoids Windows sandbox socketpair stalls)."""

    def __init__(self, web_app) -> None:
        self._app = web_app
        self._cookies: dict[str, str] = {}

    def _run_coro_sync(self, coro):
        try:
            while True:
                coro.send(None)
        except StopIteration as stop:
            return stop.value

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> _ApiResp:
        clean_path, _, query = path.partition("?")
        raw_headers = [(b"host", b"testserver")]
        if self._cookies:
            cookie_str = "; ".join(f"{k}={v}" for k, v in self._cookies.items())
            raw_headers.append((b"cookie", cookie_str.encode("latin-1")))
        for k, v in (headers or {}).items():
            raw_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

        scope = {
            "type": "http",
            "method": method.upper(),
            "path": clean_path,
            "query_string": query.encode("latin-1"),
            "scheme": "http",
            "headers": raw_headers,
        }
        req = Request(scope)

        def _iter_routes(routes):
            for r in routes:
                if hasattr(r, "original_router") and hasattr(r.original_router, "routes"):
                    yield from _iter_routes(r.original_router.routes)
                else:
                    yield r

        matched_route = None
        path_params: dict[str, str] = {}
        for route in _iter_routes(self._app.routes):
            methods = getattr(route, "methods", None) or set()
            if method.upper() not in methods:
                continue
            r_path = getattr(route, "path", "")
            pattern = "^" + re.sub(r"\{([^}]+)\}", r"(?P<\1>[^/]+)", r_path) + "$"
            m = re.match(pattern, clean_path)
            if m:
                matched_route = route
                path_params = m.groupdict()
                break
        if matched_route is None:
            return _ApiResp(404, {"detail": "Not Found"})

        fn = matched_route.endpoint
        sig = inspect.signature(fn)
        kwargs: dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            if pname == "request":
                kwargs[pname] = req
            elif pname in path_params:
                kwargs[pname] = path_params[pname]
            elif pname == "file" and files and "file" in files:
                fname, data, ctype = files["file"]
                kwargs[pname] = UploadFile(
                    file=io.BytesIO(data),
                    filename=fname,
                    headers=Headers({"content-type": ctype}),
                )
            elif pname == "payload" and json_body is not None:
                ann = matched_route.dependant.body_params[0].field_info.annotation
                kwargs[pname] = ann.model_validate(json_body) if issubclass(ann, BaseModel) else json_body

        try:
            res = fn(**kwargs)
            if inspect.iscoroutine(res):
                res = self._run_coro_sync(res)
        except HTTPException as exc:
            body = {"detail": exc.detail}
            if hasattr(exc, "error_code"):
                body["error_code"] = exc.error_code
            return _ApiResp(exc.status_code, body, getattr(exc, "headers", None))

        if isinstance(res, JSONResponse):
            resp_headers = {}
            set_cookies = [
                v.decode("latin-1")
                for k, v in res.raw_headers
                if k.lower() == b"set-cookie"
            ]
            if set_cookies:
                resp_headers["set-cookie"] = set_cookies[-1]
                sc = SimpleCookie()
                for raw_sc in set_cookies:
                    sc.load(raw_sc)
                for cname, morsel in sc.items():
                    if morsel["max-age"] == "0" or morsel.value == "":
                        self._cookies.pop(cname, None)
                    else:
                        self._cookies[cname] = morsel.value
            return _ApiResp(res.status_code, json.loads(res.body.decode("utf-8")), resp_headers)

        return _ApiResp(200, res)

    def get(self, path: str, **kw):
        return self.request("GET", path, **kw)

    def post(self, path: str, *, headers=None, json=None, files=None):
        return self.request("POST", path, headers=headers, json_body=json, files=files)

    def patch(self, path: str, *, headers=None, json=None):
        return self.request("PATCH", path, headers=headers, json_body=json)

    def delete(self, path: str, *, headers=None):
        return self.request("DELETE", path, headers=headers)


def _make_test_client(tmp_dir: Path, *, speech_responses=None, fb_responses=None):
    db_path = tmp_dir / "api_test.db"
    store = SQLiteUserStore(db_path=db_path)
    auth = AuthService(user_store=store)
    pm = PersonalMemoryService(user_store=store, auth_service=auth)
    learning = LearningService(
        learning_store=store, auth_service=auth, personal_memory_service=pm
    )
    settings = _dummy_settings()
    conv_svc = GeminiConversationService(
        settings=settings, client=_FakeClient(_FakeModels())
    )
    speech_svc = GeminiSpeechService(
        settings=settings, client=_FakeClient(_FakeModels(speech_responses or []))
    )
    fb_svc = GeminiFeedbackService(
        settings=settings, client=_FakeClient(_FakeModels(fb_responses or []))
    )
    web_app = speakmate_app.create_web_app(
        service=conv_svc,
        speech_service=speech_svc,
        feedback_service=fb_svc,
        auth_service=auth,
        learning_service=learning,
        personal_memory_service=pm,
        include_gradio=False,
    )
    return _LocalFastAPIClient(web_app), db_path


class TestPhase10DAPIFoundation(unittest.TestCase):
    def test_auth_cookies_csrf_https_proxy_refresh_and_guest_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, db_path = _make_test_client(
                Path(tmp), fb_responses=[_fb_json("Hello! Nice to meet you.")]
            )

            # CSRF header required on state-changing routes
            no_csrf = client.post(
                "/api/auth/register",
                json={
                    "username": "alice",
                    "display_name": "Alice",
                    "password": "Password123!",
                    "confirm_password": "Password123!",
                },
            )
            self.assertEqual(no_csrf.status_code, 403)

            # Register sets HttpOnly + SameSite=lax cookie (+ Secure under trusted HTTPS proxy)
            with patch.dict(os.environ, {"SPEAKMATE_TRUST_PROXY_HEADERS": "1"}, clear=False):
                reg = client.post(
                    "/api/auth/register",
                    headers={**CSRF_HEADERS, "X-Forwarded-Proto": "https"},
                    json={
                        "username": "alice",
                        "display_name": "Alice",
                        "password": "Password123!",
                        "confirm_password": "Password123!",
                    },
                )
            self.assertEqual(reg.status_code, 200)
            set_cookie = reg.headers.get("set-cookie", "")
            self.assertIn("HttpOnly", set_cookie)
            self.assertIn("SameSite=lax", set_cookie)
            self.assertIn("Secure", set_cookie)
            reg_data = reg.json()
            self.assertTrue(reg_data["authenticated"])
            self.assertEqual(reg_data["active_mode"], "Everyday Conversation")
            epoch = reg_data["turn_epoch"]

            # Send typed turn
            turn = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={
                    "message": "I like reading.",
                    "practice_mode": "Everyday Conversation",
                    "history": reg_data["messages"],
                    "expected_epoch": epoch,
                },
            )
            self.assertEqual(turn.status_code, 200)
            cid = turn.json()["conversation_id"]
            self.assertTrue(cid)

            # Stale epoch rejected after new chat
            new_chat = client.post(
                "/api/chat/new",
                headers=CSRF_HEADERS,
                json={"practice_mode": "Travel English"},
            )
            self.assertEqual(new_chat.status_code, 200)
            stale = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={
                    "message": "Old turn",
                    "practice_mode": "Everyday Conversation",
                    "history": [],
                    "expected_epoch": epoch,
                },
            )
            self.assertEqual(stale.status_code, 409)

            # Resume saved chat, then restore on GET /api/auth/session
            resumed = client.post(
                f"/api/conversations/{cid}/resume", headers=CSRF_HEADERS
            )
            self.assertEqual(resumed.status_code, 200)
            restored = client.get("/api/auth/session")
            self.assertEqual(restored.status_code, 200)
            self.assertTrue(restored.json()["authenticated"])
            self.assertEqual(restored.json()["active_conversation_id"], cid)
            self.assertEqual(len(restored.json()["messages"]), 3)

            # Logout revokes session
            out = client.post("/api/auth/logout", headers=CSRF_HEADERS)
            self.assertEqual(out.status_code, 200)
            after_out = client.get("/api/auth/session")
            self.assertFalse(after_out.json()["authenticated"])

            # Guest session is RAM-only (0 SQLite auth_sessions added for guest)
            guest = client.post("/api/auth/guest", headers=CSRF_HEADERS)
            self.assertEqual(guest.status_code, 200)
            self.assertTrue(guest.json()["is_guest"])
            self.assertEqual(client.get("/api/conversations").json()["conversations"], [])
            self.assertTrue(client.get("/api/progress").json()["is_guest"])
            with contextlib.closing(sqlite3.connect(db_path)) as conn:
                guest_rows = conn.execute(
                    "SELECT COUNT(*) FROM auth_sessions WHERE revoked_at IS NULL"
                ).fetchone()[0]
            self.assertEqual(guest_rows, 0)

    def test_speech_transcribe_validation_binding_history_progress_and_call_me_stark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = _make_test_client(
                Path(tmp),
                speech_responses=[
                    {
                        "transcript": "Hello, call me Stark.",
                        "pronunciation_observations": ["Clear voice."],
                        "difficult_words_or_sounds": [],
                        "stress_and_rhythm_tips": [],
                        "pronunciation_exercise": "Practice clear vowels.",
                        "observations_available": True,
                    }
                ],
                fb_responses=[
                    _fb_json("Got it!"),
                    _fb_json("Nice to meet you!"),
                ],
            )
            client.post(
                "/api/auth/register",
                headers=CSRF_HEADERS,
                json={
                    "username": "second_user",
                    "display_name": "Second",
                    "password": "Password123!",
                    "confirm_password": "Password123!",
                },
            )

            # Reject unsupported audio extension
            bad_ext = client.post(
                "/api/speech/transcribe",
                headers=CSRF_HEADERS,
                files={"file": ("bad.txt", b"not-audio", "text/plain")},
            )
            self.assertEqual(bad_ext.status_code, 400)

            # Valid WAV transcription returns bound recording_id + acoustic metrics
            tr = client.post(
                "/api/speech/transcribe",
                headers=CSRF_HEADERS,
                files={"file": ("clip.wav", _wav_bytes(), "audio/wav")},
            )
            self.assertEqual(tr.status_code, 200)
            tr_data = tr.json()
            rec_id = tr_data["recording_id"]
            self.assertEqual(tr_data["transcript"], "Hello, call me Stark.")
            self.assertTrue(tr_data["speech_metadata"]["acoustic_analysis"]["available"])

            # Spoken turn consumes recording_id & creates PendingMemoryAction for "Call me Stark"
            spoken = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={
                    "message": tr_data["transcript"],
                    "practice_mode": "Everyday Conversation",
                    "history": [{"role": "assistant", "content": "Hi!"}],
                    "recording_id": rec_id,
                },
            )
            self.assertEqual(spoken.status_code, 200)
            sp_data = spoken.json()
            self.assertIsNotNone(sp_data["speech_metrics"])
            self.assertIsNotNone(sp_data["pronunciation"])
            self.assertIsNotNone(sp_data["pending_memory"])
            self.assertEqual(sp_data["pending_memory"]["candidates"][0]["fact_text"], "Stark")

            # Confirm pending memory -> Stark saved
            mem_after = client.post("/api/memory/pending/confirm", headers=CSRF_HEADERS)
            self.assertEqual(mem_after.status_code, 200)
            facts = [m["fact_text"] for m in mem_after.json()["items"]]
            self.assertIn("Stark", facts)

            # Reusing consumed recording_id is rejected
            reused = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={
                    "message": "Reuse attempt",
                    "practice_mode": "Everyday Conversation",
                    "history": [],
                    "recording_id": rec_id,
                },
            )
            self.assertEqual(reused.status_code, 400)

            # History rename, Progress, and Memory CRUD
            cid = sp_data["conversation_id"]
            renamed = client.patch(
                f"/api/conversations/{cid}",
                headers=CSRF_HEADERS,
                json={"title": "Stark Intro"},
            )
            self.assertEqual(renamed.status_code, 200)
            self.assertEqual(renamed.json()["title"], "Stark Intro")

            prog = client.get("/api/progress")
            self.assertEqual(prog.status_code, 200)
            self.assertEqual(prog.json()["summary"]["total_spoken_turns"], 1)

            # Cross-account ownership check: another user cannot delete cid
            client.post("/api/auth/logout", headers=CSRF_HEADERS)
            client.post(
                "/api/auth/register",
                headers=CSRF_HEADERS,
                json={
                    "username": "attacker",
                    "display_name": "Attacker",
                    "password": "Password123!",
                    "confirm_password": "Password123!",
                },
            )
            self.assertEqual(
                client.delete(f"/api/conversations/{cid}", headers=CSRF_HEADERS).status_code,
                403,
            )

    def test_gradio_fallback_mounted_at_slash_gradio(self) -> None:
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn('path="/gradio"', source)
        self.assertIn("create_api_router", source)

    def test_all_remaining_endpoints_modes_login_memory_crud_and_delete_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = _make_test_client(
                Path(tmp),
                fb_responses=[_fb_json("Let's practice!"), _fb_json("Sure!")],
            )
            # GET /api/modes must return all 5 modes with short_description & opening_message
            modes_resp = client.get("/api/modes")
            self.assertEqual(modes_resp.status_code, 200)
            modes = modes_resp.json()["modes"]
            self.assertEqual(len(modes), 5)
            for m in modes:
                self.assertTrue(m["name"])
                self.assertTrue(m["description"])
                self.assertTrue(m["short_description"])
                self.assertTrue(m["scenario_info"])
                self.assertTrue(m["opening_message"])

            # Register, logout, then POST /api/auth/login
            client.post(
                "/api/auth/register",
                headers=CSRF_HEADERS,
                json={
                    "username": "bob",
                    "display_name": "Bob",
                    "password": "Password123!",
                    "confirm_password": "Password123!",
                },
            )
            client.post("/api/auth/logout", headers=CSRF_HEADERS)
            login = client.post(
                "/api/auth/login",
                headers=CSRF_HEADERS,
                json={"username": "bob", "password": "Password123!"},
            )
            self.assertEqual(login.status_code, 200)
            self.assertTrue(login.json()["authenticated"])

            # POST /api/chat/mode switches mode & returns fresh greeting
            switched = client.post(
                "/api/chat/mode",
                headers=CSRF_HEADERS,
                json={"practice_mode": "Job Interview"},
            )
            self.assertEqual(switched.status_code, 200)
            self.assertEqual(switched.json()["practice_mode"], "Job Interview")

            # Personal memory settings, CRUD, approve, cleanup, pending reject, clear
            self.assertEqual(client.get("/api/memory").status_code, 200)
            upd_set = client.patch(
                "/api/memory/settings",
                headers=CSRF_HEADERS,
                json={"memory_mode": "smart_auto_save"},
            )
            self.assertEqual(upd_set.status_code, 200)
            self.assertEqual(upd_set.json()["memory_mode"], "smart_auto_save")

            added = client.post(
                "/api/memory",
                headers=CSRF_HEADERS,
                json={"category": "hobby", "fact_text": "playing chess", "approve": False},
            )
            self.assertEqual(added.status_code, 200)
            mid = added.json()["items"][0]["memory_id"]

            edited = client.patch(
                f"/api/memory/{mid}",
                headers=CSRF_HEADERS,
                json={"fact_text": "playing rapid chess", "approve": False},
            )
            self.assertEqual(edited.status_code, 200)
            self.assertEqual(edited.json()["items"][0]["fact_text"], "playing rapid chess")

            approved = client.post(f"/api/memory/{mid}/approve", headers=CSRF_HEADERS)
            self.assertEqual(approved.status_code, 200)
            self.assertEqual(approved.json()["items"][0]["status"], "approved")

            self.assertEqual(
                client.post("/api/memory/approve-all", headers=CSRF_HEADERS).status_code, 200
            )
            self.assertEqual(
                client.post("/api/memory/cleanup", headers=CSRF_HEADERS).status_code, 200
            )
            self.assertEqual(
                client.delete(f"/api/memory/{mid}", headers=CSRF_HEADERS).status_code, 200
            )
            self.assertEqual(
                client.delete("/api/memory", headers=CSRF_HEADERS).status_code, 200
            )
            self.assertEqual(
                client.post("/api/memory/pending/reject", headers=CSRF_HEADERS).status_code,
                200,
            )

            # DELETE /api/conversations deletes all learning data while keeping account
            client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={
                    "message": "Hello!",
                    "practice_mode": "Job Interview",
                    "history": switched.json()["messages"],
                },
            )
            del_all = client.delete("/api/conversations", headers=CSRF_HEADERS)
            self.assertEqual(del_all.status_code, 200)
            self.assertEqual(del_all.json()["deleted_count"], 1)
            self.assertEqual(client.get("/api/conversations").json()["conversations"], [])

    def test_account_management_display_name_username_password_and_guest_denial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, services = _make_test_client(
                Path(tmp),
                fb_responses=[_fb_json("That sounds great!")],
            )
            # Guest must be denied on all /api/account endpoints
            guest = client.post("/api/auth/guest", headers=CSRF_HEADERS)
            self.assertEqual(guest.status_code, 200)
            self.assertEqual(client.get("/api/account").status_code, 403)
            self.assertEqual(
                client.patch(
                    "/api/account/display-name",
                    headers=CSRF_HEADERS,
                    json={"display_name": "Guest Renamed"},
                ).status_code,
                403,
            )
            self.assertEqual(
                client.patch(
                    "/api/account/username",
                    headers=CSRF_HEADERS,
                    json={"username": "guest_new", "current_password": "password123"},
                ).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    "/api/account/password",
                    headers=CSRF_HEADERS,
                    json={
                        "current_password": "password123",
                        "new_password": "newpassword123",
                        "confirm_password": "newpassword123",
                    },
                ).status_code,
                403,
            )

            # Register primary user and secondary user for uniqueness check
            reg2 = client.post(
                "/api/auth/register",
                headers=CSRF_HEADERS,
                json={
                    "username": "other_user",
                    "password": "password123",
                    "confirm_password": "password123",
                    "display_name": "Other",
                },
            )
            self.assertEqual(reg2.status_code, 200)
            client.post("/api/auth/logout", headers=CSRF_HEADERS)

            reg1 = client.post(
                "/api/auth/register",
                headers=CSRF_HEADERS,
                json={
                    "username": "ananya_10g",
                    "password": "password123",
                    "confirm_password": "password123",
                    "display_name": "Ananya",
                },
            )
            self.assertEqual(reg1.status_code, 200)
            orig_user_id = reg1.json()["user"]["user_id"]

            # Create a conversation and a memory to confirm preservation across updates
            turn = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={"message": "I enjoy reading sci-fi.", "practice_mode": "Everyday Conversation", "history": []},
            )
            self.assertEqual(turn.status_code, 200)
            conv_id = turn.json()["conversation_id"]
            mem = client.post(
                "/api/memory",
                headers=CSRF_HEADERS,
                json={"category": "preferred_name", "fact_text": "Anu", "approve": True},
            )
            self.assertEqual(mem.status_code, 200)

            # GET /api/account returns account details without credentials
            acct = client.get("/api/account")
            self.assertEqual(acct.status_code, 200)
            acct_json = acct.json()
            self.assertEqual(acct_json["user_id"], orig_user_id)
            self.assertEqual(acct_json["username"], "ananya_10g")
            self.assertEqual(acct_json["display_name"], "Ananya")
            self.assertNotIn("password_hash", acct_json)
            self.assertNotIn("password_salt", acct_json)

            # PATCH /api/account/display-name keeps preferred memory name separate
            dn = client.patch(
                "/api/account/display-name",
                headers=CSRF_HEADERS,
                json={"display_name": "Ananya Rao"},
            )
            self.assertEqual(dn.status_code, 200)
            self.assertEqual(dn.json()["user"]["display_name"], "Ananya Rao")
            self.assertEqual(dn.json()["user"]["user_id"], orig_user_id)
            mems = client.get("/api/memory").json()
            self.assertTrue(
                any(m["category"] == "preferred_name" and m["fact_text"] == "Anu" for m in mems["items"])
            )

            # PATCH /api/account/username: wrong password -> 401
            bad_pw = client.patch(
                "/api/account/username",
                headers=CSRF_HEADERS,
                json={"username": "ananya_new", "current_password": "wrongpassword"},
            )
            self.assertEqual(bad_pw.status_code, 401)

            # PATCH /api/account/username: case-insensitive duplicate -> 409
            dup = client.patch(
                "/api/account/username",
                headers=CSRF_HEADERS,
                json={"username": "OTHER_USER", "current_password": "password123"},
            )
            self.assertEqual(dup.status_code, 409)

            # PATCH /api/account/username: valid change succeeds
            ok_un = client.patch(
                "/api/account/username",
                headers=CSRF_HEADERS,
                json={"username": "ananya_new", "current_password": "password123"},
            )
            self.assertEqual(ok_un.status_code, 200)
            self.assertEqual(ok_un.json()["user"]["username"], "ananya_new")
            self.assertEqual(ok_un.json()["user"]["user_id"], orig_user_id)

            # POST /api/account/password: wrong current -> 401, mismatch -> 400
            self.assertEqual(
                client.post(
                    "/api/account/password",
                    headers=CSRF_HEADERS,
                    json={
                        "current_password": "wrongpassword",
                        "new_password": "newpassword123",
                        "confirm_password": "newpassword123",
                    },
                ).status_code,
                401,
            )
            self.assertEqual(
                client.post(
                    "/api/account/password",
                    headers=CSRF_HEADERS,
                    json={
                        "current_password": "password123",
                        "new_password": "newpassword123",
                        "confirm_password": "different123",
                    },
                ).status_code,
                400,
            )

            # POST /api/account/password: valid change revokes session & clears cookie
            old_cookie = client._cookies.get("speakmate_session")
            self.assertTrue(old_cookie)
            pw_ok = client.post(
                "/api/account/password",
                headers=CSRF_HEADERS,
                json={
                    "current_password": "password123",
                    "new_password": "newpassword123",
                    "confirm_password": "newpassword123",
                },
            )
            self.assertEqual(pw_ok.status_code, 200)
            self.assertTrue(pw_ok.json()["require_relogin"])
            self.assertFalse(client.get("/api/auth/session").json()["authenticated"])
            self.assertEqual(client.get("/api/account").status_code, 401)
            # Replaying old cookie directly must also fail (revoked in RAM + DB)
            client._cookies["speakmate_session"] = old_cookie
            self.assertFalse(client.get("/api/auth/session").json()["authenticated"])

            # Old password rejected, new password succeeds and preserves data
            self.assertEqual(
                client.post(
                    "/api/auth/login",
                    headers=CSRF_HEADERS,
                    json={"username": "ananya_new", "password": "password123"},
                ).status_code,
                401,
            )
            relogin = client.post(
                "/api/auth/login",
                headers=CSRF_HEADERS,
                json={"username": "ananya_new", "password": "newpassword123"},
            )
            self.assertEqual(relogin.status_code, 200)
            self.assertEqual(relogin.json()["user"]["user_id"], orig_user_id)
            self.assertEqual(relogin.json()["user"]["display_name"], "Ananya Rao")
            convs = client.get("/api/conversations").json()["conversations"]
            self.assertTrue(any(c["conversation_id"] == conv_id for c in convs))

    def test_security_server_history_csrf_rate_limit_and_message_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _services = _make_test_client(
                Path(tmp),
                fb_responses=[_fb_json("Turn 1 reply."), _fb_json("Turn 2 reply.")],
            )
            # User A creates a saved conversation
            reg_a = client.post(
                "/api/auth/register",
                headers=CSRF_HEADERS,
                json={
                    "username": "sec_user_a",
                    "display_name": "Sec A",
                    "password": "Password123!",
                    "confirm_password": "Password123!",
                },
            )
            self.assertEqual(reg_a.status_code, 200)
            turn1 = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={
                    "message": "Hello, I like reading.",
                    "practice_mode": "Everyday Conversation",
                    "history": [],
                },
            )
            self.assertEqual(turn1.status_code, 200)
            conv_id_a = turn1.json()["conversation_id"]

            # CSRF missing header must be rejected (403) on state-changing account endpoints
            self.assertEqual(
                client.patch(
                    "/api/account/display-name",
                    json={"display_name": "No CSRF"},
                ).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    "/api/account/password",
                    json={
                        "current_password": "Password123!",
                        "new_password": "NewPassword123!",
                        "confirm_password": "NewPassword123!",
                    },
                ).status_code,
                403,
            )

            # Oversized message (> 4000 chars) rejected cleanly with 400
            too_long = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={
                    "message": "x" * 4001,
                    "practice_mode": "Everyday Conversation",
                    "history": [],
                },
            )
            self.assertEqual(too_long.status_code, 400)

            # User A sending saved conversation_id uses server-side history (even if client history is empty)
            turn2 = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={
                    "message": "What did I say earlier?",
                    "practice_mode": "Everyday Conversation",
                    "conversation_id": conv_id_a,
                    "history": [],
                },
            )
            self.assertEqual(turn2.status_code, 200)

            # User B cannot append to User A's conversation_id (403 Forbidden)
            client.post("/api/auth/logout", headers=CSRF_HEADERS)
            reg_b = client.post(
                "/api/auth/register",
                headers=CSRF_HEADERS,
                json={
                    "username": "sec_user_b",
                    "display_name": "Sec B",
                    "password": "Password123!",
                    "confirm_password": "Password123!",
                },
            )
            self.assertEqual(reg_b.status_code, 200)
            hijack = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={
                    "message": "Hijack attempt",
                    "practice_mode": "Everyday Conversation",
                    "conversation_id": conv_id_a,
                    "history": [],
                },
            )
            self.assertEqual(hijack.status_code, 403)

            # Login rate-limit triggers 429 after repeated failures
            client.post("/api/auth/logout", headers=CSRF_HEADERS)
            statuses = [
                client.post(
                    "/api/auth/login",
                    headers=CSRF_HEADERS,
                    json={"username": "sec_user_b", "password": "WrongPassword!"},
                ).status_code
                for _ in range(6)
            ]
            self.assertIn(429, statuses)

    def test_wrong_current_password_preserves_session_and_rate_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _services = _make_test_client(Path(tmp))
            reg = client.post(
                "/api/auth/register",
                headers=CSRF_HEADERS,
                json={
                    "username": "keep_session_user",
                    "display_name": "Keep Session",
                    "password": "Password123!",
                    "confirm_password": "Password123!",
                },
            )
            self.assertEqual(reg.status_code, 200)
            cookie_before = client._cookies.get("speakmate_session")
            self.assertTrue(cookie_before)

            # Wrong current password on username change -> 401 + INVALID_CURRENT_PASSWORD, session intact
            bad_u = client.patch(
                "/api/account/username",
                headers=CSRF_HEADERS,
                json={"username": "keep_session_2", "current_password": "WrongPassword!"},
            )
            self.assertEqual(bad_u.status_code, 401)
            self.assertEqual(bad_u.json()["error_code"], "INVALID_CURRENT_PASSWORD")
            self.assertEqual(client._cookies.get("speakmate_session"), cookie_before)
            self.assertTrue(client.get("/api/auth/session").json()["authenticated"])
            self.assertEqual(client.get("/api/account").status_code, 200)

            # Wrong current password on password change -> 401 + INVALID_CURRENT_PASSWORD, session intact
            bad_p = client.post(
                "/api/account/password",
                headers=CSRF_HEADERS,
                json={
                    "current_password": "WrongPassword!",
                    "new_password": "NewPassword123!",
                    "confirm_password": "NewPassword123!",
                },
            )
            self.assertEqual(bad_p.status_code, 401)
            self.assertEqual(bad_p.json()["error_code"], "INVALID_CURRENT_PASSWORD")
            self.assertTrue(client.get("/api/auth/session").json()["authenticated"])

            # Repeated failures trigger 429 RATE_LIMITED without logging user out
            rate_limited = None
            for _ in range(5):
                rate_limited = client.post(
                    "/api/account/password",
                    headers=CSRF_HEADERS,
                    json={
                        "current_password": "WrongPassword!",
                        "new_password": "NewPassword123!",
                        "confirm_password": "NewPassword123!",
                    },
                )
            assert rate_limited is not None
            self.assertEqual(rate_limited.status_code, 429)
            self.assertEqual(rate_limited.json()["error_code"], "RATE_LIMITED")
            self.assertTrue(client.get("/api/auth/session").json()["authenticated"])

            # Revoked/invalid session returns 401 + SESSION_EXPIRED
            client._cookies["speakmate_session"] = "invalid-expired-token"
            expired = client.get("/api/account")
            self.assertEqual(expired.status_code, 401)
            self.assertEqual(expired.json()["error_code"], "SESSION_EXPIRED")

    def test_delete_active_conversation_clears_session_and_ai_rate_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client, _services = _make_test_client(
                Path(tmp),
                fb_responses=[
                    _fb_json("Reply 1"),
                    _fb_json("Reply 2"),
                    _fb_json("Guest 1"),
                    _fb_json("Guest 2"),
                ],
                speech_responses=['{"transcript": "Hello", "observations": []}'],
            )
            client.post(
                "/api/auth/register",
                headers=CSRF_HEADERS,
                json={
                    "username": "cleanup_user",
                    "display_name": "Cleanup",
                    "password": "Password123!",
                    "confirm_password": "Password123!",
                },
            )
            t1 = client.post(
                "/api/chat/turn",
                headers=CSRF_HEADERS,
                json={"message": "Hello world", "practice_mode": "Everyday Conversation", "history": []},
            )
            self.assertEqual(t1.status_code, 200)
            cid = t1.json()["conversation_id"]
            self.assertEqual(client.get("/api/auth/session").json()["active_conversation_id"], cid)

            # Deleting active conversation clears active_conversation_id in session
            d = client.delete(f"/api/conversations/{cid}", headers=CSRF_HEADERS)
            self.assertEqual(d.status_code, 200)
            restored = client.get("/api/auth/session").json()
            self.assertEqual(restored["active_conversation_id"], "")

            # Rate-limiting per session (chat & transcribe) returns 429 + Retry-After without logout
            prev_chat = os.environ.get("SPEAKMATE_CHAT_RPM")
            prev_tr = os.environ.get("SPEAKMATE_TRANSCRIBE_RPM")
            prev_guest = os.environ.get("SPEAKMATE_GUEST_GLOBAL_AI_RPM")
            try:
                os.environ["SPEAKMATE_CHAT_RPM"] = "2"
                os.environ["SPEAKMATE_TRANSCRIBE_RPM"] = "1"
                os.environ["SPEAKMATE_GUEST_GLOBAL_AI_RPM"] = "2"

                ok2 = client.post(
                    "/api/chat/turn",
                    headers=CSRF_HEADERS,
                    json={"message": "Turn 2", "practice_mode": "Everyday Conversation", "history": []},
                )
                self.assertEqual(ok2.status_code, 200)
                limited = client.post(
                    "/api/chat/turn",
                    headers=CSRF_HEADERS,
                    json={"message": "Turn 3", "practice_mode": "Everyday Conversation", "history": []},
                )
                self.assertEqual(limited.status_code, 429)
                self.assertEqual(limited.json()["error_code"], "RATE_LIMITED")
                self.assertIn("Retry-After", limited.headers)
                self.assertTrue(client.get("/api/auth/session").json()["authenticated"])

                wav = _wav_bytes()
                tr1 = client.post(
                    "/api/speech/transcribe",
                    headers=CSRF_HEADERS,
                    files={"file": ("clip.wav", wav, "audio/wav")},
                )
                self.assertEqual(tr1.status_code, 200)
                tr2 = client.post(
                    "/api/speech/transcribe",
                    headers=CSRF_HEADERS,
                    files={"file": ("clip.wav", wav, "audio/wav")},
                )
                self.assertEqual(tr2.status_code, 429)
                self.assertEqual(tr2.json()["error_code"], "RATE_LIMITED")

                # Guest global aggregate AI cap across separate guest sessions
                client.post("/api/auth/logout", headers=CSRF_HEADERS)
                client.post("/api/auth/guest", headers=CSRF_HEADERS)
                g1 = client.post(
                    "/api/chat/turn",
                    headers=CSRF_HEADERS,
                    json={"message": "Guest turn 1", "practice_mode": "Everyday Conversation", "history": []},
                )
                self.assertEqual(g1.status_code, 200)
                client.post("/api/auth/guest", headers=CSRF_HEADERS)
                g2 = client.post(
                    "/api/chat/turn",
                    headers=CSRF_HEADERS,
                    json={"message": "Guest turn 2", "practice_mode": "Everyday Conversation", "history": []},
                )
                self.assertEqual(g2.status_code, 200)
                client.post("/api/auth/guest", headers=CSRF_HEADERS)
                g3 = client.post(
                    "/api/chat/turn",
                    headers=CSRF_HEADERS,
                    json={"message": "Guest turn 3", "practice_mode": "Everyday Conversation", "history": []},
                )
                self.assertEqual(g3.status_code, 429)
                self.assertEqual(g3.json()["error_code"], "RATE_LIMITED")
            finally:
                for k, v in (
                    ("SPEAKMATE_CHAT_RPM", prev_chat),
                    ("SPEAKMATE_TRANSCRIBE_RPM", prev_tr),
                    ("SPEAKMATE_GUEST_GLOBAL_AI_RPM", prev_guest),
                ):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

            # Spoofed x-forwarded-proto from public IP is rejected
            from starlette.requests import Request
            from api.routes import is_https_request

            os.environ["SPEAKMATE_TRUST_PROXY_HEADERS"] = "1"
            try:
                spoof_req = Request(
                    {
                        "type": "http",
                        "method": "GET",
                        "path": "/api/auth/session",
                        "scheme": "http",
                        "client": ("8.8.8.8", 54321),
                        "headers": [(b"x-forwarded-proto", b"https")],
                    }
                )
                self.assertFalse(is_https_request(spoof_req))
            finally:
                os.environ.pop("SPEAKMATE_TRUST_PROXY_HEADERS", None)


if __name__ == "__main__":
    unittest.main()
