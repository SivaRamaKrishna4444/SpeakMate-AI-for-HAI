(() => {
  "use strict";

  const API = window.SpeakMateAPI;
  const Notify = window.SpeakMateNotify;
  const Theme = window.SpeakMateTheme;
  const AudioRec = window.SpeakMateAudio;
  const TTS = window.SpeakMateTTS;

  const state = {
    user: null,
    isAuthenticated: false,
    isGuest: false,
    modes: [],
    activeMode: "Everyday Conversation",
    activeConversationId: "",
    messages: [],
    turnEpoch: 0,
    voiceEpoch: 0,
    recordingId: null,
    transcribing: false,
    transcribeController: null,
    conversations: [],
    activeView: "practice",
    busy: false,
    inFlightController: null,
    pendingAction: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showBanner(el, msg, kind = "info") {
    if (!el) return;
    if (!msg) {
      el.className = "banner hidden";
      el.textContent = "";
      return;
    }
    el.className = `banner ${kind === "error" ? "banner-error" : kind === "success" ? "banner-success" : ""}`;
    el.textContent = msg;
  }

  function safeErrorMessage(err, fallback = "Something went wrong. Please try again.") {
    const raw = String((err && err.message) || err || "").trim();
    if (!raw) return fallback;
    if (/traceback|sqlite3\.|integrityerror|operationalerror|syntaxerror|typeerror/i.test(raw)) {
      return fallback;
    }
    return raw.length > 220 ? `${raw.slice(0, 217)}...` : raw;
  }

  function setFieldError(inputId, errId, msg) {
    const inputEl = $(inputId);
    const errEl = $(errId);
    if (errEl) errEl.textContent = msg || "";
    if (inputEl) inputEl.classList.toggle("input-invalid", Boolean(msg));
  }

  function clearFieldErrors(pairs) {
    for (const [inputId, errId] of pairs) {
      setFieldError(inputId, errId, "");
    }
  }

  function openConfirmDialog({ title, message, confirmLabel = "Confirm", danger = true }) {
    return new Promise((resolve) => {
      const dlg = $("confirm-dialog");
      const okBtn = $("confirm-dialog-ok");
      const cancelBtn = $("confirm-dialog-cancel");
      $("confirm-dialog-title").textContent = title || "Confirm Action";
      $("confirm-dialog-message").textContent = message || "";
      okBtn.textContent = confirmLabel;
      okBtn.className = `btn btn-sm ${danger ? "btn-danger" : "btn-primary"}`;

      let settled = false;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        okBtn.removeEventListener("click", onOk);
        cancelBtn.removeEventListener("click", onCancel);
        dlg.removeEventListener("cancel", onCancel);
        if (dlg.open) dlg.close();
        resolve(val);
      };
      const onOk = () => finish(true);
      const onCancel = (e) => {
        if (e && e.type === "cancel") e.preventDefault();
        finish(false);
      };
      okBtn.addEventListener("click", onOk);
      cancelBtn.addEventListener("click", onCancel);
      dlg.addEventListener("cancel", onCancel);
      dlg.showModal();
      cancelBtn.focus();
    });
  }

  function openRenameDialog(currentTitle) {
    return new Promise((resolve) => {
      const dlg = $("rename-dialog");
      const form = $("rename-dialog-form");
      const input = $("rename-dialog-input");
      const cancelBtn = $("rename-dialog-cancel");
      input.value = currentTitle || "";
      setFieldError("rename-dialog-input", "rename-dialog-err", "");

      let settled = false;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        form.removeEventListener("submit", onSubmit);
        cancelBtn.removeEventListener("click", onCancel);
        dlg.removeEventListener("cancel", onCancel);
        if (dlg.open) dlg.close();
        resolve(val);
      };
      const onSubmit = (e) => {
        e.preventDefault();
        const trimmed = input.value.trim();
        if (!trimmed) {
          setFieldError("rename-dialog-input", "rename-dialog-err", "Please enter a conversation title.");
          input.focus();
          return;
        }
        finish(trimmed);
      };
      const onCancel = (e) => {
        if (e && e.type === "cancel") e.preventDefault();
        finish(null);
      };
      form.addEventListener("submit", onSubmit);
      cancelBtn.addEventListener("click", onCancel);
      dlg.addEventListener("cancel", onCancel);
      dlg.showModal();
      input.focus();
      input.select();
    });
  }

  function openMemoryEditDialog(item) {
    return new Promise((resolve) => {
      const dlg = $("memory-edit-dialog");
      const form = $("memory-edit-form");
      const catEl = $("memory-edit-cat");
      const factEl = $("memory-edit-fact");
      const cancelBtn = $("memory-edit-cancel");
      catEl.value = item.category || "hobby";
      factEl.value = item.fact_text || "";
      setFieldError("memory-edit-fact", "memory-edit-err", "");

      let settled = false;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        form.removeEventListener("submit", onSubmit);
        cancelBtn.removeEventListener("click", onCancel);
        dlg.removeEventListener("cancel", onCancel);
        if (dlg.open) dlg.close();
        resolve(val);
      };
      const onSubmit = (e) => {
        e.preventDefault();
        const trimmed = factEl.value.trim();
        if (!trimmed) {
          setFieldError("memory-edit-fact", "memory-edit-err", "Please enter a non-sensitive fact.");
          factEl.focus();
          return;
        }
        finish({ category: catEl.value, fact_text: trimmed });
      };
      const onCancel = (e) => {
        if (e && e.type === "cancel") e.preventDefault();
        finish(null);
      };
      form.addEventListener("submit", onSubmit);
      cancelBtn.addEventListener("click", onCancel);
      dlg.addEventListener("cancel", onCancel);
      dlg.showModal();
      factEl.focus();
      factEl.select();
    });
  }

  function handleSessionExpired() {
    if (!state.isAuthenticated && !state.isGuest) return;
    abortInFlight();
    TTS.stop();
    clearComposerInputs();
    state.user = null;
    state.isAuthenticated = false;
    state.isGuest = false;
    state.messages = [];
    state.conversations = [];
    $("workspace-view").classList.add("hidden");
    $("auth-view").classList.remove("hidden");
    showBanner($("auth-banner"), "Your session has expired. Please log in again.", "error");
    Notify.warning("Your session has expired. Please log in again.", {
      title: "Session Expired",
      key: "session-expired",
    });
  }

  function formatTimer(sec) {
    const s = Math.max(0, Math.min(60, Number(sec) || 0));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${mm}:${ss} / 01:00`;
  }

  function autoResizeComposer() {
    const el = $("message-input");
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(140, Math.max(36, el.scrollHeight))}px`;
  }

  function hasUnsentDraft() {
    const msg = ($("message-input")?.value || "").trim();
    return Boolean(msg || AudioRec.getBlob() || AudioRec.isRecording() || state.recordingId);
  }

  function clearComposerInputs() {
    state.voiceEpoch += 1;
    if (state.transcribeController) {
      try {
        state.transcribeController.abort();
      } catch (_e) {}
      state.transcribeController = null;
    }
    state.transcribing = false;
    $("message-input").value = "";
    autoResizeComposer();
    AudioRec.clear();
    state.recordingId = null;
    $("rec-timer").textContent = formatTimer(0);
    $("rec-timer").classList.remove("recording");
    $("rec-timer").classList.add("hidden");
    $("rec-waveform").classList.add("hidden");
    $("mic-record-btn").classList.remove("hidden");
    $("mic-stop-btn").classList.add("hidden");
    $("transcribe-btn").textContent = "Retry Transcription";
    $("transcribe-btn").classList.add("hidden");
    $("transcribe-btn").disabled = true;
    $("clear-rec-btn").classList.add("hidden");
    $("clear-rec-btn").disabled = true;
    $("voice-status").textContent = "";
    $("composer-status-row").classList.add("hidden");
    updateSendButtons();
  }

  function abortInFlight() {
    state.voiceEpoch += 1;
    if (state.transcribeController) {
      try {
        state.transcribeController.abort();
      } catch (_e) {}
      state.transcribeController = null;
    }
    state.transcribing = false;
    if (state.inFlightController) {
      try {
        state.inFlightController.abort();
      } catch (_e) {}
      state.inFlightController = null;
    }
    state.busy = false;
    updateSendButtons();
  }

  function updateSendButtons() {
    const locked = state.busy || state.transcribing;
    $("send-text-btn").disabled = locked;
    $("mic-record-btn").disabled = locked;
    $("transcribe-btn").disabled = locked || !AudioRec.getBlob();
  }

  function setMobilePracticeTab(tab) {
    const next = tab === "feedback" ? "feedback" : "chat";
    $("view-practice").dataset.mobileTab = next;
    $("mobile-tab-chat").classList.toggle("active", next === "chat");
    $("mobile-tab-chat").setAttribute("aria-selected", next === "chat" ? "true" : "false");
    $("mobile-tab-feedback").classList.toggle("active", next === "feedback");
    $("mobile-tab-feedback").setAttribute("aria-selected", next === "feedback" ? "true" : "false");
  }

  function setSidebarOpenMobile(open) {
    $("sidebar").classList.toggle("collapsed", !open);
    if (window.innerWidth <= 768) {
      $("sidebar-backdrop").classList.toggle("hidden", !open);
    } else {
      $("sidebar-backdrop").classList.add("hidden");
    }
  }

  function setView(viewName) {
    state.activeView = viewName;
    for (const v of ["practice", "progress", "memory", "account", "settings"]) {
      $(`view-${v}`).classList.toggle("hidden", v !== viewName);
    }
    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    if (window.innerWidth <= 768) {
      setSidebarOpenMobile(false);
    }
    TTS.stop();
    if (viewName === "progress") loadProgress();
    if (viewName === "memory") loadMemory();
    if (viewName === "account") loadAccount();
  }

  function getInitials(name) {
    const parts = String(name || "?")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
    if (!parts.length) return "?";
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }

  function updateAccountChip() {
    if (state.isAuthenticated && state.user) {
      $("sidebar-avatar").textContent = getInitials(state.user.display_name || state.user.username);
      $("account-chip").innerHTML = `<strong>${escapeHtml(state.user.display_name)}</strong><div style="color:var(--sm-muted);">@${escapeHtml(state.user.username)}</div>`;
    } else {
      $("sidebar-avatar").textContent = "G";
      $("account-chip").innerHTML = `<strong>Guest Mode</strong><div style="color:var(--sm-muted);">Temporary RAM session</div>`;
    }
  }

  function renderModes() {
    const container = $("mode-list");
    container.innerHTML = "";
    for (const m of state.modes) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill-btn ${m.name === state.activeMode ? "active" : ""}`;
      btn.textContent = m.name;
      btn.addEventListener("click", () => {
        if (m.name === state.activeMode && state.activeView === "practice") return;
        guardUnsent(() => switchMode(m.name), `switch to ${m.name}`);
      });
      container.appendChild(btn);
    }
    const activeObj = state.modes.find((m) => m.name === state.activeMode);
    $("topbar-mode-badge").textContent = state.activeMode;
    $("topbar-mode-desc").textContent = activeObj ? activeObj.description : "";
  }

  function renderMessages() {
    const box = $("chat-messages");
    box.innerHTML = "";
    for (const m of state.messages) {
      const row = document.createElement("div");
      row.className = `msg-row ${m.role === "user" ? "user" : "assistant"}`;
      const role = document.createElement("div");
      role.className = "msg-role";
      role.textContent = m.role === "user" ? "You" : "SpeakMate AI";
      const bubble = document.createElement("div");
      bubble.className = "msg-bubble";
      bubble.textContent = m.content || "";
      row.appendChild(role);
      row.appendChild(bubble);
      box.appendChild(row);
    }
    box.scrollTop = box.scrollHeight;
    const lastBot = [...state.messages].reverse().find((m) => m.role === "assistant");
    TTS.setLatestText(lastBot ? lastBot.content : "");
  }

  function renderFeedback(fb, speechMetrics, pronunciation) {
    const gCard = $("fb-grammar-card");
    const vCard = $("fb-vocab-card");
    const sCard = $("fb-speech-card");
    const iCard = $("fb-improvement-card");
    const pCard = $("fb-pronunciation-card");

    if (!fb) {
      gCard.innerHTML = `<h3 class="card-title">A. Grammar Correction</h3><p class="muted-empty">Submit a spoken or typed message to see grammar feedback.</p>`;
      vCard.innerHTML = `<h3 class="card-title">B. Vocabulary Suggestions</h3><p class="muted-empty">Submit a message to see vocabulary suggestions.</p>`;
      sCard.classList.add("hidden");
      iCard.innerHTML = `<h3 class="card-title">D. Speaking Improvement</h3><p class="muted-empty">Submit a message to see fluency tips and exercises.</p>`;
      pCard.classList.add("hidden");
      return;
    }

    const corrections = fb.grammar_corrections || [];
    let gHtml = `<h3 class="card-title">A. Grammar Correction</h3>`;
    if (corrections.length) {
      gHtml += corrections
        .map(
          (c) => `<div class="correction-item">
            <div><span class="correction-orig">${escapeHtml(c.original)}</span> &rarr; <span class="correction-fix">${escapeHtml(c.corrected)}</span></div>
            <div style="color:var(--sm-muted);margin-top:2px;">${escapeHtml(c.explanation)}</div>
          </div>`
        )
        .join("");
    } else {
      gHtml += `<p class="muted-empty">No grammar errors detected in this turn.</p>`;
    }
    if (fb.corrected_sentence) {
      gHtml += `<div style="font-size:0.88em;margin-top:6px;"><strong>Natural phrasing:</strong> ${escapeHtml(fb.corrected_sentence)}</div>`;
    }
    gCard.innerHTML = gHtml;

    const vocabs = fb.vocabulary_suggestions || [];
    let vHtml = `<h3 class="card-title">B. Vocabulary Suggestions</h3>`;
    if (vocabs.length) {
      vHtml += vocabs
        .map(
          (v) => `<div class="correction-item">
            <strong>${escapeHtml(v.suggested_word || v.word)}</strong>
            ${v.original_word ? `<span style="color:var(--sm-muted);"> (instead of "${escapeHtml(v.original_word)}")</span>` : ""}
            <div style="color:var(--sm-muted);margin-top:2px;">${escapeHtml(v.meaning || v.reason || "")}</div>
            ${v.example ? `<div style="margin-top:3px;font-style:italic;">"${escapeHtml(v.example)}"</div>` : ""}
          </div>`
        )
        .join("");
    } else {
      vHtml += `<p class="muted-empty">Your vocabulary fit this message well.</p>`;
    }
    vCard.innerHTML = vHtml;

    if (speechMetrics) {
      sCard.classList.remove("hidden");
      const ac = speechMetrics.acoustic_analysis || {};
      const dur = speechMetrics.duration_seconds ?? ac.recording_duration_seconds;
      const wpm = speechMetrics.estimated_wpm;
      $("fb-speech-body").innerHTML = `
        <div style="font-size:0.88em;display:grid;gap:4px;">
          <div><strong>Words:</strong> ${escapeHtml(speechMetrics.word_count ?? 0)}</div>
          <div><strong>Duration:</strong> ${dur != null ? `${Number(dur).toFixed(2)} s` : "Unavailable"}</div>
          <div><strong>Est. Speed:</strong> ${wpm != null ? `${Number(wpm).toFixed(1)} WPM` : "Unavailable"}</div>
          <div><strong>Fillers:</strong> ${escapeHtml(speechMetrics.filler_count ?? 0)}</div>
          <div><strong>Repetitions:</strong> ${escapeHtml(speechMetrics.repetition_events ?? 0)}</div>
          ${ac.available ? `<div><strong>Active Speech:</strong> ${Number(ac.active_speech_duration_seconds || 0).toFixed(2)} s | <strong>Pauses (&ge;0.4s):</strong> ${escapeHtml(ac.internal_pause_count ?? 0)}</div>` : ""}
        </div>`;
    } else {
      sCard.classList.add("hidden");
    }

    const tips = fb.fluency_tips || [];
    let iHtml = `<h3 class="card-title">D. Speaking Improvement</h3>`;
    if (tips.length) {
      iHtml += `<ul style="margin:0 0 8px 18px;padding:0;font-size:0.88em;">${tips.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}</ul>`;
    }
    if (fb.personalized_exercise) {
      iHtml += `<div style="font-size:0.88em;margin-bottom:6px;"><strong>Practice Exercise:</strong> ${escapeHtml(fb.personalized_exercise)}</div>`;
    }
    if (fb.encouragement) {
      iHtml += `<div style="font-size:0.86em;color:var(--sm-accent);font-weight:500;">${escapeHtml(fb.encouragement)}</div>`;
    }
    iCard.innerHTML = iHtml;

    if (pronunciation && (pronunciation.observations_available || (pronunciation.observations || []).length)) {
      pCard.classList.remove("hidden");
      const obs = (pronunciation.observations || []).map((o) => `<li>${escapeHtml(o)}</li>`).join("");
      const words = (pronunciation.difficult_words_or_sounds || []).join(", ");
      $("fb-pronunciation-body").innerHTML = `
        <div style="font-size:0.88em;">
          ${obs ? `<ul style="margin:0 0 6px 18px;padding:0;">${obs}</ul>` : ""}
          ${words ? `<div><strong>Focus words/sounds:</strong> ${escapeHtml(words)}</div>` : ""}
          ${pronunciation.pronunciation_exercise ? `<div style="margin-top:4px;"><strong>Drill:</strong> ${escapeHtml(pronunciation.pronunciation_exercise)}</div>` : ""}
        </div>`;
    } else {
      pCard.classList.add("hidden");
    }
  }

  function renderPendingMemory(pending) {
    const bar = $("pending-memory-bar");
    if (!pending) {
      bar.classList.add("hidden");
      $("pending-memory-text").textContent = "";
      return;
    }
    bar.classList.remove("hidden");
    $("pending-memory-text").textContent = pending.prompt_text.replace(/\*\*/g, "");
  }

  function renderHistory() {
    const list = $("history-list");
    list.innerHTML = "";
    if (state.isGuest) {
      list.innerHTML = `<p class="muted-empty" style="padding:6px;">Guest chats are temporary and not saved.</p>`;
      return;
    }
    if (!state.conversations.length) {
      list.innerHTML = `<p class="muted-empty" style="padding:6px;">No saved conversations yet.</p>`;
      return;
    }
    for (const c of state.conversations) {
      const row = document.createElement("div");
      row.className = `history-item ${c.conversation_id === state.activeConversationId ? "active" : ""}`;

      const titleBtn = document.createElement("button");
      titleBtn.type = "button";
      titleBtn.className = "history-title-btn";
      titleBtn.innerHTML = `<span class="history-title">${escapeHtml(c.title)}</span><span class="history-meta">${escapeHtml(c.practice_mode)} &middot; ${escapeHtml(c.turn_count)} turn(s)</span>`;
      titleBtn.addEventListener("click", () => {
        guardUnsent(() => resumeConversation(c.conversation_id), "resume saved conversation");
      });

      const actions = document.createElement("div");
      actions.className = "history-actions";

      const renBtn = document.createElement("button");
      renBtn.type = "button";
      renBtn.className = "btn btn-ghost btn-sm";
      renBtn.title = "Rename";
      renBtn.textContent = "Edit";
      renBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const nextTitle = await openRenameDialog(c.title);
        if (nextTitle === null) return;
        try {
          await API.renameConversation(c.conversation_id, nextTitle);
          await refreshHistory();
          Notify.success("Conversation renamed.");
        } catch (err) {
          Notify.error(safeErrorMessage(err, "Could not rename conversation."));
        }
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-ghost btn-sm";
      delBtn.title = "Delete";
      delBtn.textContent = "Del";
      delBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const confirmed = await openConfirmDialog({
          title: "Delete Conversation",
          message: `Permanently delete "${c.title}"? This cannot be undone.`,
          confirmLabel: "Delete",
          danger: true,
        });
        if (!confirmed) return;
        try {
          await API.deleteConversation(c.conversation_id);
          if (state.activeConversationId === c.conversation_id) {
            await startNewChat(state.activeMode);
          }
          await refreshHistory();
          Notify.success("Conversation deleted.");
        } catch (err) {
          Notify.error(safeErrorMessage(err, "Could not delete conversation."));
        }
      });

      actions.appendChild(renBtn);
      actions.appendChild(delBtn);
      row.appendChild(titleBtn);
      row.appendChild(actions);
      list.appendChild(row);
    }
  }

  async function refreshHistory() {
    if (!state.isAuthenticated) {
      state.conversations = [];
      renderHistory();
      return;
    }
    try {
      const res = await API.listConversations();
      state.conversations = res.conversations || [];
      renderHistory();
    } catch (_e) {}
  }

  async function guardUnsent(actionFn, label) {
    if (!hasUnsentDraft()) {
      actionFn();
      return;
    }
    const ok = await openConfirmDialog({
      title: "Unsaved Draft",
      message: `You have an unsent message, transcript, or recording. Discard it and ${label}?`,
      confirmLabel: "Discard & Switch",
      danger: true,
    });
    if (ok) {
      actionFn();
    }
  }

  const DEFAULT_MODES_FALLBACK = [
    { name: "Everyday Conversation", description: "Casual daily English conversation." },
    { name: "Job Interview", description: "Structured interview questions and answers." },
    { name: "Travel English", description: "Practical airport, hotel, and direction scenarios." },
    { name: "Presentation Practice", description: "Clear, structured speaking and delivery." },
    { name: "Group Discussion", description: "Expressing and defending viewpoints clearly." },
  ];

  async function loadWorkspaceData() {
    showBanner($("workspace-init-error"), "");
    $("workspace-init-error").classList.add("hidden");
    try {
      const m = await API.getModes();
      state.modes = m.modes && m.modes.length ? m.modes : DEFAULT_MODES_FALLBACK;
      renderModes();
      await refreshHistory();
    } catch (err) {
      if (!state.modes.length) {
        state.modes = DEFAULT_MODES_FALLBACK;
        renderModes();
      }
      const msg = `Workspace initialization failed: ${safeErrorMessage(err)}`;
      $("workspace-init-error-text").textContent = msg;
      $("workspace-init-error").classList.remove("hidden");
      Notify.error(msg, { title: "Workspace Error", key: "workspace-init-error" });
    }
  }

  async function enterWorkspace(sessionData) {
    state.user = sessionData.user;
    state.isAuthenticated = Boolean(sessionData.authenticated);
    state.isGuest = Boolean(sessionData.is_guest);
    state.activeMode = sessionData.active_mode || "Everyday Conversation";
    state.activeConversationId = sessionData.active_conversation_id || "";
    state.messages = sessionData.messages || [];
    state.turnEpoch = sessionData.turn_epoch || 0;

    $("auth-view").classList.add("hidden");
    $("workspace-view").classList.remove("hidden");
    updateAccountChip();

    if (!state.modes.length) state.modes = DEFAULT_MODES_FALLBACK;
    renderModes();
    renderMessages();
    const lf = sessionData.latest_feedback || null;
    renderFeedback(lf, lf ? lf.speech_metrics : null, lf ? lf.pronunciation : null);
    renderPendingMemory(null);
    clearComposerInputs();
    setView("practice");
    await loadWorkspaceData();
  }

  async function startNewChat(modeName) {
    abortInFlight();
    TTS.stop();
    clearComposerInputs();
    try {
      const res = await API.newChat(modeName || state.activeMode);
      state.activeMode = res.practice_mode;
      state.activeConversationId = "";
      state.messages = res.messages || [];
      state.turnEpoch = res.turn_epoch;
      renderModes();
      renderMessages();
      renderFeedback(null, null, null);
      renderHistory();
      setView("practice");
    } catch (err) {
      Notify.error(safeErrorMessage(err, "Could not start a new conversation."));
    }
  }

  async function switchMode(modeName) {
    abortInFlight();
    TTS.stop();
    clearComposerInputs();
    try {
      const res = await API.switchMode(modeName);
      state.activeMode = res.practice_mode;
      state.activeConversationId = "";
      state.messages = res.messages || [];
      state.turnEpoch = res.turn_epoch;
      renderModes();
      renderMessages();
      renderFeedback(null, null, null);
      renderHistory();
      setView("practice");
    } catch (err) {
      Notify.error(safeErrorMessage(err, "Could not switch practice mode."));
    }
  }

  async function resumeConversation(id) {
    abortInFlight();
    TTS.stop();
    clearComposerInputs();
    try {
      const res = await API.resumeConversation(id);
      state.activeMode = res.conversation.practice_mode;
      state.activeConversationId = res.conversation.conversation_id;
      state.messages = res.messages || [];
      state.turnEpoch = res.turn_epoch;
      renderModes();
      renderMessages();
      const lf = res.latest_feedback || null;
      renderFeedback(lf, lf ? lf.speech_metrics : null, lf ? lf.pronunciation : null);
      renderHistory();
      setView("practice");
    } catch (err) {
      Notify.error(safeErrorMessage(err, "Could not resume conversation."));
    }
  }

  async function submitTurn(text, recordingId = null) {
    const cleaned = String(text || "").trim();
    if (!cleaned || state.busy || state.transcribing) return;
    showBanner($("practice-banner"), "");
    state.busy = true;
    updateSendButtons();
    if (recordingId) {
      $("voice-status").textContent = "Thinking...";
    }

    const controller = new AbortController();
    state.inFlightController = controller;
    const sentEpoch = state.turnEpoch;
    const historyBefore = [...state.messages];

    state.messages.push({ role: "user", content: cleaned });
    renderMessages();

    try {
      const res = await API.sendTurn(
        {
          message: cleaned,
          practice_mode: state.activeMode,
          history: historyBefore,
          conversation_id: state.activeConversationId || null,
          recording_id: recordingId,
          expected_epoch: sentEpoch,
        },
        controller.signal
      );
      if (state.turnEpoch !== sentEpoch) return;
      state.activeConversationId = res.conversation_id || state.activeConversationId;
      state.messages.push({ role: "assistant", content: res.reply });
      renderMessages();
      renderFeedback(res.feedback, res.speech_metrics, res.pronunciation);
      renderPendingMemory(res.pending_memory);
      if (res.auto_save_notice) {
        Notify.success(res.auto_save_notice, "Memory Saved");
      }
      if (recordingId) {
        $("message-input").value = "";
        autoResizeComposer();
        state.recordingId = null;
        AudioRec.clear();
        $("rec-timer").textContent = formatTimer(0);
        $("rec-timer").classList.add("hidden");
        $("rec-waveform").classList.add("hidden");
        $("transcribe-btn").classList.add("hidden");
        $("transcribe-btn").disabled = true;
        $("clear-rec-btn").classList.add("hidden");
        $("clear-rec-btn").disabled = true;
        $("voice-status").textContent = "";
        $("composer-status-row").classList.add("hidden");
      } else {
        $("message-input").value = "";
        autoResizeComposer();
      }
      if ($("auto-speak-chk").checked) {
        TTS.speak(res.reply, $("tts-speed-slider").value);
      }
      await refreshHistory();
    } catch (err) {
      if (err.name !== "AbortError") {
        state.messages = historyBefore;
        renderMessages();
        Notify.error(safeErrorMessage(err, "Could not send your message."), "Practice Error");
      }
    } finally {
      state.inFlightController = null;
      state.busy = false;
      updateSendButtons();
    }
  }

  async function loadProgress() {
    const container = $("progress-content");
    container.innerHTML = `<p class="muted-empty">Loading progress...</p>`;
    try {
      const res = await API.getProgress();
      if (res.is_guest || !res.summary) {
        container.innerHTML = `<div class="card"><p class="muted-empty">Guest mode uses a temporary session only. Create a student account or log in to track your practice over time.</p></div>`;
        return;
      }
      const s = res.summary;
      if (!s.total_turns) {
        container.innerHTML = `<div class="card"><p class="muted-empty">No saved practice turns yet. Complete at least one typed or spoken turn to populate your progress metrics.</p></div>`;
        return;
      }
      const maxTurns = Math.max(...(s.mode_activity_rows || []).map((r) => Number(r[4]) || 0), 1);
      const kpis = [
        ["Completed Sessions", s.total_completed_sessions],
        ["Total Turns", `${s.total_turns} (${s.total_typed_turns}T / ${s.total_spoken_turns}S)`],
        ["Recorded Speech", s.total_recorded_speaking_duration_s != null ? `${s.total_recorded_speaking_duration_s.toFixed(2)} s` : "Unavailable"],
        ["Active Speech", s.total_active_speech_duration_s != null ? `${s.total_active_speech_duration_s.toFixed(2)} s` : "Unavailable"],
        ["Est. Avg Speed", s.estimated_average_wpm != null ? `${s.estimated_average_wpm.toFixed(1)} WPM` : "Unavailable"],
        ["Spoken Fillers", s.total_filler_count != null ? `${s.total_filler_count}` : "Unavailable"],
        ["Internal Pauses", s.total_internal_pauses != null ? `${s.total_internal_pauses}` : "Unavailable"],
      ];
      const kpiHtml = kpis
        .map(([l, v]) => `<div class="kpi-card"><div class="kpi-label">${escapeHtml(l)}</div><div class="kpi-value">${escapeHtml(v)}</div></div>`)
        .join("");

      const chartHtml = (s.mode_activity_rows || [])
        .map((r) => {
          const pct = Math.round(((Number(r[4]) || 0) / maxTurns) * 100);
          return `<div class="chart-row">
            <strong>${escapeHtml(r[0])}</strong>
            <div class="chart-track"><div class="chart-fill" style="width:${pct}%"></div></div>
            <span>${escapeHtml(r[4])} turn(s) (${escapeHtml(r[1])} sess)</span>
          </div>`;
        })
        .join("");

      const grammarRows = (s.grammar_pattern_rows || [])
        .map((r) => `<tr><td>${escapeHtml(r[0])}</td><td>${escapeHtml(r[1])}</td><td>${escapeHtml(r[2])}</td><td>${escapeHtml(r[3])}</td></tr>`)
        .join("");

      const vocabRows = (s.vocab_rows || [])
        .map((r) => `<tr><td>${escapeHtml(r[0])}</td><td>${escapeHtml(r[1])}</td><td>${escapeHtml(r[2])}</td><td>${escapeHtml(r[3])}</td></tr>`)
        .join("");

      container.innerHTML = `
        <div class="kpi-grid">${kpiHtml}</div>
        <div class="card"><h3 class="card-title">Practice Activity by Mode</h3>${chartHtml}</div>
        <div class="card"><h3 class="card-title">Recurring Grammar Patterns</h3>
          ${grammarRows ? `<table class="data-table"><thead><tr><th>Observed</th><th>Correction</th><th>Count</th><th>Explanation</th></tr></thead><tbody>${grammarRows}</tbody></table>` : `<p class="muted-empty">No recurring grammar patterns recorded yet.</p>`}
        </div>
        <div class="card"><h3 class="card-title">Suggested Vocabulary</h3>
          ${vocabRows ? `<table class="data-table"><thead><tr><th>Word</th><th>Instead of</th><th>Meaning</th><th>Count</th></tr></thead><tbody>${vocabRows}</tbody></table>` : `<p class="muted-empty">No vocabulary suggestions recorded yet.</p>`}
        </div>`;
    } catch (err) {
      const msg = safeErrorMessage(err, "Could not load progress.");
      container.innerHTML = `<div class="banner banner-error">${escapeHtml(msg)}</div>`;
      Notify.error(msg, "Progress Error");
    }
  }

  async function loadMemory() {
    showBanner($("memory-banner"), "");
    try {
      const res = await API.getMemory();
      const modes = [
        ["ask_before_saving", "Ask Before Saving (Default)"],
        ["smart_auto_save", "Smart Auto-Save"],
        ["off", "Personal Memory Off"],
      ];
      const chips = $("memory-mode-chips");
      chips.innerHTML = "";
      for (const [val, label] of modes) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `choice-chip ${res.memory_mode === val ? "active" : ""}`;
        btn.textContent = label;
        btn.addEventListener("click", async () => {
          try {
            await API.updateMemorySettings({ memory_mode: val });
            await loadMemory();
            Notify.success(`Memory mode set to ${label}.`);
          } catch (err) {
            Notify.error(safeErrorMessage(err, "Could not update memory mode."));
          }
        });
        chips.appendChild(btn);
      }
      $("memory-mode-status").textContent = `Current mode: ${res.memory_mode_label} (${res.enabled ? "Active across chats & modes" : "Paused"})`;

      const wrap = $("memory-table-wrap");
      const items = res.items || [];
      if (!items.length) {
        wrap.innerHTML = `<p class="muted-empty">No personal memories saved yet.</p>`;
        return;
      }
      const table = document.createElement("table");
      table.className = "data-table";
      table.innerHTML = `<thead><tr><th>Category</th><th>Fact</th><th>Status</th><th>Actions</th></tr></thead>`;
      const tbody = document.createElement("tbody");
      for (const item of items) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${escapeHtml(item.category_label)}</td><td>${escapeHtml(item.fact_text)}</td><td>${escapeHtml(item.status)}</td><td></td>`;
        const tdAct = tr.lastElementChild;
        if (item.status !== "approved") {
          const appBtn = document.createElement("button");
          appBtn.type = "button";
          appBtn.className = "btn btn-primary btn-sm";
          appBtn.textContent = "Approve";
          appBtn.style.marginRight = "6px";
          appBtn.addEventListener("click", async () => {
            try {
              await API.approveMemory(item.memory_id);
              await loadMemory();
              Notify.success("Memory approved.");
            } catch (err) {
              Notify.error(safeErrorMessage(err, "Could not approve memory."));
            }
          });
          tdAct.appendChild(appBtn);
        }
        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "btn btn-sm";
        editBtn.textContent = "Edit";
        editBtn.style.marginRight = "6px";
        editBtn.addEventListener("click", async () => {
          const edited = await openMemoryEditDialog(item);
          if (!edited) return;
          try {
            await API.editMemory(item.memory_id, {
              category: edited.category,
              fact_text: edited.fact_text,
              approve: item.status === "approved",
            });
            await loadMemory();
            Notify.success("Memory updated.");
          } catch (err) {
            Notify.error(safeErrorMessage(err, "Could not update memory."));
          }
        });
        tdAct.appendChild(editBtn);
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-danger btn-sm";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          const ok = await openConfirmDialog({
            title: "Delete Memory",
            message: `Delete saved memory "${item.fact_text}"?`,
            confirmLabel: "Delete",
            danger: true,
          });
          if (!ok) return;
          try {
            await API.deleteMemory(item.memory_id);
            await loadMemory();
            Notify.success("Memory deleted.");
          } catch (err) {
            Notify.error(safeErrorMessage(err, "Could not delete memory."));
          }
        });
        tdAct.appendChild(delBtn);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      wrap.innerHTML = "";
      wrap.appendChild(table);
    } catch (err) {
      Notify.error(safeErrorMessage(err, "Could not load memories."));
    }
  }

  function renderSettings() {
    const cur = Theme.getCurrent();
    const renderChips = (containerId, items, activeVal, onSelect, swatchMap = null) => {
      const el = $(containerId);
      el.innerHTML = "";
      for (const name of items) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `choice-chip ${name === activeVal ? "active" : ""}`;
        if (swatchMap && swatchMap[name]) {
          const sw = document.createElement("span");
          sw.className = "swatch";
          sw.style.background = swatchMap[name][0];
          btn.appendChild(sw);
        }
        const txt = document.createElement("span");
        txt.textContent = name;
        btn.appendChild(txt);
        btn.addEventListener("click", () => {
          onSelect(name);
          renderSettings();
        });
        el.appendChild(btn);
      }
    };

    renderChips("theme-chips", Theme.THEMES, cur.theme, (theme) =>
      Theme.save(Object.assign(Theme.getCurrent(), { theme }))
    );
    renderChips(
      "accent-chips",
      Object.keys(Theme.ACCENTS),
      cur.accent,
      (accent) => Theme.save(Object.assign(Theme.getCurrent(), { accent })),
      Theme.ACCENTS
    );
    renderChips("font-chips", Object.keys(Theme.FONTS), cur.font, (font) =>
      Theme.save(Object.assign(Theme.getCurrent(), { font }))
    );
    $("text-size-slider").value = cur.textSize;
    $("text-size-val").textContent = `${cur.textSize}px`;
    $("appearance-status").textContent = `Active: ${cur.theme} theme · ${cur.accent} · ${cur.font} · ${cur.textSize}px (saved locally in this browser).`;
  }

  async function loadAccount() {
    showBanner($("account-banner"), "");
    if (!state.isAuthenticated) {
      $("account-guest-notice").classList.remove("hidden");
      $("account-manage-wrap").classList.add("hidden");
      return;
    }
    $("account-guest-notice").classList.add("hidden");
    $("account-manage-wrap").classList.remove("hidden");
    try {
      const prof = await API.getAccount();
      $("account-avatar-lg").textContent = getInitials(prof.display_name || prof.username);
      $("account-profile-name").textContent = prof.display_name;
      $("account-profile-handle").textContent = `@${prof.username}`;
      const joined = prof.created_at ? String(prof.created_at).slice(0, 10) : "N/A";
      $("account-profile-meta").textContent = `Member since ${joined} · Account ID ${prof.user_id.slice(0, 8)}...`;
      $("acct-display-input").value = prof.display_name || "";
      $("acct-username-input").value = prof.username || "";
      $("acct-username-pw").value = "";
      $("acct-cur-pw").value = "";
      $("acct-new-pw").value = "";
      $("acct-confirm-pw").value = "";
    } catch (err) {
      Notify.error(safeErrorMessage(err, "Could not load account details."));
    }
  }

  function bindEvents() {
    // Password visibility toggles
    document.querySelectorAll("[data-toggle-pw]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const input = $(btn.dataset.togglePw);
        const show = input.type === "password";
        input.type = show ? "text" : "password";
        btn.textContent = show ? "Hide" : "Show";
      });
    });

    // Auth switch (Login <-> Create Account)
    $("show-register-btn").addEventListener("click", () => {
      $("login-form").classList.add("hidden");
      $("register-form").classList.remove("hidden");
      $("auth-form-title").textContent = "Create your account";
      $("auth-form-subtitle").textContent = "Start practicing English with saved progress and memory.";
      showBanner($("auth-banner"), "");
    });
    $("show-login-btn").addEventListener("click", () => {
      $("register-form").classList.add("hidden");
      $("login-form").classList.remove("hidden");
      $("auth-form-title").textContent = "Welcome back";
      $("auth-form-subtitle").textContent = "Sign in to continue your English practice.";
      showBanner($("auth-banner"), "");
    });

    $("retry-init-btn").addEventListener("click", loadWorkspaceData);

    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showBanner($("auth-banner"), "");
      let res = null;
      try {
        res = await API.login({
          username: $("login-username").value,
          password: $("login-password").value,
        });
        $("login-password").value = "";
      } catch (err) {
        showBanner($("auth-banner"), err.message, "error");
        return;
      }
      await enterWorkspace(res);
    });

    $("register-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showBanner($("auth-banner"), "");
      const regFields = [
        ["reg-username", "reg-username-err"],
        ["reg-display", "reg-display-err"],
        ["reg-password", "reg-password-err"],
        ["reg-confirm", "reg-confirm-err"],
      ];
      clearFieldErrors(regFields);

      const u = $("reg-username").value.trim();
      const d = $("reg-display").value.trim();
      const p = $("reg-password").value;
      const c = $("reg-confirm").value;
      let invalid = false;
      if (!u || u.length < 3) {
        setFieldError("reg-username", "reg-username-err", "Username must be at least 3 characters.");
        invalid = true;
      }
      if (!d) {
        setFieldError("reg-display", "reg-display-err", "Display name is required.");
        invalid = true;
      }
      if (!p || p.length < 8) {
        setFieldError("reg-password", "reg-password-err", "Password must be at least 8 characters.");
        invalid = true;
      }
      if (p !== c) {
        setFieldError("reg-confirm", "reg-confirm-err", "Passwords do not match.");
        invalid = true;
      }
      if (invalid) {
        Notify.error("Please fix the highlighted registration fields.");
        return;
      }

      let res = null;
      try {
        res = await API.register({
          username: u,
          display_name: d,
          password: p,
          confirm_password: c,
        });
        $("reg-password").value = "";
        $("reg-confirm").value = "";
      } catch (err) {
        const msg = safeErrorMessage(err, "Registration failed.");
        showBanner($("auth-banner"), msg, "error");
        Notify.error(msg, "Registration Error");
        return;
      }
      await enterWorkspace(res);
      Notify.success("Account created. Welcome to SpeakMate AI!");
    });

    $("guest-btn").addEventListener("click", async () => {
      let res = null;
      try {
        res = await API.guest();
      } catch (err) {
        const msg = safeErrorMessage(err, "Could not start guest session.");
        showBanner($("auth-banner"), msg, "error");
        Notify.error(msg);
        return;
      }
      await enterWorkspace(res);
      Notify.info("Guest session started. Chats are temporary and not saved.");
    });

    $("logout-btn").addEventListener("click", async () => {
      abortInFlight();
      TTS.stop();
      clearComposerInputs();
      try {
        await API.logout();
      } catch (_e) {}
      state.user = null;
      state.isAuthenticated = false;
      state.isGuest = false;
      state.messages = [];
      $("workspace-view").classList.add("hidden");
      $("auth-view").classList.remove("hidden");
      showBanner($("auth-banner"), "");
      Notify.info("You have been logged out.");
    });

    // Sidebar toggle & nav
    $("sidebar-toggle-btn").addEventListener("click", () =>
      setSidebarOpenMobile($("sidebar").classList.contains("collapsed"))
    );
    $("sidebar-close-btn").addEventListener("click", () => setSidebarOpenMobile(false));
    $("sidebar-backdrop").addEventListener("click", () => setSidebarOpenMobile(false));
    $("mobile-tab-chat").addEventListener("click", () => setMobilePracticeTab("chat"));
    $("mobile-tab-feedback").addEventListener("click", () => setMobilePracticeTab("feedback"));
    if (window.innerWidth <= 768) {
      setSidebarOpenMobile(false);
    }
    if (window.visualViewport) {
      window.visualViewport.addEventListener("resize", () => {
        if (state.activeView === "practice") {
          const box = $("chat-messages");
          if (box) box.scrollTop = box.scrollHeight;
        }
      });
    }
    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => setView(btn.dataset.view));
    });
    $("new-chat-btn").addEventListener("click", () =>
      guardUnsent(() => startNewChat(state.activeMode), "start a new conversation")
    );
    $("account-profile-btn").addEventListener("click", () => setView("account"));
    $("refresh-history-btn").addEventListener("click", refreshHistory);

    // Account management forms
    $("acct-display-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showBanner($("account-banner"), "");
      setFieldError("acct-display-input", "acct-display-err", "");
      const val = $("acct-display-input").value.trim();
      if (!val) {
        setFieldError("acct-display-input", "acct-display-err", "Display name cannot be empty.");
        Notify.error("Please enter a display name.");
        return;
      }
      $("acct-display-btn").disabled = true;
      try {
        const res = await API.updateDisplayName(val);
        state.user = res.user;
        updateAccountChip();
        await loadAccount();
        Notify.success("Display name updated.");
      } catch (err) {
        const msg = safeErrorMessage(err, "Could not update display name.");
        setFieldError("acct-display-input", "acct-display-err", msg);
        Notify.error(msg);
      } finally {
        $("acct-display-btn").disabled = false;
      }
    });

    $("acct-username-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showBanner($("account-banner"), "");
      clearFieldErrors([
        ["acct-username-input", "acct-username-err"],
        ["acct-username-pw", "acct-username-pw-err"],
      ]);
      const nextU = $("acct-username-input").value.trim();
      const curPw = $("acct-username-pw").value;
      let bad = false;
      if (!nextU || nextU.length < 3) {
        setFieldError("acct-username-input", "acct-username-err", "Username must be 3-30 characters.");
        bad = true;
      }
      if (!curPw) {
        setFieldError("acct-username-pw", "acct-username-pw-err", "Current password is required.");
        bad = true;
      }
      if (bad) {
        Notify.error("Please check the highlighted username fields.");
        return;
      }
      $("acct-username-btn").disabled = true;
      try {
        const res = await API.updateUsername({
          username: nextU,
          current_password: curPw,
        });
        $("acct-username-pw").value = "";
        state.user = res.user;
        updateAccountChip();
        await loadAccount();
        Notify.success("Username updated.");
      } catch (err) {
        const msg = safeErrorMessage(err, "Could not update username.");
        if (err.code === "INVALID_CURRENT_PASSWORD" || err.code === "RATE_LIMITED" || /password/i.test(msg)) {
          setFieldError("acct-username-pw", "acct-username-pw-err", msg);
        } else {
          setFieldError("acct-username-input", "acct-username-err", msg);
        }
        Notify.error(msg);
      } finally {
        $("acct-username-btn").disabled = false;
      }
    });

    $("acct-password-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showBanner($("account-banner"), "");
      clearFieldErrors([
        ["acct-cur-pw", "acct-cur-pw-err"],
        ["acct-new-pw", "acct-new-pw-err"],
        ["acct-confirm-pw", "acct-confirm-pw-err"],
      ]);
      const curPw = $("acct-cur-pw").value;
      const newPw = $("acct-new-pw").value;
      const confPw = $("acct-confirm-pw").value;
      let bad = false;
      if (!curPw) {
        setFieldError("acct-cur-pw", "acct-cur-pw-err", "Current password is required.");
        bad = true;
      }
      if (!newPw || newPw.length < 8) {
        setFieldError("acct-new-pw", "acct-new-pw-err", "New password must be at least 8 characters.");
        bad = true;
      }
      if (newPw !== confPw) {
        setFieldError("acct-confirm-pw", "acct-confirm-pw-err", "Passwords do not match.");
        bad = true;
      }
      if (bad) {
        Notify.error("Please fix the highlighted password fields.");
        return;
      }
      $("acct-password-btn").disabled = true;
      try {
        await API.changePassword({
          current_password: curPw,
          new_password: newPw,
          confirm_password: confPw,
        });
        $("acct-cur-pw").value = "";
        $("acct-new-pw").value = "";
        $("acct-confirm-pw").value = "";
        abortInFlight();
        TTS.stop();
        clearComposerInputs();
        state.user = null;
        state.isAuthenticated = false;
        state.isGuest = false;
        state.messages = [];
        $("workspace-view").classList.add("hidden");
        $("auth-view").classList.remove("hidden");
        const okMsg = "Password updated and previous sessions revoked. Please log in with your new password.";
        showBanner($("auth-banner"), okMsg, "success");
        Notify.success(okMsg, "Password Changed");
      } catch (err) {
        const msg = safeErrorMessage(err, "Could not change password.");
        if (err.code === "INVALID_CURRENT_PASSWORD" || err.code === "RATE_LIMITED" || /current password/i.test(msg)) {
          setFieldError("acct-cur-pw", "acct-cur-pw-err", msg);
        } else if (/match/i.test(msg)) {
          setFieldError("acct-confirm-pw", "acct-confirm-pw-err", msg);
        } else {
          setFieldError("acct-new-pw", "acct-new-pw-err", msg);
        }
        Notify.error(msg);
      } finally {
        $("acct-password-btn").disabled = false;
      }
    });

    // Draft discard confirmation
    $("confirm-discard-btn").addEventListener("click", () => {
      $("draft-confirm-bar").classList.add("hidden");
      const fn = state.pendingAction;
      state.pendingAction = null;
      if (fn) fn();
    });
    $("cancel-discard-btn").addEventListener("click", () => {
      $("draft-confirm-bar").classList.add("hidden");
      state.pendingAction = null;
    });

    // Chat composer (unified typed + spoken)
    $("send-text-btn").addEventListener("click", () =>
      submitTurn($("message-input").value, state.recordingId)
    );
    $("message-input").addEventListener("input", autoResizeComposer);
    $("message-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitTurn($("message-input").value, state.recordingId);
      }
    });

    // Voice & Playback Settings popover / mobile bottom sheet
    const setPopoverOpen = (open) => {
      $("voice-settings-popover").classList.toggle("hidden", !open);
      $("voice-settings-backdrop").classList.toggle("hidden", !open || window.innerWidth > 768);
      $("voice-settings-btn").setAttribute("aria-expanded", open ? "true" : "false");
    };
    $("voice-settings-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = !$("voice-settings-popover").classList.contains("hidden");
      setPopoverOpen(!isOpen);
    });
    $("voice-settings-close-btn").addEventListener("click", () => setPopoverOpen(false));
    $("voice-settings-done-btn").addEventListener("click", () => setPopoverOpen(false));
    $("voice-settings-backdrop").addEventListener("click", () => setPopoverOpen(false));
    document.addEventListener("click", (e) => {
      const pop = $("voice-settings-popover");
      const btn = $("voice-settings-btn");
      if (!pop.classList.contains("hidden") && !pop.contains(e.target) && !btn.contains(e.target)) {
        setPopoverOpen(false);
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !$("voice-settings-popover").classList.contains("hidden")) {
        setPopoverOpen(false);
        $("voice-settings-btn").focus();
      }
    });

    // Recording & transcription
    const renderVoicePrefs = () => {
      const prefs = AudioRec.getPrefs();
      $("auto-stop-chk").checked = prefs.autoStopEnabled;
      $("silence-duration-slider").value = prefs.silenceSeconds;
      $("silence-duration-slider").disabled = !prefs.autoStopEnabled;
      $("silence-duration-val").textContent = `${Number(prefs.silenceSeconds).toFixed(1)}s`;
    };

    const transcribeCurrentRecording = async () => {
      const blob = AudioRec.getBlob();
      if (!blob || state.busy || state.transcribing) return;
      const reqEpoch = state.voiceEpoch;
      const controller = new AbortController();
      state.transcribeController = controller;
      state.transcribing = true;
      updateSendButtons();
      $("composer-status-row").classList.remove("hidden");
      $("rec-waveform").classList.add("hidden");
      $("rec-timer").classList.add("hidden");
      $("transcribe-btn").classList.add("hidden");
      $("clear-rec-btn").textContent = "Cancel";
      $("clear-rec-btn").classList.remove("hidden");
      $("clear-rec-btn").disabled = false;
      $("voice-status").textContent = "Transcribing...";
      try {
        const res = await API.transcribeAudio(blob, controller.signal);
        if (state.voiceEpoch !== reqEpoch) return;
        state.recordingId = res.recording_id;
        $("message-input").value = res.transcript;
        autoResizeComposer();
        $("message-input").focus();
        $("transcribe-btn").classList.add("hidden");
        $("clear-rec-btn").textContent = "Discard Audio";
        $("clear-rec-btn").classList.remove("hidden");
        $("clear-rec-btn").disabled = false;
        $("voice-status").textContent = "Review transcript and click Send.";
      } catch (err) {
        if (err.name !== "AbortError" && state.voiceEpoch === reqEpoch) {
          $("transcribe-btn").textContent = "Retry Transcription";
          $("transcribe-btn").classList.remove("hidden");
          $("transcribe-btn").disabled = false;
          $("clear-rec-btn").textContent = "Discard Audio";
          $("clear-rec-btn").classList.remove("hidden");
          $("clear-rec-btn").disabled = false;
          $("voice-status").textContent = "Transcription failed. Click Retry Transcription.";
          Notify.error(safeErrorMessage(err, "Could not transcribe audio."), "Transcription Error");
        }
      } finally {
        if (state.transcribeController === controller) {
          state.transcribeController = null;
        }
        state.transcribing = false;
        updateSendButtons();
      }
    };

    const finishRecUI = async (blob, meta = null) => {
      $("mic-record-btn").classList.remove("hidden");
      $("mic-stop-btn").classList.add("hidden");
      $("rec-timer").classList.remove("recording");
      $("rec-waveform").classList.add("hidden");
      $("rec-timer").classList.add("hidden");
      const hasAudio = Boolean(blob);
      if (!hasAudio) {
        $("transcribe-btn").classList.add("hidden");
        $("clear-rec-btn").classList.add("hidden");
        $("clear-rec-btn").disabled = true;
        $("voice-status").textContent = "";
        $("composer-status-row").classList.add("hidden");
        return;
      }
      const m = meta || AudioRec.getLastMeta();
      const manualSpeech = m && m.reason === "manual" && Number(m.durationSec || 0) >= 0.35;
      if (m && m.speechDetected === false && !manualSpeech) {
        $("composer-status-row").classList.remove("hidden");
        $("transcribe-btn").textContent = "Transcribe";
        $("transcribe-btn").classList.remove("hidden");
        $("transcribe-btn").disabled = false;
        $("clear-rec-btn").textContent = "Discard Audio";
        $("clear-rec-btn").classList.remove("hidden");
        $("clear-rec-btn").disabled = false;
        $("voice-status").textContent = "No speech detected. Record again or click Transcribe.";
        Notify.info("No speech was detected in the recording.", "No Speech Detected");
        return;
      }
      await transcribeCurrentRecording();
    };

    $("mic-record-btn").addEventListener("click", async () => {
      if (state.busy || state.transcribing || AudioRec.isRecording()) return;
      TTS.stop();
      showBanner($("practice-banner"), "");
      state.voiceEpoch += 1;
      state.recordingId = null;
      $("transcribe-btn").classList.add("hidden");
      const prefs = AudioRec.getPrefs();
      try {
        await AudioRec.startRecording(
          (sec) => {
            $("rec-timer").textContent = formatTimer(sec);
          },
          (blob, meta) => {
            finishRecUI(blob, meta);
          },
          {
            autoStopEnabled: prefs.autoStopEnabled,
            silenceSeconds: prefs.silenceSeconds,
            onStateChange: (vadState) => {
              if (!AudioRec.isRecording()) return;
              if (vadState.uncertainNoise && vadState.speechDetected) {
                $("voice-status").textContent = "Noisy room — tap Stop when done.";
              } else if (vadState.state === "speaking") {
                $("voice-status").textContent = "Speaking...";
              } else if (vadState.state === "silence_countdown") {
                $("voice-status").textContent = prefs.autoStopEnabled
                  ? `Silence detected — stopping in ${vadState.silenceRemainingSec}s...`
                  : "Speaking paused (auto-stop off)...";
              } else {
                $("voice-status").textContent = "Listening...";
              }
            },
          }
        );
        $("mic-record-btn").classList.add("hidden");
        $("mic-stop-btn").classList.remove("hidden");
        $("composer-status-row").classList.remove("hidden");
        $("rec-waveform").classList.remove("hidden");
        $("rec-timer").classList.remove("hidden");
        $("rec-timer").classList.add("recording");
        $("clear-rec-btn").textContent = "Cancel";
        $("clear-rec-btn").classList.remove("hidden");
        $("clear-rec-btn").disabled = false;
        $("voice-status").textContent = "Listening...";
      } catch (err) {
        Notify.error(safeErrorMessage(err, "Microphone recording failed."), "Microphone Error");
      }
    });

    $("mic-stop-btn").addEventListener("click", () => {
      if (!AudioRec.isRecording()) return;
      const blob = AudioRec.stopRecording();
      finishRecUI(blob, AudioRec.getLastMeta());
    });

    $("clear-rec-btn").addEventListener("click", () => {
      state.voiceEpoch += 1;
      if (state.transcribeController) {
        try {
          state.transcribeController.abort();
        } catch (_e) {}
        state.transcribeController = null;
      }
      state.transcribing = false;
      AudioRec.clear();
      if (state.recordingId) {
        $("message-input").value = "";
        autoResizeComposer();
      }
      state.recordingId = null;
      $("rec-timer").textContent = formatTimer(0);
      $("rec-timer").classList.remove("recording");
      $("rec-timer").classList.add("hidden");
      $("rec-waveform").classList.add("hidden");
      $("mic-record-btn").classList.remove("hidden");
      $("mic-stop-btn").classList.add("hidden");
      $("transcribe-btn").textContent = "Retry Transcription";
      $("transcribe-btn").classList.add("hidden");
      $("transcribe-btn").disabled = true;
      $("clear-rec-btn").classList.add("hidden");
      $("clear-rec-btn").disabled = true;
      $("voice-status").textContent = "";
      $("composer-status-row").classList.add("hidden");
      updateSendButtons();
    });

    $("transcribe-btn").addEventListener("click", transcribeCurrentRecording);

    $("auto-stop-chk").addEventListener("change", () => {
      const cur = AudioRec.getPrefs();
      AudioRec.savePrefs({ autoStopEnabled: $("auto-stop-chk").checked, silenceSeconds: cur.silenceSeconds });
      renderVoicePrefs();
    });
    $("silence-duration-slider").addEventListener("input", () => {
      const cur = AudioRec.getPrefs();
      AudioRec.savePrefs({
        autoStopEnabled: cur.autoStopEnabled,
        silenceSeconds: Number($("silence-duration-slider").value),
      });
      renderVoicePrefs();
    });
    renderVoicePrefs();

    // TTS controls
    $("replay-tts-btn").addEventListener("click", () => TTS.replayLatest($("tts-speed-slider").value));
    $("stop-tts-btn").addEventListener("click", () => TTS.stop());
    $("refresh-voices-btn").addEventListener("click", () => TTS.refreshVoices());
    $("tts-speed-slider").addEventListener("input", () => {
      $("tts-speed-val").textContent = `${Number($("tts-speed-slider").value).toFixed(2)}x`;
    });

    // Pending memory actions
    $("confirm-pending-mem-btn").addEventListener("click", async () => {
      try {
        await API.confirmPendingMemory();
        renderPendingMemory(null);
        Notify.success("Personal memory updated.");
      } catch (err) {
        Notify.error(safeErrorMessage(err, "Could not confirm personal memory."));
      }
    });
    $("reject-pending-mem-btn").addEventListener("click", async () => {
      try {
        await API.rejectPendingMemory();
        renderPendingMemory(null);
        Notify.info("Memory suggestion dismissed.");
      } catch (err) {
        Notify.error(safeErrorMessage(err, "Could not dismiss suggestion."));
      }
    });

    // Progress
    $("refresh-progress-btn").addEventListener("click", loadProgress);
    $("delete-all-data-btn").addEventListener("click", async () => {
      const ok = await openConfirmDialog({
        title: "Delete Saved Learning Data",
        message: "Permanently delete all saved conversations, feedback, and progress? Your account remains active.",
        confirmLabel: "Delete All Data",
        danger: true,
      });
      if (!ok) return;
      try {
        await API.deleteAllLearningData();
        await startNewChat(state.activeMode);
        await loadProgress();
        Notify.success("All saved learning data deleted.");
      } catch (err) {
        Notify.error(safeErrorMessage(err, "Could not delete saved learning data."));
      }
    });

    // Memory CRUD
    $("mem-add-btn").addEventListener("click", async () => {
      setFieldError("mem-add-fact", "mem-add-fact-err", "");
      const fact = $("mem-add-fact").value.trim();
      if (!fact) {
        setFieldError("mem-add-fact", "mem-add-fact-err", "Please enter a non-sensitive fact to save.");
        Notify.error("Please enter a memory fact before saving.");
        return;
      }
      try {
        await API.addMemory({
          category: $("mem-add-cat").value,
          fact_text: fact,
          approve: true,
        });
        $("mem-add-fact").value = "";
        Notify.success("Memory added and approved.");
        await loadMemory();
      } catch (err) {
        const msg = safeErrorMessage(err, "Could not add memory.");
        setFieldError("mem-add-fact", "mem-add-fact-err", msg);
        Notify.error(msg);
      }
    });
    $("mem-approve-all-btn").addEventListener("click", async () => {
      try {
        await API.approveAllMemory();
        await loadMemory();
        Notify.success("All pending memories approved.");
      } catch (err) {
        Notify.error(safeErrorMessage(err, "Could not approve memories."));
      }
    });
    $("mem-cleanup-btn").addEventListener("click", async () => {
      try {
        const res = await API.cleanupMemory();
        Notify.success(`Cleanup complete: removed ${res.removed}, recategorized ${res.recategorized}.`);
        await loadMemory();
      } catch (err) {
        Notify.error(safeErrorMessage(err, "Could not clean up memories."));
      }
    });
    $("mem-clear-all-btn").addEventListener("click", async () => {
      const ok = await openConfirmDialog({
        title: "Clear All Memories",
        message: "Permanently clear all personal memories?",
        confirmLabel: "Clear All",
        danger: true,
      });
      if (!ok) return;
      try {
        await API.clearAllMemory();
        await loadMemory();
        Notify.success("All personal memories cleared.");
      } catch (err) {
        Notify.error(safeErrorMessage(err, "Could not clear memories."));
      }
    });

    // Settings
    $("text-size-slider").addEventListener("input", (e) => {
      Theme.save(Object.assign(Theme.getCurrent(), { textSize: Number(e.target.value) }));
      renderSettings();
    });
    $("reset-appearance-btn").addEventListener("click", () => {
      Theme.reset();
      renderSettings();
      Notify.info("Appearance settings reset to defaults.");
    });

    // Privacy dialog
    const dlg = $("privacy-dialog");
    $("auth-privacy-btn").addEventListener("click", () => dlg.showModal());
    $("ws-privacy-btn").addEventListener("click", () => dlg.showModal());
    $("close-privacy-btn").addEventListener("click", () => dlg.close());
  }

  document.addEventListener("DOMContentLoaded", async () => {
    Theme.init();
    renderSettings();
    API.setUnauthorizedHandler(handleSessionExpired);
    TTS.init($("tts-voice-select"), $("tts-status"), (type, msg, title) => {
      if (Notify && typeof Notify[type] === "function") {
        Notify[type](msg, title);
      }
    });
    bindEvents();
    try {
      const sess = await API.getSession();
      if (sess && (sess.authenticated || sess.is_guest)) {
        await enterWorkspace(sess);
      }
    } catch (_e) {}
  });
})();
