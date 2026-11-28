(() => {
  "use strict";

  let unauthorizedHandler = null;

  async function requestJson(url, options = {}) {
    const method = (options.method || "GET").toUpperCase();
    const headers = Object.assign({}, options.headers || {});
    if (method !== "GET" && method !== "HEAD") {
      headers["X-Requested-With"] = "XMLHttpRequest";
    }
    if (options.json !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    let resp;
    try {
      resp = await fetch(url, {
        method,
        credentials: "same-origin",
        headers,
        body: options.json !== undefined ? JSON.stringify(options.json) : options.body,
        signal: options.signal,
      });
    } catch (netErr) {
      if (netErr && netErr.name === "AbortError") {
        throw netErr;
      }
      const err = new Error("Network error. Please check your connection and try again.");
      err.status = 0;
      err.code = "NETWORK_ERROR";
      throw err;
    }
    let data = null;
    try {
      data = await resp.json();
    } catch (_e) {
      data = null;
    }
    if (!resp.ok) {
      const msg = (data && (data.detail || data.message)) || `Request failed (${resp.status})`;
      const code = (data && data.error_code) ? String(data.error_code) : "";
      const err = new Error(msg);
      err.status = resp.status;
      err.code = code;
      if (
        code === "SESSION_EXPIRED" &&
        !url.startsWith("/api/auth/") &&
        typeof unauthorizedHandler === "function"
      ) {
        unauthorizedHandler(msg, code);
      }
      throw err;
    }
    return data;
  }

  window.SpeakMateAPI = {
    setUnauthorizedHandler: (fn) => {
      unauthorizedHandler = typeof fn === "function" ? fn : null;
    },
    getSession: () => requestJson("/api/auth/session"),
    register: (payload) => requestJson("/api/auth/register", { method: "POST", json: payload }),
    login: (payload) => requestJson("/api/auth/login", { method: "POST", json: payload }),
    guest: () => requestJson("/api/auth/guest", { method: "POST" }),
    logout: () => requestJson("/api/auth/logout", { method: "POST" }),
    getModes: () => requestJson("/api/modes"),
    newChat: (practice_mode) =>
      requestJson("/api/chat/new", { method: "POST", json: { practice_mode } }),
    switchMode: (practice_mode) =>
      requestJson("/api/chat/mode", { method: "POST", json: { practice_mode } }),
    sendTurn: (payload, signal) =>
      requestJson("/api/chat/turn", { method: "POST", json: payload, signal }),
    transcribeAudio: (wavBlob, signal) => {
      const fd = new FormData();
      fd.append("file", wavBlob, "recording.wav");
      return requestJson("/api/speech/transcribe", { method: "POST", body: fd, signal });
    },
    listConversations: () => requestJson("/api/conversations"),
    resumeConversation: (id) =>
      requestJson(`/api/conversations/${encodeURIComponent(id)}/resume`, { method: "POST" }),
    renameConversation: (id, title) =>
      requestJson(`/api/conversations/${encodeURIComponent(id)}`, {
        method: "PATCH",
        json: { title },
      }),
    deleteConversation: (id) =>
      requestJson(`/api/conversations/${encodeURIComponent(id)}`, { method: "DELETE" }),
    deleteAllLearningData: () => requestJson("/api/conversations", { method: "DELETE" }),
    getProgress: () => requestJson("/api/progress"),
    getMemory: () => requestJson("/api/memory"),
    updateMemorySettings: (payload) =>
      requestJson("/api/memory/settings", { method: "PATCH", json: payload }),
    addMemory: (payload) => requestJson("/api/memory", { method: "POST", json: payload }),
    editMemory: (id, payload) =>
      requestJson(`/api/memory/${encodeURIComponent(id)}`, { method: "PATCH", json: payload }),
    approveMemory: (id) =>
      requestJson(`/api/memory/${encodeURIComponent(id)}/approve`, { method: "POST" }),
    approveAllMemory: () => requestJson("/api/memory/approve-all", { method: "POST" }),
    cleanupMemory: () => requestJson("/api/memory/cleanup", { method: "POST" }),
    deleteMemory: (id) =>
      requestJson(`/api/memory/${encodeURIComponent(id)}`, { method: "DELETE" }),
    clearAllMemory: () => requestJson("/api/memory", { method: "DELETE" }),
    confirmPendingMemory: () => requestJson("/api/memory/pending/confirm", { method: "POST" }),
    rejectPendingMemory: () => requestJson("/api/memory/pending/reject", { method: "POST" }),
    getAccount: () => requestJson("/api/account"),
    updateDisplayName: (display_name) =>
      requestJson("/api/account/display-name", { method: "PATCH", json: { display_name } }),
    updateUsername: (payload) =>
      requestJson("/api/account/username", { method: "PATCH", json: payload }),
    changePassword: (payload) =>
      requestJson("/api/account/password", { method: "POST", json: payload }),
  };
})();
