(() => {
  "use strict";

  const DEFAULT_TITLES = {
    success: "Success",
    error: "Error",
    warning: "Warning",
    info: "Notice",
  };

  const DEFAULT_DURATIONS = {
    success: 4000,
    info: 5000,
    warning: 0,
    error: 0,
  };

  const MAX_TOASTS = 5;
  const activeToasts = new Map();
  let containerEl = null;
  let idSeq = 0;

  function ensureContainer() {
    if (containerEl && document.body.contains(containerEl)) {
      return containerEl;
    }
    containerEl = document.getElementById("toast-region");
    if (!containerEl) {
      containerEl = document.createElement("div");
      containerEl.id = "toast-region";
      containerEl.className = "toast-region";
      containerEl.setAttribute("aria-label", "Notifications");
      document.body.appendChild(containerEl);
    }
    return containerEl;
  }

  function createIcon(type) {
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("width", "18");
    svg.setAttribute("height", "18");
    svg.setAttribute("viewBox", "0 0 20 20");
    svg.setAttribute("fill", "none");
    svg.setAttribute("aria-hidden", "true");

    const path = document.createElementNS(svgNS, "path");
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.8");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");

    if (type === "success") {
      path.setAttribute("d", "M16.5 5.5L8.25 14L4 9.75");
    } else if (type === "error") {
      path.setAttribute("d", "M10 6.5v4.5m0 3h.01M10 18a8 8 0 100-16 8 8 0 000 16z");
    } else if (type === "warning") {
      path.setAttribute("d", "M10 7.5v3.5m0 3h.01M8.6 3.6L2.4 14.3A1.6 1.6 0 003.8 16.7h12.4a1.6 1.6 0 001.4-2.4L11.4 3.6a1.6 1.6 0 00-2.8 0z");
    } else {
      path.setAttribute("d", "M10 9v5m0-8h.01M10 18a8 8 0 100-16 8 8 0 000 16z");
    }
    svg.appendChild(path);
    return svg;
  }

  function clearTimer(entry) {
    if (entry.timerId) {
      window.clearTimeout(entry.timerId);
      entry.timerId = null;
    }
  }

  function startTimer(entry) {
    clearTimer(entry);
    if (entry.remaining <= 0) return;
    entry.startedAt = Date.now();
    entry.timerId = window.setTimeout(() => dismiss(entry.id), entry.remaining);
  }

  function pauseTimer(entry) {
    if (!entry.timerId) return;
    const elapsed = Date.now() - entry.startedAt;
    entry.remaining = Math.max(0, entry.remaining - elapsed);
    clearTimer(entry);
  }

  function dismiss(id) {
    const entry = activeToasts.get(id);
    if (!entry) return;
    clearTimer(entry);
    activeToasts.delete(id);
    entry.el.classList.add("toast-leaving");
    const removeEl = () => {
      if (entry.el.parentNode) {
        entry.el.parentNode.removeChild(entry.el);
      }
    };
    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      removeEl();
    } else {
      window.setTimeout(removeEl, 180);
    }
  }

  function clearAll() {
    for (const id of [...activeToasts.keys()]) {
      dismiss(id);
    }
  }

  function show(options = {}) {
    const type = ["success", "error", "warning", "info"].includes(options.type)
      ? options.type
      : "info";
    const message = String(options.message || "").trim();
    if (!message) return null;

    const title = String(options.title || DEFAULT_TITLES[type] || "Notice").trim();
    const dedupKey = options.key ? String(options.key) : `${type}:${title}:${message}`;
    const persistent = options.persistent !== undefined
      ? Boolean(options.persistent)
      : (type === "error" || type === "warning");
    const duration = persistent
      ? 0
      : Math.max(0, Number(options.duration ?? DEFAULT_DURATIONS[type] ?? 4000));

    // Deduplicate active toast with the same key
    for (const existing of activeToasts.values()) {
      if (existing.dedupKey === dedupKey) {
        existing.remaining = duration;
        if (duration > 0) startTimer(existing);
        return existing.id;
      }
    }

    // Enforce stack cap
    if (activeToasts.size >= MAX_TOASTS) {
      const oldestId = activeToasts.keys().next().value;
      if (oldestId) dismiss(oldestId);
    }

    const region = ensureContainer();
    const id = `toast-${++idSeq}`;

    const toastEl = document.createElement("div");
    toastEl.className = `sm-toast sm-toast-${type}`;
    toastEl.setAttribute("role", type === "error" || type === "warning" ? "alert" : "status");
    toastEl.setAttribute("aria-live", type === "error" || type === "warning" ? "assertive" : "polite");
    toastEl.setAttribute("aria-atomic", "true");
    toastEl.tabIndex = 0;

    const iconWrap = document.createElement("span");
    iconWrap.className = "sm-toast-icon";
    iconWrap.appendChild(createIcon(type));

    const body = document.createElement("div");
    body.className = "sm-toast-body";

    const titleEl = document.createElement("div");
    titleEl.className = "sm-toast-title";
    titleEl.textContent = title;

    const msgEl = document.createElement("div");
    msgEl.className = "sm-toast-msg";
    msgEl.textContent = message;

    body.appendChild(titleEl);
    body.appendChild(msgEl);

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "sm-toast-close";
    closeBtn.setAttribute("aria-label", "Dismiss notification");
    closeBtn.textContent = "\u00d7";
    closeBtn.addEventListener("click", () => dismiss(id));

    toastEl.appendChild(iconWrap);
    toastEl.appendChild(body);
    toastEl.appendChild(closeBtn);

    const entry = {
      id,
      dedupKey,
      el: toastEl,
      remaining: duration,
      startedAt: 0,
      timerId: null,
    };

    toastEl.addEventListener("mouseenter", () => pauseTimer(entry));
    toastEl.addEventListener("mouseleave", () => {
      if (entry.remaining > 0) startTimer(entry);
    });
    toastEl.addEventListener("focusin", () => pauseTimer(entry));
    toastEl.addEventListener("focusout", () => {
      if (entry.remaining > 0) startTimer(entry);
    });

    activeToasts.set(id, entry);
    region.appendChild(toastEl);
    if (duration > 0) {
      startTimer(entry);
    }
    return id;
  }

  function normalizeCall(type, message, titleOrOpts) {
    if (titleOrOpts && typeof titleOrOpts === "object") {
      return show(Object.assign({ type, message }, titleOrOpts));
    }
    return show({ type, message, title: titleOrOpts || undefined });
  }

  window.SpeakMateNotify = {
    show,
    dismiss,
    clearAll,
    success: (message, titleOrOpts) => normalizeCall("success", message, titleOrOpts),
    error: (message, titleOrOpts) => normalizeCall("error", message, titleOrOpts),
    warning: (message, titleOrOpts) => normalizeCall("warning", message, titleOrOpts),
    info: (message, titleOrOpts) => normalizeCall("info", message, titleOrOpts),
  };
})();
