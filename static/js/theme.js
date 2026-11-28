(() => {
  "use strict";

  const STORAGE_KEY = "speakmate_appearance_v1";
  const THEMES = ["Light", "Dark", "Soft", "System"];
  const ACCENTS = {
    "Ocean Blue": ["#2563eb", "#1d4ed8", "rgba(37, 99, 235, 0.14)"],
    Indigo: ["#4f46e5", "#4338ca", "rgba(79, 70, 229, 0.14)"],
    Teal: ["#0d9488", "#0f766e", "rgba(13, 148, 136, 0.14)"],
    Emerald: ["#059669", "#047857", "rgba(5, 150, 105, 0.14)"],
    Violet: ["#7c3aed", "#6d28d9", "rgba(124, 58, 237, 0.14)"],
    Slate: ["#475569", "#334155", "rgba(71, 85, 105, 0.16)"],
  };
  const FONTS = {
    "Clean Sans": '"Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif',
    "Rounded Sans": '"Trebuchet MS", "Segoe UI", system-ui, sans-serif',
    "Editorial Serif": 'Georgia, Cambria, "Times New Roman", serif',
    "Readable Mono": '"Cascadia Code", Consolas, "Courier New", monospace',
  };
  const DEFAULTS = { theme: "Light", accent: "Ocean Blue", font: "Clean Sans", textSize: 16 };

  let current = Object.assign({}, DEFAULTS);

  function loadPrefs() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return Object.assign({}, DEFAULTS);
      const parsed = JSON.parse(raw);
      return {
        theme: THEMES.includes(parsed.theme) ? parsed.theme : DEFAULTS.theme,
        accent: ACCENTS[parsed.accent] ? parsed.accent : DEFAULTS.accent,
        font: FONTS[parsed.font] ? parsed.font : DEFAULTS.font,
        textSize: Math.min(20, Math.max(14, Number(parsed.textSize) || DEFAULTS.textSize)),
      };
    } catch (_e) {
      return Object.assign({}, DEFAULTS);
    }
  }

  function apply(prefs) {
    current = Object.assign({}, DEFAULTS, prefs || {});
    let resolved = current.theme.toLowerCase();
    if (resolved === "system") {
      const dark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
      resolved = dark ? "dark" : "light";
    }
    const accent = ACCENTS[current.accent] || ACCENTS[DEFAULTS.accent];
    const font = FONTS[current.font] || FONTS[DEFAULTS.font];
    const root = document.documentElement;
    root.setAttribute("data-theme", resolved);
    root.style.setProperty("--sm-accent", accent[0]);
    root.style.setProperty("--sm-accent-hover", accent[1]);
    root.style.setProperty("--sm-accent-soft", accent[2]);
    root.style.setProperty("--sm-font", font);
    root.style.setProperty("--sm-font-size", `${current.textSize}px`);
  }

  function save(prefs) {
    apply(prefs);
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(current));
    } catch (_e) {}
    return current;
  }

  function reset() {
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch (_e) {}
    apply(DEFAULTS);
    return current;
  }

  function init() {
    apply(loadPrefs());
    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      const listener = () => {
        if (current.theme === "System") apply(current);
      };
      if (mq.addEventListener) mq.addEventListener("change", listener);
    }
    return current;
  }

  window.SpeakMateTheme = {
    THEMES,
    ACCENTS,
    FONTS,
    DEFAULTS,
    init,
    save,
    reset,
    getCurrent: () => Object.assign({}, current),
  };
})();
