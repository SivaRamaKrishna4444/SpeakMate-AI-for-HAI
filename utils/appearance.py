"""Local-only appearance settings, global theme contrast CSS, and cookie exchange JS (Phase 10).

No external font downloads, external CDNs, or Gemini API calls are used.
Auth tokens are never stored in localStorage; only non-sensitive UI preferences are stored locally.
"""

from __future__ import annotations

import json

THEME_CHOICES: tuple[str, ...] = ("Light", "Dark", "Soft", "System")
DEFAULT_THEME = "Light"

ACCENT_PRESETS: dict[str, tuple[str, str, str]] = {
    "Ocean Blue": ("#2563eb", "#1d4ed8", "rgba(37, 99, 235, 0.14)"),
    "Indigo": ("#4f46e5", "#4338ca", "rgba(79, 70, 229, 0.14)"),
    "Teal": ("#0d9488", "#0f766e", "rgba(13, 148, 136, 0.14)"),
    "Emerald": ("#059669", "#047857", "rgba(5, 150, 105, 0.14)"),
    "Violet": ("#7c3aed", "#6d28d9", "rgba(124, 58, 237, 0.14)"),
    "Slate": ("#475569", "#334155", "rgba(71, 85, 105, 0.16)"),
}
ACCENT_CHOICES: tuple[str, ...] = tuple(ACCENT_PRESETS.keys())
DEFAULT_ACCENT = "Ocean Blue"

FONT_PRESETS: dict[str, str] = {
    "Clean Sans": '"Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif',
    "Rounded Sans": '"Trebuchet MS", "Segoe UI", system-ui, sans-serif',
    "Editorial Serif": 'Georgia, Cambria, "Times New Roman", serif',
    "Readable Mono": '"Cascadia Code", Consolas, "Courier New", monospace',
}
FONT_CHOICES: tuple[str, ...] = tuple(FONT_PRESETS.keys())
DEFAULT_FONT = "Clean Sans"

MIN_TEXT_SIZE_PX = 14
MAX_TEXT_SIZE_PX = 20
TEXT_SIZE_STEP_PX = 1
DEFAULT_TEXT_SIZE_PX = 16

APPEARANCE_STORAGE_KEY = "speakmate_appearance_v1"

DEFAULT_APPEARANCE_STATUS_MD = (
    "_Appearance: Light theme · Ocean Blue · Clean Sans · 16 px (saved locally in this browser)._"
)


def resolve_appearance_defaults() -> tuple[str, str, str, int, str]:
    """Return default appearance control values and status markdown."""
    return (
        DEFAULT_THEME,
        DEFAULT_ACCENT,
        DEFAULT_FONT,
        DEFAULT_TEXT_SIZE_PX,
        DEFAULT_APPEARANCE_STATUS_MD,
    )


def build_appearance_config_json() -> str:
    """Serialize preset maps for safe inline embedding in browser JS."""
    return json.dumps(
        {
            "storageKey": APPEARANCE_STORAGE_KEY,
            "defaults": {
                "theme": DEFAULT_THEME,
                "accent": DEFAULT_ACCENT,
                "font": DEFAULT_FONT,
                "textSize": DEFAULT_TEXT_SIZE_PX,
            },
            "accents": {
                name: {"primary": vals[0], "hover": vals[1], "soft": vals[2]}
                for name, vals in ACCENT_PRESETS.items()
            },
            "fonts": FONT_PRESETS,
        },
        ensure_ascii=True,
    )


_CONFIG_JSON = build_appearance_config_json()

SPEAKMATE_CSS = """
:root,
:root[data-sm-theme="light"] {
  color-scheme: light;
  --sm-bg: #f7f8fa;
  --sm-surface: #ffffff;
  --sm-surface-2: #f1f5f9;
  --sm-border: #e2e8f0;
  --sm-text: #0f172a;
  --sm-muted: #475569;
  --sm-user-bubble: #eff6ff;
  --sm-bot-bubble: #ffffff;
  --sm-accent: #2563eb;
  --sm-accent-hover: #1d4ed8;
  --sm-accent-soft: rgba(37, 99, 235, 0.14);
  --sm-font: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  --sm-font-size: 16px;
  --sm-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
}

:root[data-sm-theme="soft"] {
  color-scheme: light;
  --sm-bg: #f4f2ec;
  --sm-surface: #fcfbf8;
  --sm-surface-2: #ece8de;
  --sm-border: #d8d2c5;
  --sm-text: #1c1917;
  --sm-muted: #57534e;
  --sm-user-bubble: #e7eef8;
  --sm-bot-bubble: #fcfbf8;
  --sm-shadow: 0 1px 2px rgba(28, 25, 23, 0.05);
}

:root[data-sm-theme="dark"] {
  color-scheme: dark;
  --sm-bg: #0d1117;
  --sm-surface: #161b22;
  --sm-surface-2: #1f2630;
  --sm-border: #30363d;
  --sm-text: #f0f6fc;
  --sm-muted: #9ca3af;
  --sm-user-bubble: #1b2838;
  --sm-bot-bubble: #161b22;
  --sm-shadow: 0 1px 4px rgba(0, 0, 0, 0.4);
}

/* Map Gradio 6 tokens globally so dropdowns, menus, tables, inputs, and buttons follow active theme & accent */
:root,
:root[data-sm-theme="light"],
:root[data-sm-theme="soft"],
:root[data-sm-theme="dark"] {
  --body-background-fill: var(--sm-bg) !important;
  --background-fill-primary: var(--sm-surface) !important;
  --background-fill-secondary: var(--sm-surface-2) !important;
  --block-background-fill: var(--sm-surface) !important;
  --block-label-background-fill: var(--sm-surface-2) !important;
  --input-background-fill: var(--sm-surface) !important;
  --input-background-fill-focus: var(--sm-surface) !important;
  --panel-background-fill: var(--sm-surface) !important;
  --table-even-background-fill: var(--sm-surface) !important;
  --table-odd-background-fill: var(--sm-surface-2) !important;
  --table-row-focus: var(--sm-accent-soft) !important;

  --body-text-color: var(--sm-text) !important;
  --body-text-color-subdued: var(--sm-muted) !important;
  --block-label-text-color: var(--sm-text) !important;
  --block-title-text-color: var(--sm-text) !important;
  --input-placeholder-color: var(--sm-muted) !important;
  --table-text-color: var(--sm-text) !important;
  --link-text-color: var(--sm-accent) !important;

  --border-color-primary: var(--sm-border) !important;
  --border-color-accent: var(--sm-accent) !important;
  --block-border-color: var(--sm-border) !important;
  --input-border-color: var(--sm-border) !important;
  --input-border-color-focus: var(--sm-accent) !important;
  --panel-border-color: var(--sm-border) !important;
  --table-border-color: var(--sm-border) !important;

  --color-accent: var(--sm-accent) !important;
  --color-accent-soft: var(--sm-accent-soft) !important;
  --slider-color: var(--sm-accent) !important;
  --checkbox-background-color: var(--sm-surface) !important;
  --checkbox-background-color-selected: var(--sm-accent) !important;
  --checkbox-border-color: var(--sm-border) !important;
  --checkbox-border-color-selected: var(--sm-accent) !important;

  --button-primary-background-fill: var(--sm-accent) !important;
  --button-primary-background-fill-hover: var(--sm-accent-hover) !important;
  --button-primary-text-color: #ffffff !important;
  --button-primary-border-color: var(--sm-accent) !important;
  --button-secondary-background-fill: var(--sm-surface-2) !important;
  --button-secondary-background-fill-hover: var(--sm-accent-soft) !important;
  --button-secondary-text-color: var(--sm-text) !important;
  --button-secondary-border-color: var(--sm-border) !important;
}

body,
.gradio-container {
  background: var(--sm-bg) !important;
  color: var(--sm-text) !important;
  font-family: var(--sm-font) !important;
  font-size: var(--sm-font-size) !important;
  max-width: 100% !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 10px 16px !important;
  box-sizing: border-box !important;
  accent-color: var(--sm-accent) !important;
}

.gradio-container,
.gradio-container p,
.gradio-container li,
.gradio-container span,
.gradio-container label,
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container button,
.gradio-container td,
.gradio-container th,
.gradio-container .prose,
.gradio-container .markdown-text {
  font-family: var(--sm-font) !important;
  font-size: var(--sm-font-size) !important;
  color: var(--sm-text);
}

.gradio-container h1 { font-size: calc(var(--sm-font-size) * 1.45) !important; color: var(--sm-text) !important; }
.gradio-container h2 { font-size: calc(var(--sm-font-size) * 1.25) !important; color: var(--sm-text) !important; }
.gradio-container h3 { font-size: calc(var(--sm-font-size) * 1.08) !important; color: var(--sm-text) !important; }
.gradio-container h4 { font-size: calc(var(--sm-font-size) * 0.98) !important; color: var(--sm-text) !important; }

/* Remove Gradio's default grey/orange block clutter */
.gradio-container .gr-group,
.gradio-container .gr-box,
.gradio-container .gr-panel,
.gradio-container .form {
  background: transparent !important;
  border-color: var(--sm-border) !important;
  box-shadow: none !important;
}

/* Fix dropdowns, menus, popovers, inputs, and tables across Light/Dark/Soft */
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container .wrap,
.gradio-container .secondary-wrap {
  background: var(--sm-surface) !important;
  color: var(--sm-text) !important;
  border-color: var(--sm-border) !important;
  border-radius: 10px !important;
}

.gradio-container ul.options,
.gradio-container .options,
.gradio-container [role="listbox"] {
  background: var(--sm-surface) !important;
  color: var(--sm-text) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 10px !important;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18) !important;
}

.gradio-container ul.options li.item,
.gradio-container [role="option"] {
  background: var(--sm-surface) !important;
  color: var(--sm-text) !important;
}

.gradio-container ul.options li.item:hover,
.gradio-container ul.options li.item.selected,
.gradio-container [role="option"]:hover,
.gradio-container [role="option"][aria-selected="true"] {
  background: var(--sm-accent-soft) !important;
  color: var(--sm-text) !important;
}

/* Compact slim top header */
#speakmate-header {
  display: flex !important;
  flex-direction: column !important;
  gap: 2px !important;
  background: var(--sm-surface) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 12px !important;
  padding: 10px 16px !important;
  margin-bottom: 10px !important;
  box-shadow: var(--sm-shadow) !important;
}

#speakmate-header h1 {
  margin: 0 !important;
  letter-spacing: -0.02em;
}

/* Centered login/register shell */
#speakmate-auth-shell {
  max-width: 880px !important;
  margin: 18px auto !important;
  background: var(--sm-surface) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 16px !important;
  padding: 24px !important;
  box-shadow: var(--sm-shadow) !important;
}

.sm-auth-card {
  background: var(--sm-surface-2) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 12px !important;
  padding: 18px !important;
}

/* Left sidebar (ChatGPT-style compact rail) */
#speakmate-sidebar {
  background: var(--sm-surface) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 14px !important;
  padding: 12px !important;
  box-shadow: var(--sm-shadow) !important;
  gap: 8px !important;
}

#speakmate-history-list .wrap {
  display: flex !important;
  flex-direction: column !important;
  gap: 4px !important;
  background: transparent !important;
  border: none !important;
}

#speakmate-history-list label {
  width: 100% !important;
  padding: 7px 10px !important;
  border-radius: 8px !important;
  border: 1px solid transparent !important;
  background: var(--sm-surface-2) !important;
  color: var(--sm-text) !important;
  cursor: pointer !important;
  font-size: calc(var(--sm-font-size) * 0.88) !important;
}

#speakmate-history-list label.selected,
#speakmate-history-list label:hover {
  border-color: var(--sm-accent) !important;
  background: var(--sm-accent-soft) !important;
}

/* Central spacious chat & compact composer */
#speakmate-main-chat {
  background: var(--sm-surface) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 14px !important;
  padding: 14px !important;
  box-shadow: var(--sm-shadow) !important;
}

.gradio-container .chatbot,
.gradio-container .chatbot .wrapper {
  background: var(--sm-bg) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 12px !important;
}

.gradio-container .chatbot .message.user {
  background: var(--sm-user-bubble) !important;
  color: var(--sm-text) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 14px !important;
}

.gradio-container .chatbot .message.bot {
  background: var(--sm-bot-bubble) !important;
  color: var(--sm-text) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 14px !important;
}

/* Right feedback column with separate cards */
#speakmate-feedback-panel {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  gap: 10px !important;
}

.sm-feedback-card,
.sm-card {
  background: var(--sm-surface) !important;
  border: 1px solid var(--sm-border) !important;
  border-radius: 12px !important;
  padding: 12px 14px !important;
  box-shadow: var(--sm-shadow) !important;
}

/* Tables & tabs */
.gradio-container table {
  background: var(--sm-surface) !important;
  color: var(--sm-text) !important;
  border-collapse: collapse !important;
}

.gradio-container thead th {
  background: var(--sm-surface-2) !important;
  color: var(--sm-text) !important;
  border-bottom: 1px solid var(--sm-border) !important;
}

.gradio-container tbody td {
  color: var(--sm-text) !important;
  border-bottom: 1px solid var(--sm-border) !important;
}

.gradio-container .tab-nav {
  border-bottom: 1px solid var(--sm-border) !important;
}

.gradio-container .tab-nav button {
  color: var(--sm-muted) !important;
  border-radius: 8px 8px 0 0 !important;
}

.gradio-container .tab-nav button.selected {
  color: var(--sm-accent) !important;
  border-bottom: 2px solid var(--sm-accent) !important;
  font-weight: 600 !important;
}

/* Buttons */
.gradio-container button.primary {
  background: var(--sm-accent) !important;
  border-color: var(--sm-accent) !important;
  color: #ffffff !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
}

.gradio-container button.primary:hover {
  background: var(--sm-accent-hover) !important;
  border-color: var(--sm-accent-hover) !important;
}

.gradio-container button.secondary {
  background: var(--sm-surface-2) !important;
  border: 1px solid var(--sm-border) !important;
  color: var(--sm-text) !important;
  border-radius: 10px !important;
}

.gradio-container button.secondary:hover {
  border-color: var(--sm-accent) !important;
  background: var(--sm-accent-soft) !important;
}

.sm-nav-btn {
  width: 100%;
  justify-content: flex-start !important;
}

/* My Progress KPI grid & activity bar chart */
.sm-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px;
  margin: 10px 0 14px 0;
}

.sm-kpi-card {
  background: var(--sm-surface);
  border: 1px solid var(--sm-border);
  border-radius: 12px;
  padding: 12px 14px;
  box-shadow: var(--sm-shadow);
}

.sm-kpi-label {
  font-size: 0.8em;
  color: var(--sm-muted);
  margin-bottom: 4px;
}

.sm-kpi-value {
  font-size: 1.25em;
  font-weight: 700;
  color: var(--sm-text);
}

.sm-chart-card {
  background: var(--sm-surface);
  border: 1px solid var(--sm-border);
  border-radius: 12px;
  padding: 14px;
  margin-bottom: 12px;
}

.sm-chart-row {
  display: grid;
  grid-template-columns: 170px 1fr 130px;
  align-items: center;
  gap: 10px;
  margin: 7px 0;
}

.sm-chart-track {
  height: 10px;
  background: var(--sm-surface-2);
  border-radius: 999px;
  overflow: hidden;
  border: 1px solid var(--sm-border);
}

.sm-chart-fill {
  height: 100%;
  background: var(--sm-accent);
  border-radius: 999px;
}

@media (max-width: 960px) {
  .gradio-container {
    padding: 8px 10px !important;
  }
  #speakmate-workspace-row,
  #speakmate-practice-split {
    flex-direction: column !important;
  }
  #speakmate-sidebar,
  #speakmate-main-chat,
  #speakmate-feedback-panel {
    width: 100% !important;
    min-width: 0 !important;
  }
  .sm-chart-row {
    grid-template-columns: 1fr;
    gap: 4px;
  }
}
"""


_SHARED_JS_HELPER = f"""
const cfg = {_CONFIG_JSON};
const applyPrefs = (raw) => {{
  const prefs = Object.assign({{}}, cfg.defaults, raw || {{}});
  const themeChoice = String(prefs.theme || cfg.defaults.theme);
  let resolvedTheme = themeChoice.toLowerCase();
  if (resolvedTheme === "system") {{
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    resolvedTheme = prefersDark ? "dark" : "light";
  }}
  if (!["light", "dark", "soft"].includes(resolvedTheme)) {{
    resolvedTheme = "light";
  }}
  const accentObj = cfg.accents[prefs.accent] || cfg.accents[cfg.defaults.accent];
  const fontVal = cfg.fonts[prefs.font] || cfg.fonts[cfg.defaults.font];
  const sizeNum = Math.min(20, Math.max(14, Number(prefs.textSize || cfg.defaults.textSize) || 16));
  const root = document.documentElement;
  root.setAttribute("data-sm-theme", resolvedTheme);
  root.classList.toggle("dark", resolvedTheme === "dark");
  if (document.body) document.body.classList.toggle("dark", resolvedTheme === "dark");
  root.style.setProperty("--sm-accent", accentObj.primary);
  root.style.setProperty("--sm-accent-hover", accentObj.hover);
  root.style.setProperty("--sm-accent-soft", accentObj.soft);
  root.style.setProperty("--sm-font", fontVal);
  root.style.setProperty("--sm-font-size", sizeNum + "px");
  return {{
    theme: ["Light", "Dark", "Soft", "System"].includes(prefs.theme) ? prefs.theme : cfg.defaults.theme,
    accent: cfg.accents[prefs.accent] ? prefs.accent : cfg.defaults.accent,
    font: cfg.fonts[prefs.font] ? prefs.font : cfg.defaults.font,
    textSize: sizeNum,
  }};
}};
"""

INIT_APPEARANCE_JS = f"""
() => {{
{_SHARED_JS_HELPER}
  let saved = null;
  try {{
    const raw = window.localStorage.getItem(cfg.storageKey);
    if (raw) saved = JSON.parse(raw);
  }} catch (_e) {{
    saved = null;
  }}
  const applied = applyPrefs(saved);
  if (!window.__speakmateSystemThemeListener && window.matchMedia) {{
    window.__speakmateSystemThemeListener = true;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => {{
      try {{
        const cur = JSON.parse(window.localStorage.getItem(cfg.storageKey) || "{{}}");
        if (cur.theme === "System") applyPrefs(cur);
      }} catch (_e) {{}}
    }};
    if (mq.addEventListener) mq.addEventListener("change", onChange);
  }}
  const status = "_Appearance: " + applied.theme + " theme · " + applied.accent + " · " + applied.font + " · " + applied.textSize + " px (saved locally in this browser)._";
  return [applied.theme, applied.accent, applied.font, applied.textSize, status];
}}
"""

APPLY_APPEARANCE_JS = f"""
(theme, accent, font, textSize) => {{
{_SHARED_JS_HELPER}
  const applied = applyPrefs({{ theme, accent, font, textSize }});
  try {{
    window.localStorage.setItem(cfg.storageKey, JSON.stringify(applied));
  }} catch (_e) {{}}
  const status = "_Appearance: " + applied.theme + " theme · " + applied.accent + " · " + applied.font + " · " + applied.textSize + " px (saved locally in this browser)._";
  return status;
}}
"""

RESET_APPEARANCE_JS = f"""
() => {{
{_SHARED_JS_HELPER}
  const applied = applyPrefs(cfg.defaults);
  try {{
    window.localStorage.removeItem(cfg.storageKey);
  }} catch (_e) {{}}
  const status = "_Appearance reset to defaults: " + applied.theme + " theme · " + applied.accent + " · " + applied.font + " · " + applied.textSize + " px._";
  return [applied.theme, applied.accent, applied.font, applied.textSize, status];
}}
"""

SET_AUTH_COOKIE_JS = """
async (exchangeCode) => {
  const code = String(exchangeCode || "").trim();
  if (!code) return "";
  try {
    await fetch("/speakmate-auth/set-cookie", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code })
    });
  } catch (_e) {}
  return "";
}
"""

CLEAR_AUTH_COOKIE_JS = """
async () => {
  try {
    await fetch("/speakmate-auth/clear-cookie", {
      method: "POST",
      credentials: "same-origin"
    });
  } catch (_e) {}
  return "";
}
"""
