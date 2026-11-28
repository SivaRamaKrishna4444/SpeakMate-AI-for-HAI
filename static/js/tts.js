(() => {
  "use strict";

  const DEFAULT_VOICE = "Browser Default (Auto English)";
  let voices = [];
  let latestText = "";
  let statusEl = null;
  let voiceSelectEl = null;
  let notifyFn = null;

  function setStatus(msg) {
    if (statusEl) statusEl.textContent = msg || "";
  }

  function supported() {
    return typeof window !== "undefined" && "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
  }

  function refreshVoices() {
    if (!supported() || !voiceSelectEl) {
      setStatus("Browser speech synthesis is unavailable.");
      return;
    }
    const all = window.speechSynthesis.getVoices() || [];
    const english = all.filter((v) => (v.lang || "").toLowerCase().startsWith("en"));
    voices = english.length ? english : all;
    const prev = voiceSelectEl.value || DEFAULT_VOICE;
    voiceSelectEl.innerHTML = "";

    const defOpt = document.createElement("option");
    defOpt.value = DEFAULT_VOICE;
    defOpt.textContent = DEFAULT_VOICE;
    voiceSelectEl.appendChild(defOpt);

    for (const v of voices) {
      const opt = document.createElement("option");
      opt.value = `${v.name} (${v.lang})`;
      opt.textContent = `${v.name} (${v.lang})`;
      voiceSelectEl.appendChild(opt);
    }
    if ([...voiceSelectEl.options].some((o) => o.value === prev)) {
      voiceSelectEl.value = prev;
    }
    setStatus(voices.length ? `${voices.length} browser voice(s) ready.` : "Loading browser voices...");
  }

  function stop() {
    if (supported()) {
      try {
        window.speechSynthesis.cancel();
      } catch (_e) {}
    }
    setStatus("Playback stopped.");
  }

  function speak(text, rate = 1.0) {
    const cleaned = String(text || "").trim();
    if (!cleaned) {
      setStatus("No AI reply available to speak.");
      return;
    }
    latestText = cleaned;
    if (!supported()) {
      setStatus("Browser speech synthesis is unavailable.");
      return;
    }
    try {
      window.speechSynthesis.cancel();
      const utt = new SpeechSynthesisUtterance(cleaned);
      utt.rate = Math.min(1.25, Math.max(0.75, Number(rate) || 1.0));
      const chosen = voiceSelectEl ? voiceSelectEl.value : DEFAULT_VOICE;
      if (chosen && chosen !== DEFAULT_VOICE) {
        const match = voices.find((v) => `${v.name} (${v.lang})` === chosen);
        if (match) {
          utt.voice = match;
          utt.lang = match.lang;
        }
      } else {
        const en = voices.find((v) => (v.lang || "").toLowerCase().startsWith("en"));
        if (en) {
          utt.voice = en;
          utt.lang = en.lang;
        } else {
          utt.lang = "en-US";
        }
      }
      utt.onstart = () => setStatus("Speaking AI response...");
      utt.onend = () => setStatus("Finished speaking.");
      utt.onerror = () => {
        const msg = "Browser blocked or interrupted playback. Use Replay AI Voice.";
        setStatus(msg);
        if (notifyFn) notifyFn("warning", msg, "Voice Playback");
      };
      window.speechSynthesis.speak(utt);
    } catch (_e) {
      const msg = "Could not start browser voice playback.";
      setStatus(msg);
      if (notifyFn) notifyFn("error", msg, "Voice Playback");
    }
  }

  function init(selectEl, statusTargetEl, onNotify = null) {
    voiceSelectEl = selectEl;
    statusEl = statusTargetEl;
    notifyFn = typeof onNotify === "function" ? onNotify : null;
    refreshVoices();
    if (supported() && "onvoiceschanged" in window.speechSynthesis) {
      window.speechSynthesis.onvoiceschanged = refreshVoices;
    }
  }

  window.SpeakMateTTS = {
    init,
    refreshVoices,
    speak,
    stop,
    setLatestText: (t) => {
      latestText = String(t || "").trim();
    },
    replayLatest: (rate) => speak(latestText, rate),
  };
})();
