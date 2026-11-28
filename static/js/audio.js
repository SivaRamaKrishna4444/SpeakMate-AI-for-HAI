(() => {
  "use strict";

  const MAX_SECONDS = 60;
  const TARGET_SAMPLE_RATE = 16000;
  const DEFAULT_SILENCE_SECONDS = 3;
  const MIN_SILENCE_SECONDS = 2;
  const MAX_SILENCE_SECONDS = 5;
  const VOICE_PREFS_KEY = "speakmate_voice_prefs_v1";

  function getPrefs() {
    const defaults = { autoStopEnabled: true, silenceSeconds: DEFAULT_SILENCE_SECONDS };
    try {
      const raw = window.localStorage ? window.localStorage.getItem(VOICE_PREFS_KEY) : null;
      if (!raw) return defaults;
      const parsed = JSON.parse(raw);
      return {
        autoStopEnabled: parsed.autoStopEnabled !== false,
        silenceSeconds: clamp(
          Number(parsed.silenceSeconds ?? DEFAULT_SILENCE_SECONDS) || DEFAULT_SILENCE_SECONDS,
          MIN_SILENCE_SECONDS,
          MAX_SILENCE_SECONDS
        ),
      };
    } catch (_e) {
      return defaults;
    }
  }

  function savePrefs(next) {
    const clean = {
      autoStopEnabled: next && next.autoStopEnabled !== false,
      silenceSeconds: clamp(
        Number((next && next.silenceSeconds) ?? DEFAULT_SILENCE_SECONDS) || DEFAULT_SILENCE_SECONDS,
        MIN_SILENCE_SECONDS,
        MAX_SILENCE_SECONDS
      ),
    };
    try {
      if (window.localStorage) {
        window.localStorage.setItem(VOICE_PREFS_KEY, JSON.stringify(clean));
      }
    } catch (_e) {}
    return clean;
  }

  let mediaStream = null;
  let audioCtx = null;
  let sourceNode = null;
  let processorNode = null;
  let recordedChunks = [];
  let timerId = null;
  let startTime = 0;
  let currentBlob = null;
  let lastMeta = { speechDetected: false, reason: "idle", durationSec: 0 };
  let onStopCallback = null;
  let onTickCallback = null;
  let onStateCallback = null;
  let vad = null;
  let stopHandled = false;

  function clamp(val, min, max) {
    return Math.min(max, Math.max(min, val));
  }

  function computeRms(samples) {
    if (!samples || !samples.length) return 0;
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      sumSq += s * s;
    }
    return Math.sqrt(sumSq / samples.length);
  }

  function createVadDetector(options = {}) {
    const autoStopEnabled = options.autoStopEnabled !== false;
    const silenceSec = clamp(
      Number(options.silenceSeconds ?? DEFAULT_SILENCE_SECONDS) || DEFAULT_SILENCE_SECONDS,
      MIN_SILENCE_SECONDS,
      MAX_SILENCE_SECONDS
    );
    const silenceDurationMs = silenceSec * 1000;
    const speechConfirmMs = Math.max(80, Number(options.speechConfirmMs ?? 180));
    const minThreshold = Number(options.minThreshold ?? 0.0065);
    const maxThreshold = Number(options.maxThreshold ?? 0.065);
    const noiseMultiplier = Number(options.noiseMultiplier ?? 2.3);

    let noiseFloor = 0.003;
    let firstFrame = true;
    let speechMs = 0;
    let silenceMs = 0;
    let speechDetected = false;
    let state = "listening";

    function processFrame(samples, frameMs) {
      const dt = Math.max(1, Number(frameMs) || 85);
      const rms = computeRms(samples);

      if (firstFrame) {
        firstFrame = false;
        // Seed noise floor conservatively so immediate speech is never treated as background noise.
        noiseFloor = clamp(rms * 0.65, 0.0015, 0.015);
      }

      const speechThreshold = clamp(noiseFloor * noiseMultiplier, minThreshold, maxThreshold);
      const silenceThreshold = Math.max(noiseFloor * 1.4, speechThreshold * 0.65);

      // Asymmetric noise-floor adaptation: drop quickly in quiet rooms, rise slowly only on non-speech frames.
      if (rms < noiseFloor) {
        noiseFloor = noiseFloor * 0.8 + rms * 0.2;
      } else if (rms < speechThreshold) {
        noiseFloor = noiseFloor * 0.985 + rms * 0.015;
      }

      const uncertainNoise = noiseFloor > 0.032;
      let shouldAutoStop = false;

      if (rms >= speechThreshold) {
        speechMs += dt;
        silenceMs = 0;
        if (speechMs >= speechConfirmMs) {
          speechDetected = true;
          state = "speaking";
        }
      } else if (speechDetected && rms < silenceThreshold) {
        if (!uncertainNoise) {
          silenceMs += dt;
        }
        state = uncertainNoise ? "speaking" : "silence_countdown";
        if (autoStopEnabled && !uncertainNoise && silenceMs >= silenceDurationMs) {
          shouldAutoStop = true;
        }
      } else if (!speechDetected) {
        speechMs = Math.max(0, speechMs - dt * 0.35);
        state = "listening";
      }

      const silenceRemainingSec = speechDetected && state === "silence_countdown"
        ? Math.max(0, Math.ceil((silenceDurationMs - silenceMs) / 1000))
        : silenceSec;

      return {
        state,
        rms,
        noiseFloor,
        speechThreshold,
        speechDetected,
        silenceMs,
        silenceRemainingSec,
        uncertainNoise,
        shouldAutoStop,
      };
    }

    return {
      processFrame,
      hasSpeech: () => speechDetected,
      getState: () => state,
    };
  }

  function downsampleBuffer(buffer, inputRate, outputRate) {
    if (outputRate >= inputRate) return buffer;
    const ratio = inputRate / outputRate;
    const newLen = Math.round(buffer.length / ratio);
    const result = new Float32Array(newLen);
    let offsetResult = 0;
    let offsetBuffer = 0;
    while (offsetResult < newLen) {
      const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
      let accum = 0;
      let count = 0;
      for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
        accum += buffer[i];
        count++;
      }
      result[offsetResult] = count > 0 ? accum / count : 0;
      offsetResult++;
      offsetBuffer = nextOffsetBuffer;
    }
    return result;
  }

  function encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);
    let offset = 44;
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
    return new Blob([view], { type: "audio/wav" });
  }

  function releaseHardware() {
    if (timerId) {
      window.clearInterval(timerId);
      timerId = null;
    }
    if (processorNode) {
      try {
        processorNode.disconnect();
      } catch (_e) {}
      processorNode = null;
    }
    if (sourceNode) {
      try {
        sourceNode.disconnect();
      } catch (_e) {}
      sourceNode = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => {
        try {
          t.stop();
        } catch (_e) {}
      });
      mediaStream = null;
    }
    if (audioCtx) {
      try {
        audioCtx.close();
      } catch (_e) {}
      audioCtx = null;
    }
  }

  function finalizeRecording(reason = "manual") {
    if (stopHandled) {
      return currentBlob;
    }
    stopHandled = true;

    const speechDetected = vad ? vad.hasSpeech() : false;
    const durationSec = startTime ? Math.max(0, (Date.now() - startTime) / 1000) : 0;

    if (!audioCtx && recordedChunks.length === 0) {
      releaseHardware();
      lastMeta = { speechDetected, reason, durationSec };
      return currentBlob;
    }
    const inputRate = audioCtx ? audioCtx.sampleRate : TARGET_SAMPLE_RATE;
    releaseHardware();

    let totalLen = 0;
    for (const c of recordedChunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let pos = 0;
    for (const c of recordedChunks) {
      merged.set(c, pos);
      pos += c.length;
    }
    recordedChunks = [];
    if (merged.length === 0) {
      currentBlob = null;
      lastMeta = { speechDetected: false, reason, durationSec };
      return null;
    }
    const down = downsampleBuffer(merged, inputRate, TARGET_SAMPLE_RATE);
    currentBlob = encodeWav(down, TARGET_SAMPLE_RATE);
    lastMeta = { speechDetected, reason, durationSec };
    return currentBlob;
  }

  async function startRecording(onTick, onAutoStop, options = {}) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Microphone recording is not supported in this browser.");
    }
    releaseHardware();
    currentBlob = null;
    recordedChunks = [];
    stopHandled = false;
    onTickCallback = onTick;
    onStopCallback = onAutoStop;
    onStateCallback = typeof options.onStateChange === "function" ? options.onStateChange : null;

    vad = createVadDetector({
      autoStopEnabled: options.autoStopEnabled !== false,
      silenceSeconds: options.silenceSeconds ?? DEFAULT_SILENCE_SECONDS,
    });
    lastMeta = { speechDetected: false, reason: "recording", durationSec: 0 };

    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const Ctx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new Ctx();
    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
    const frameMs = (4096 / (audioCtx.sampleRate || 48000)) * 1000;
    let lastEmitKey = "";

    processorNode.onaudioprocess = (ev) => {
      if (stopHandled) return;
      const ch = ev.inputBuffer.getChannelData(0);
      const copy = new Float32Array(ch);
      recordedChunks.push(copy);

      const status = vad.processFrame(copy, frameMs);
      const emitKey = `${status.state}:${status.silenceRemainingSec}`;
      if (onStateCallback && emitKey !== lastEmitKey) {
        lastEmitKey = emitKey;
        onStateCallback(status);
      }
      if (status.shouldAutoStop) {
        const blob = finalizeRecording("silence");
        if (onStopCallback) onStopCallback(blob, lastMeta);
      }
    };
    sourceNode.connect(processorNode);
    processorNode.connect(audioCtx.destination);

    startTime = Date.now();
    if (onStateCallback) {
      onStateCallback({
        state: "listening",
        speechDetected: false,
        silenceRemainingSec: Number(options.silenceSeconds ?? DEFAULT_SILENCE_SECONDS),
      });
    }
    timerId = window.setInterval(() => {
      if (stopHandled) return;
      const elapsed = Math.min(MAX_SECONDS, Math.floor((Date.now() - startTime) / 1000));
      if (onTickCallback) onTickCallback(elapsed);
      if (elapsed >= MAX_SECONDS) {
        const blob = finalizeRecording("max_duration");
        if (onStopCallback) onStopCallback(blob, lastMeta);
      }
    }, 250);
  }

  function stopRecording() {
    return finalizeRecording("manual");
  }

  function clear() {
    stopHandled = true;
    releaseHardware();
    recordedChunks = [];
    currentBlob = null;
    vad = null;
    lastMeta = { speechDetected: false, reason: "cleared", durationSec: 0 };
  }

  window.addEventListener("beforeunload", releaseHardware);

  window.SpeakMateAudio = {
    MAX_SECONDS,
    DEFAULT_SILENCE_SECONDS,
    MIN_SILENCE_SECONDS,
    MAX_SILENCE_SECONDS,
    startRecording,
    stopRecording,
    clear,
    getBlob: () => currentBlob,
    getLastMeta: () => Object.assign({}, lastMeta),
    isRecording: () => Boolean(mediaStream),
    getPrefs,
    savePrefs,
    _createVadDetector: createVadDetector,
  };
})();
