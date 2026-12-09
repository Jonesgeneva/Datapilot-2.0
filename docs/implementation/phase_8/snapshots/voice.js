// DataPilot Phase 7 — browser voice controllers (Web Speech API). Pure logic lives in voice-core.js.
// Privacy: DataPilot never uses getUserMedia/MediaRecorder and never uploads or stores audio. The browser's
// own SpeechRecognition handles the microphone; recording only starts from an explicit user click.
import { detectSupport, classifyRecognitionError, pickBestAlternative, chooseVoice, clampRate } from "./voice-core.js";

export const MAX_LISTEN_MS = 20000;
const SR = () => window.SpeechRecognition || window.webkitSpeechRecognition;

export const prefs = {
  get(k, d) { try { const v = localStorage.getItem("dp_voice_" + k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("dp_voice_" + k, JSON.stringify(v)); } catch { /* storage blocked: preferences just won't persist */ } },
};

export const support = () => detectSupport({
  SpeechRecognition: window.SpeechRecognition, webkitSpeechRecognition: window.webkitSpeechRecognition,
  speechSynthesis: window.speechSynthesis, isSecureContext: window.isSecureContext, userAgent: navigator.userAgent, onLine: navigator.onLine,
});

/** 'granted' | 'denied' | 'prompt' | 'unknown' (Permissions API for microphone isn't available everywhere). */
export async function micPermission() {
  try { return (await navigator.permissions.query({ name: "microphone" })).state; } catch { return "unknown"; }
}
/**
 * Chrome's on-device recognition probe (SpeechRecognition.available) is DISABLED.
 * Found during Phase 8 browser verification: calling it with {processLocally:true} crashed the renderer of the
 * Chromium build used for testing, and it ran every time the Ask page opened. The feature was optional and never
 * verified, so it now always reports 'unsupported' (the UI hides the on-device option). Standard online
 * recognition is unaffected. Re-enable only after testing on real Chrome, and never at page load.
 */
export const ON_DEVICE_PROBE_ENABLED = false;
export async function onDeviceStatus(lang) {
  if (!ON_DEVICE_PROBE_ENABLED) return "unsupported";
  try {
    const R = SR();
    if (R && typeof R.available === "function") return await R.available({ langs: [lang], processLocally: true });
  } catch { /* API not present or rejected */ }
  return "unsupported";
}

/** One recording at a time. Handlers: onState(state), onInterim(text), onResult({text,confidence,alternatives}), onError(classified). */
export class Recognizer {
  constructor(h) { this.h = h; this.state = "idle"; this.rec = null; this.timer = null; }
  _set(s) { this.state = s; this.h.onState?.(s); }
  get active() { return this.state !== "idle"; }

  start({ lang = "en-US", onDevice = false } = {}) {
    if (this.active) return;
    const R = SR();
    if (!R) return this.h.onError(classifyRecognitionError("unsupported"));
    this._finals = []; this._err = null; this._cancelled = false; this._lastInterim = "";
    let rec;
    try { rec = new R(); } catch { return this.h.onError(classifyRecognitionError("unsupported")); }
    rec.lang = lang; rec.continuous = false; rec.interimResults = true; rec.maxAlternatives = 3;
    if (onDevice) { try { rec.processLocally = true; } catch { /* ignore */ } }
    rec.onstart = () => { this._set("listening"); this.timer = setTimeout(() => this.stop(), MAX_LISTEN_MS); };
    rec.onresult = (e) => {
      const finals = []; let interim = "";
      for (let i = 0; i < e.results.length; i++) {
        const r = e.results[i];
        if (r.isFinal) finals.push([...r].map(a => ({ transcript: a.transcript, confidence: a.confidence })));
        else interim += r[0].transcript;
      }
      this._finals = finals;
      this._lastInterim = (finals.map(f => f[0].transcript).join(" ") + " " + interim).trim();
      this.h.onInterim?.(this._lastInterim);
    };
    rec.onerror = (e) => { this._err = e.error; };
    rec.onend = () => {
      clearTimeout(this.timer); this.rec = null;
      if (this._cancelled) return this._set("idle");
      if (this._err && this._err !== "no-speech" && this._err !== "aborted") { this._set("idle"); return this.h.onError(classifyRecognitionError(this._err)); }
      const parts = this._finals.map(pickBestAlternative).filter(p => p.text);
      let text = parts.map(p => p.text).join(" ").trim(), confidence = null, alternatives = [];
      if (parts.length) {
        const cs = parts.map(p => p.confidence).filter(c => typeof c === "number");
        confidence = cs.length ? Math.min(...cs) : null;       // conservative: weakest segment decides
        if (parts.length === 1) alternatives = parts[0].alternatives;
      } else if (this._lastInterim) { text = this._lastInterim; }   // stopped before the engine finalised: keep, but unknown confidence
      this._set("idle");
      if (!text) return this.h.onError(classifyRecognitionError("no-speech"));
      this.h.onResult({ text, confidence, alternatives });
    };
    try { this.rec = rec; this._set("starting"); rec.start(); }
    catch { this.rec = null; this._set("idle"); this.h.onError(classifyRecognitionError("unknown")); }
  }
  /** Stop listening and deliver what was heard. */
  stop() { if (this.rec && this.state === "listening") { this._set("processing"); try { this.rec.stop(); } catch { /* already stopped */ } } }
  /** Abort without delivering anything. */
  cancel() { this._cancelled = true; clearTimeout(this.timer); if (this.rec) { try { this.rec.abort(); } catch { /* ignore */ } } else this._set("idle"); }
}

/** Text-to-speech wrapper with stale-event protection and async voice loading. */
export const speaker = {
  supported: "speechSynthesis" in window,
  voices: [], current: null, listeners: new Set(),
  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); },
  _emit() { this.listeners.forEach(f => { try { f(this.speaking); } catch { /* listener error must not break speech */ } }); },
  get speaking() { return !!this.current; },
  loadVoices() {
    if (!this.supported) return Promise.resolve([]);
    const synth = window.speechSynthesis;
    const grab = () => (this.voices = synth.getVoices().map(v => ({ name: v.name, lang: v.lang, default: v.default, localService: v.localService, _v: v })));
    if (grab().length) return Promise.resolve(this.voices);
    return new Promise(res => {
      const done = () => { synth.removeEventListener?.("voiceschanged", done); res(grab()); };
      synth.addEventListener?.("voiceschanged", done); setTimeout(done, 1500);   // some browsers never fire the event
    });
  },
  speak(text, { voiceName = "", rate = 1, onstart, onend, onerror } = {}) {
    if (!this.supported || !text) return false;
    const synth = window.speechSynthesis;
    this.stop();
    const u = new SpeechSynthesisUtterance(text);
    const v = chooseVoice(this.voices, { name: voiceName, lang: "en-US" });
    if (v) { u.voice = v._v; u.lang = v.lang; } else u.lang = "en-US";
    u.rate = clampRate(rate);
    this.current = u; this._emit();
    const finish = (cb, arg) => { if (this.current === u) { this.current = null; this._emit(); } cb?.(arg); };
    u.onstart = () => { if (this.current === u) onstart?.(); };
    u.onend = () => finish(onend);
    u.onerror = (e) => finish(onerror, e.error === "canceled" || e.error === "interrupted" ? null : e.error);
    setTimeout(() => { if (this.current === u) synth.speak(u); }, 40);   // Chrome drops speak() issued right after cancel()
    return true;
  },
  stop() { if (!this.supported) return; const had = this.current; this.current = null; window.speechSynthesis.cancel(); if (had) this._emit(); },
};
