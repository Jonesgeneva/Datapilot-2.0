(() => {
  const w = window;
  w.__sr = { instances: [], startCount: 0, aborts: 0, stops: 0, langs: [],
    cfg: { interim: "show top five", final: [["show top five records by profit", 0.93], ["show top 5 records by profit", 0.9], ["show tap five records by profit", 0.5]], finalAt: 900, error: null } };
  const mk = (items, isFinal) => { const r = items.map(([t, c]) => ({ transcript: t, confidence: c })); r.isFinal = isFinal; return r; };
  class SR {
    constructor() { w.__sr.instances.push(this); this._t = []; this._done = false; this.lang = ""; }
    _at(ms, f) { this._t.push(setTimeout(f, ms)); }
    _final() { const c = w.__sr.cfg; if (c.final && !this._delivered) { this._delivered = true; this.onresult && this.onresult({ results: [mk(c.final, true)] }); } }
    start() {
      const c = w.__sr.cfg; w.__sr.startCount++; w.__sr.langs.push(this.lang);
      this._at(100, () => this.onstart && this.onstart());
      if (c.interim) this._at(300, () => this.onresult && this.onresult({ results: [mk([[c.interim, 0]], false)] }));
      if (c.error) { this._at(450, () => { this.onerror && this.onerror({ error: c.error }); this.onend && this.onend(); }); return; }
      if (c.final) { this._at(c.finalAt, () => { this._final(); this._at(80, () => this.onend && this.onend()); }); }
      else this._at(700, () => this.onend && this.onend());
    }
    stop() { w.__sr.stops++; this._t.forEach(clearTimeout); setTimeout(() => { this._final(); this.onend && this.onend(); }, 20); }
    abort() { w.__sr.aborts++; this._t.forEach(clearTimeout); setTimeout(() => this.onend && this.onend(), 10); }
  }
  w.SpeechRecognition = w.webkitSpeechRecognition = SR;
  w.__tts = { spoken: [], cancels: 0, duration: 2500 };
  class U { constructor(t) { this.text = t; this.voice = null; this.rate = 1; this.lang = ""; } }
  w.SpeechSynthesisUtterance = U;
  const synth = { _cur: null,
    getVoices() { return [{ name: "Mock English (US)", lang: "en-US", default: true, localService: true }, { name: "Mock Tamil", lang: "ta-IN", default: false, localService: true }]; },
    speak(u) { this._cur = u; w.__tts.spoken.push({ text: u.text, voice: u.voice && u.voice.name, rate: u.rate }); setTimeout(() => u.onstart && u.onstart(), 10);
      this._tm = setTimeout(() => { if (this._cur === u) { this._cur = null; u.onend && u.onend({}); } }, w.__tts.duration); },
    cancel() { w.__tts.cancels++; clearTimeout(this._tm); const u = this._cur; this._cur = null; if (u && u.onerror) u.onerror({ error: "canceled" }); },
    addEventListener() {}, removeEventListener() {} };
  Object.defineProperty(w, "speechSynthesis", { value: synth, configurable: true });
  w.__perm = "prompt";
  try { navigator.permissions.query = async () => ({ state: w.__perm }); } catch (e) {}
})();
