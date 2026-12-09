// DataPilot Phase 7 — voice logic with NO DOM / browser-global dependencies.
// Pure functions so they can be unit-tested in Node (tests/js/voice_core.test.mjs).

/** Recognition languages offered in the UI. Support depends on the browser + its speech service; never guaranteed. */
export const LANGUAGES = [
  { code: "en-US", label: "English (US)" },
  { code: "en-GB", label: "English (UK)" },
  { code: "en-IN", label: "English (India)" },
  { code: "ta-IN", label: "Tamil · தமிழ்" },
  { code: "hi-IN", label: "Hindi · हिन्दी" },
  { code: "te-IN", label: "Telugu · తెలుగు" },
  { code: "kn-IN", label: "Kannada · ಕನ್ನಡ" },
  { code: "ml-IN", label: "Malayalam · മലയാളം" },
  { code: "mr-IN", label: "Marathi · मराठी" },
  { code: "bn-IN", label: "Bengali · বাংলা" },
  { code: "gu-IN", label: "Gujarati · ગુજરાતી" },
];
export const isEnglish = (code) => /^en(-|$)/i.test(code || "");
export const langLabel = (code) => (LANGUAGES.find(l => l.code === code) || { label: code }).label;
export const MAX_QUERY_CHARS = 500;
export const CONFIDENCE_THRESHOLD = 0.7;

/* ───────────── browser capability detection ───────────── */
export function detectBrowser(ua = "") {
  if (/Edg\//.test(ua)) return "edge";
  if (/OPR\/|Opera/.test(ua)) return "opera";
  if (/Firefox\//.test(ua)) return "firefox";
  if (/Chrome\/|CriOS\//.test(ua)) return "chrome";
  if (/Safari\//.test(ua)) return "safari";
  return "other";
}
const SERVICE = { chrome: "Google", edge: "Microsoft", opera: "Google", safari: "Apple", firefox: null, other: null };

/** env = { SpeechRecognition?, webkitSpeechRecognition?, speechSynthesis?, isSecureContext?, userAgent?, onLine? } */
export function detectSupport(env = {}) {
  const browser = detectBrowser(env.userAgent || "");
  const recognition = !!(env.SpeechRecognition || env.webkitSpeechRecognition);
  const synthesis = !!env.speechSynthesis;
  const secure = env.isSecureContext !== false;
  const issues = [];
  if (!recognition) {
    issues.push(browser === "firefox"
      ? "Firefox does not provide speech recognition. Use Chrome or Edge for voice input — typing still works."
      : "This browser does not provide speech recognition. Use a recent Chrome or Edge for voice input — typing still works.");
  } else if (!secure) {
    issues.push("Microphone access needs a secure page (https:// or http://localhost). Open DataPilot at http://localhost:8000.");
  }
  if (!synthesis) issues.push("This browser cannot read answers aloud (speech synthesis unavailable).");
  const usable = recognition && secure;
  return { browser, recognition, synthesis, secure, usable, service: SERVICE[browser],
    needsInternet: usable && browser !== "firefox", offline: env.onLine === false, issues };
}

/* ───────────── recognition errors ───────────── */
export function classifyRecognitionError(code) {
  switch (code) {
    case "not-allowed":
      return { kind: "permission", retry: false, title: "Microphone blocked",
        message: "DataPilot doesn't have permission to use the microphone. Click the lock icon in the address bar, allow the microphone for this site, then try again." };
    case "service-not-allowed":
      return { kind: "permission", retry: false, title: "Speech service blocked",
        message: "The browser's speech recognition service is disabled or blocked (for example by a browser setting or organisation policy)." };
    case "audio-capture":
      return { kind: "device", retry: true, title: "No microphone found",
        message: "No working microphone was detected. Plug one in, check your system sound settings, and try again." };
    case "network":
      return { kind: "network", retry: true, title: "Speech service unreachable",
        message: "Browser speech recognition needs an internet connection (the audio is processed by your browser's online speech service). Check your connection and try again, or type your question." };
    case "no-speech":
      return { kind: "empty", retry: true, title: "I didn't hear anything",
        message: "No speech was detected. Check that the right microphone is selected, speak after the red indicator appears, and try again." };
    case "language-not-supported":
      return { kind: "language", retry: false, title: "Language not supported",
        message: "This browser can't recognise the selected language. Choose another language, or type your question." };
    case "unsupported":
      return { kind: "unsupported", retry: false, title: "Voice input unavailable",
        message: "This browser doesn't support speech recognition. Use Chrome or Edge, or type your question." };
    case "aborted":
      return { kind: "aborted", retry: true, title: "Recording cancelled", message: "" };
    case "bad-grammar":
    default:
      return { kind: "unknown", retry: true, title: "Voice input failed",
        message: `Speech recognition stopped unexpectedly${code ? ` (${code})` : ""}. Please try again or type your question.` };
  }
}

/* ───────────── transcript handling ───────────── */
/** results: array of {transcript, confidence}. Returns best alternative + the others (deduplicated). */
export function pickBestAlternative(alts = []) {
  const list = alts.filter(a => a && typeof a.transcript === "string" && a.transcript.trim());
  if (!list.length) return { text: "", confidence: null, alternatives: [] };
  const best = list.reduce((b, a) => ((a.confidence ?? 0) > (b.confidence ?? 0) ? a : b), list[0]);
  const seen = new Set([best.transcript.trim().toLowerCase()]);
  const alternatives = [];
  for (const a of list) { const k = a.transcript.trim().toLowerCase(); if (!seen.has(k)) { seen.add(k); alternatives.push(a.transcript.trim()); } }
  return { text: best.transcript.trim(), confidence: typeof best.confidence === "number" ? best.confidence : null, alternatives };
}

/** Judge a transcript. NEVER permits auto-submit: the UI always asks for confirmation. */
export function evaluateTranscript({ text = "", confidence = null, lang = "en-US" } = {}) {
  const warnings = [];
  const hasContent = /[\p{L}\p{N}]/u.test(text);
  if (!hasContent) return { status: "empty", warnings: ["empty"], level: "none" };
  if (typeof confidence === "number" && confidence > 0 && confidence < CONFIDENCE_THRESHOLD) warnings.push("low-confidence");
  if (text.trim().length < 4) warnings.push("too-short");
  if (!isEnglish(lang)) warnings.push("non-english-engine");
  let level = "unknown";
  if (typeof confidence === "number" && confidence > 0) level = confidence >= 0.85 ? "high" : confidence >= CONFIDENCE_THRESHOLD ? "medium" : "low";
  const uncertain = warnings.includes("low-confidence") || warnings.includes("too-short");
  return { status: uncertain ? "uncertain" : "ok", warnings, level };
}

const ONES = { zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19 };
const TENS = { twenty: 20, thirty: 30, forty: 40, fourty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 };
const SCALES = { thousand: 1e3, million: 1e6 };
// "one" is only treated as a number after words that introduce a quantity ("top one", "than one") — never as a pronoun.
const ONE_CONTEXT = new Set(["top", "bottom", "first", "last", "than", "above", "below", "over", "under", "to", "equals", "equal", "is", "least", "most", "exactly", "lowest", "highest", "between", "and", "point", "by"]);
const isNumWord = (w) => w in ONES || w in TENS || w === "hundred" || w in SCALES;

function parseRun(words, start) {
  let total = 0, cur = 0, last = null, j = start;
  while (j < words.length) {
    const w = words[j];
    if (w in ONES) { if (last === "ones" || (last === "tens" && ONES[w] >= 10) || (last === "hundredword" && false)) break; cur += ONES[w]; last = "ones"; }
    else if (w in TENS) { if (last === "ones" || last === "tens") break; cur += TENS[w]; last = "tens"; }
    else if (w === "hundred") { if (cur === 0) cur = 1; if (cur >= 100) break; cur *= 100; last = "scale"; }
    else if (w in SCALES) { total += (cur || 1) * SCALES[w]; cur = 0; last = "scale"; }
    else if (w === "and" && last === "scale" && j + 1 < words.length && isNumWord(words[j + 1])) { /* "one hundred and five" */ }
    else break;
    j++;
  }
  while (j > start && words[j - 1] === "and") j--;
  return { value: total + cur, end: j };
}

/**
 * Light clean-up so spoken phrasing matches what the Phase 6 parser expects (it is NOT a second query engine):
 * spoken numbers → digits, "point" decimals, filler words, trailing punctuation. Returns the new text + what changed.
 */
export function normalizeTranscript(input = "") {
  const changes = [];
  let text = String(input).replace(/\s+/g, " ").trim();
  const before = text;
  text = text.replace(/\b(?:um+|uh+|er+|erm|hmm+)\b[,]?\s*/gi, "")
             .replace(/^(?:hey|ok|okay)\s+datapilot[, ]*/i, "")
             .replace(/^(?:please|hey|ok|okay)[, ]+/i, "")
             .replace(/[, ]+please$/i, "")
             .replace(/[.?!,;:]+$/, "").trim();
  if (text !== before) {
    const removedFiller = /\b(?:um+|uh+|er+|erm|hmm+|please)\b/i.test(before);
    if (removedFiller) changes.push({ from: "filler words", to: "removed" });
  }
  // spoken numbers → digits
  const tokens = text.split(" ");
  const out = [];
  for (let i = 0; i < tokens.length;) {
    const m = tokens[i].match(/^([A-Za-z]+)([,.;:!?]*)$/);
    const w = m ? m[1].toLowerCase() : "";
    if (m && isNumWord(w)) {
      const lower = tokens.map(t => t.replace(/[^A-Za-z]/g, "").toLowerCase());
      const { value, end } = parseRun(lower, i);
      const prev = (out[out.length - 1] || "").toLowerCase();
      if (end > i) {
        if (end - i === 1 && w === "one" && !ONE_CONTEXT.has(prev) && lower[end] !== "point") { out.push(tokens[i]); i++; continue; }
        let stop = end, str = String(value);
        if (lower[stop] === "point" && lower[stop + 1] in ONES && ONES[lower[stop + 1]] < 10) {   // "twenty five point five"
          let k = stop + 1, digits = "";
          while (k < lower.length && lower[k] in ONES && ONES[lower[k]] < 10) { digits += ONES[lower[k]]; k++; }
          str += "." + digits; stop = k;
        }
        const spoken = tokens.slice(i, stop).join(" ").replace(/[,.;:!?]+$/, "");
        out.push(str + (tokens[stop - 1].match(/[,.;:!?]+$/) || [""])[0]);
        changes.push({ from: spoken, to: str });
        i = stop; continue;
      }
    } else if (m && w === "point") {                                                               // "point five" → 0.5
      const lower = tokens.map(t => t.replace(/[^A-Za-z]/g, "").toLowerCase());
      let k = i + 1, digits = "";
      while (k < lower.length && lower[k] in ONES && ONES[lower[k]] < 10) { digits += ONES[lower[k]]; k++; }
      if (digits) { out.push("0." + digits); changes.push({ from: tokens.slice(i, k).join(" "), to: "0." + digits }); i = k; continue; }
    }
    out.push(tokens[i]); i++;
  }
  text = out.join(" ");
  // decimals: "0 point 5" / "2 point 2 5" / "point 5"
  const dec = (m, a, b) => `${a ?? "0"}.${b.replace(/\s+/g, "")}`;
  const before2 = text;
  text = text.replace(/(\d+)\s+point\s+(\d+(?:\s+\d+)*)/gi, (m, a, b) => dec(m, a, b))
             .replace(/\bpoint\s+(\d+(?:\s+\d+)*)/gi, (m, b) => dec(m, null, b));
  if (text !== before2) changes.push({ from: "“point” decimals", to: "decimal numbers" });
  return { text, changes, changed: text !== before.replace(/[.?!]+$/, "") };
}

/* ───────────── voice output ───────────── */
const num = (s) => s.replace(/(\d[\d,]*)\.(\d{3,})/g, (m, a, b) => `${a}.${(+("0." + b)).toFixed(2).slice(2)}`);

/**
 * Text to read aloud for a /api/query response. Reads the headline only — never operation names,
 * confidence, record counts or advisory metadata.
 */
export function speakableText(res, { maxChars = 260 } = {}) {
  if (!res) return "";
  if (res.status && res.status !== "SUCCESS") return "Sorry, I couldn't interpret that question. Please rephrase it or try one of the suggestions.";
  let t = String(res.answer ?? res.headline_answer ?? "");
  t = t.replace(/[`*]+/g, "").replace(/(['"“”‘’])([\w .\-]+)\1/g, "$2")
       .replace(/([A-Za-z0-9])_(?=[A-Za-z0-9])/g, "$1 ").replace(/([A-Za-z0-9])_(?=[A-Za-z0-9])/g, "$1 ")
       .replace(/\s+/g, " ").trim();
  t = num(t);
  const rows = res.data && Array.isArray(res.data.rows) ? res.data.rows.length : 0;
  if (rows > 0 && !/table/i.test(t)) t += " The table is shown on screen.";
  if (t.length > maxChars) {
    const cut = t.slice(0, maxChars);
    const stop = Math.max(cut.lastIndexOf(". "), cut.lastIndexOf("; "));
    t = (stop > 60 ? cut.slice(0, stop + 1) : cut.replace(/\s+\S*$/, "")) + " The rest is shown on screen.";
  }
  return t;
}

export const clampRate = (v) => { const n = Number(v); return Number.isFinite(n) ? Math.min(1.5, Math.max(0.6, n)) : 1; };

/** voices: [{name, lang, default, localService}] → best voice for lang (saved name wins). null if none usable. */
export function chooseVoice(voices = [], { name = "", lang = "en-US" } = {}) {
  if (!voices.length) return null;
  const byName = name && voices.find(v => v.name === name);
  if (byName) return byName;
  const pre = (lang || "en").slice(0, 2).toLowerCase();
  const same = voices.filter(v => (v.lang || "").toLowerCase().replace("_", "-").startsWith(pre));
  const pool = same.length ? same : voices;
  return pool.find(v => (v.lang || "").toLowerCase() === (lang || "").toLowerCase())
    || pool.find(v => v.default) || pool.find(v => v.localService) || pool[0];
}
export const englishVoices = (voices = []) => voices.filter(v => /^en([-_]|$)/i.test(v.lang || ""));
