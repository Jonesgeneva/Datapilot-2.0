// Run with: node --test tests/js/      (also invoked from tests/test_phase7.py when Node is installed)
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import * as V from "../../web/js/voice-core.js";

const here = dirname(fileURLToPath(import.meta.url));
const fx = JSON.parse(readFileSync(join(here, "..", "fixtures", "voice_phrases.json"), "utf8"));

test("normalizeTranscript matches the shared fixtures", () => {
  for (const p of fx.phrases) assert.equal(V.normalizeTranscript(p.spoken).text, p.normalised, p.spoken);
  for (const s of fx.unchanged) assert.equal(V.normalizeTranscript(s).text, s);
});
test("normalizeTranscript is idempotent and reports changes", () => {
  const a = V.normalizeTranscript("show top five records by profit");
  assert.deepEqual(a.changes, [{ from: "five", to: "5" }]);
  assert.equal(V.normalizeTranscript(a.text).text, a.text);
});
test("number words: compounds, decimals, pronoun 'one' is left alone", () => {
  const n = (s) => V.normalizeTranscript(s).text;
  assert.equal(n("greater than twenty five"), "greater than 25");
  assert.equal(n("above two thousand"), "above 2000");
  assert.equal(n("above one hundred and five"), "above 105");
  assert.equal(n("over twenty five point five"), "over 25.5");
  assert.equal(n("above point five"), "above 0.5");
  assert.equal(n("show me one thing"), "show me one thing");
});

test("empty transcription is detected", () => {
  for (const t of ["", "   ", "...", "?!"]) assert.equal(V.evaluateTranscript({ text: t, confidence: 0.9 }).status, "empty");
});
test("valid, confident transcription is ok; never grants auto-submit", () => {
  const e = V.evaluateTranscript({ text: "what is the average profit", confidence: 0.94, lang: "en-US" });
  assert.equal(e.status, "ok"); assert.equal(e.level, "high"); assert.equal("autoSubmit" in e, false);
});
test("low confidence / very short transcripts are flagged uncertain", () => {
  assert.equal(V.evaluateTranscript({ text: "average profit", confidence: 0.4 }).status, "uncertain");
  assert.equal(V.evaluateTranscript({ text: "hi", confidence: 0.95 }).status, "uncertain");
  assert.equal(V.evaluateTranscript({ text: "average profit", confidence: null }).level, "unknown");
});
test("non-English recognition warns that the query engine is English-only", () => {
  const e = V.evaluateTranscript({ text: "சராசரி விற்பனை", confidence: 0.9, lang: "ta-IN" });
  assert.ok(e.warnings.includes("non-english-engine"));
  assert.ok(!V.evaluateTranscript({ text: "average sales", confidence: 0.9, lang: "en-IN" }).warnings.includes("non-english-engine"));
});

test("pickBestAlternative chooses highest confidence and dedupes the rest", () => {
  const r = V.pickBestAlternative([{ transcript: "top five", confidence: 0.6 }, { transcript: "top 5", confidence: 0.9 }, { transcript: "Top Five", confidence: 0.5 }]);
  assert.equal(r.text, "top 5"); assert.equal(r.confidence, 0.9); assert.deepEqual(r.alternatives, ["top five"]);
  assert.deepEqual(V.pickBestAlternative([]), { text: "", confidence: null, alternatives: [] });
});

test("failed transcription: every recognition error code has a clear, classified message", () => {
  const codes = ["not-allowed", "service-not-allowed", "audio-capture", "network", "no-speech", "language-not-supported", "aborted", "unsupported", "bad-grammar", "weird-new-code"];
  for (const c of codes) { const r = V.classifyRecognitionError(c); assert.ok(r.kind && r.title !== undefined); if (c !== "aborted") assert.ok(r.message.length > 20, c); }
  assert.equal(V.classifyRecognitionError("not-allowed").kind, "permission");
  assert.equal(V.classifyRecognitionError("not-allowed").retry, false);
  assert.equal(V.classifyRecognitionError("network").retry, true);
  assert.match(V.classifyRecognitionError("network").message, /internet/i);
  assert.equal(V.classifyRecognitionError("no-speech").kind, "empty");
});

test("unsupported browser handling", () => {
  const ff = V.detectSupport({ userAgent: "Mozilla/5.0 Gecko/20100101 Firefox/130.0", speechSynthesis: {}, isSecureContext: true });
  assert.equal(ff.browser, "firefox"); assert.equal(ff.recognition, false); assert.equal(ff.usable, false); assert.match(ff.issues[0], /Firefox/);
  const none = V.detectSupport({});
  assert.equal(none.usable, false); assert.equal(none.synthesis, false); assert.ok(none.issues.length >= 2);
  const insecure = V.detectSupport({ webkitSpeechRecognition: function () {}, isSecureContext: false, userAgent: "Chrome/120" });
  assert.equal(insecure.usable, false); assert.match(insecure.issues[0], /localhost|https/);
});
test("supported browsers report the online service and internet requirement", () => {
  const ch = V.detectSupport({ webkitSpeechRecognition: function () {}, speechSynthesis: {}, isSecureContext: true, userAgent: "Mozilla/5.0 Chrome/126.0 Safari/537.36" });
  assert.equal(ch.usable, true); assert.equal(ch.service, "Google"); assert.equal(ch.needsInternet, true);
  const edge = V.detectSupport({ webkitSpeechRecognition: function () {}, isSecureContext: true, userAgent: "Chrome/126 Safari/537 Edg/126" });
  assert.equal(edge.browser, "edge"); assert.equal(edge.service, "Microsoft");
});
test("language list includes English variants and Tamil, without claiming support", () => {
  const codes = V.LANGUAGES.map(l => l.code);
  for (const c of ["en-US", "en-GB", "en-IN", "ta-IN", "hi-IN"]) assert.ok(codes.includes(c), c);
  assert.equal(V.isEnglish("en-IN"), true); assert.equal(V.isEnglish("ta-IN"), false);
});

test("speakableText reads the headline only — never technical metadata", () => {
  const t = V.speakableText({ status: "SUCCESS", answer: "The average of 'sales_amount' is 463.8290.", operation: "Computed arithmetic mean (excluding 0 nulls)", intent: "AGG_MEAN", confidence: "HIGH", records: 640 });
  assert.equal(t, "The average of sales amount is 463.83.");
  for (const bad of ["AGG_MEAN", "HIGH", "640", "Computed", "nulls"]) assert.ok(!t.includes(bad), bad);
  assert.equal(V.speakableText({ status: "SUCCESS", answer: "The total sum of 'profit' is 65,108.9800." }), "The total sum of profit is 65,108.98.");
});
test("speakableText: tables are mentioned not read; rejections are friendly; long text is trimmed", () => {
  assert.match(V.speakableText({ status: "SUCCESS", answer: "Retrieved 2 rows with the highest 'profit'.", data: { columns: ["a"], rows: [[1], [2]] } }), /table is shown on screen/);
  assert.match(V.speakableText({ status: "REJECTED", answer: "Query could not be executed: ..." }), /couldn't interpret/);
  const long = V.speakableText({ status: "SUCCESS", answer: "Sentence number one is here. ".repeat(40) });
  assert.ok(long.length < 330); assert.match(long, /shown on screen/);
  assert.equal(V.speakableText(null), "");
});

test("voice selection: saved voice wins, falls back by language, null when none", () => {
  const voices = [{ name: "Hindi", lang: "hi-IN" }, { name: "UK", lang: "en-GB", default: true }, { name: "US", lang: "en-US" }];
  assert.equal(V.chooseVoice(voices, { name: "Hindi", lang: "en-US" }).name, "Hindi");
  assert.equal(V.chooseVoice(voices, { lang: "en-US" }).name, "US");
  assert.equal(V.chooseVoice([{ name: "Hindi", lang: "hi-IN" }], { lang: "en-US" }).name, "Hindi");   // graceful: any voice beats silence
  assert.equal(V.chooseVoice([], { lang: "en-US" }), null);
  assert.deepEqual(V.englishVoices(voices).map(v => v.name), ["UK", "US"]);
  assert.equal(V.clampRate("abc"), 1); assert.equal(V.clampRate(9), 1.5); assert.equal(V.clampRate(0.1), 0.6);
});
