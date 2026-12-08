// Ask Data — chat over the Phase 6 query engine, with Phase 7 voice input/output.
//
// Voice flow (nothing is ever submitted automatically):
//   mic click → (first time: privacy consent) → record → live preview → EDITABLE review → "Run query" → POST /api/query
// Audio is handled entirely by the browser's SpeechRecognition; DataPilot never records, uploads or stores audio.
import { api } from "../api.js";
import { S } from "../store.js";
import { $, $$, esc, icon, fmt, table, pageHead, callout, toast } from "../ui.js";
import { LANGUAGES, isEnglish, langLabel, normalizeTranscript, evaluateTranscript, speakableText, englishVoices, MAX_QUERY_CHARS } from "../voice-core.js";
import { Recognizer, speaker, support, prefs, micPermission, onDeviceStatus } from "../voice.js";

let teardown = null;

export async function render(el) {
  teardown?.();                                   // re-render (e.g. theme switch) must not leak recorders/listeners
  const p = S.profile;
  if (!S.thread) S.thread = S.history.slice().reverse().map(h => ({ ...h, restored: true }));
  let ex = []; try { ex = await api("/query/examples"); } catch { /* suggestions are optional */ }

  const sup = support();
  const st = { lang: prefs.get("lang", "en-US"), out: prefs.get("out", false), voiceName: prefs.get("voiceName", ""), rate: prefs.get("rate", 1),
    local: prefs.get("local", false), consent: prefs.get("consent", false), mode: "idle", review: null, playing: -1, onDevice: "unsupported" };
  if (!LANGUAGES.some(l => l.code === st.lang)) st.lang = "en-US";
  S.voiceOut = st.out;

  el.innerHTML = pageHead("Intelligence", "Ask your data",
    "Plain-English questions are mapped to a safe whitelist of analytical operations — nothing is generated or executed as code, so answers are exact and reproducible. Use the microphone to ask by voice.",
    `<div class="row"><button class="btn" id="vstop" hidden>${icon("square", 15)}Stop speaking</button>
      <button class="btn ${st.out ? "pri" : ""}" id="vo" aria-pressed="${st.out}" title="Read each answer aloud automatically">${icon(st.out ? "volume-2" : "volume-off", 16)}Speak answers</button>
      <button class="btn" id="vset" aria-expanded="false" aria-controls="vpanel">${icon("settings-2", 16)}Voice settings</button></div>`) +
    (p.chunked ? `<div style="margin-bottom:16px">${callout("info", "Chunk mode: only row counts and missing-value questions are available.")}</div>` : "") +
    compatBanner(sup) + `
  <section class="card vsettings" id="vpanel" hidden aria-label="Voice settings"></section>
  <div class="chat" id="chat"></div>
  <div class="chips mt" id="sug">${ex.map(x => `<button class="chip">${icon("sparkles", 13)}${esc(x)}</button>`).join("")}</div>
  <div class="vpanel mt" id="vp" hidden></div>
  <div class="composer mt">
    <button class="btn icon mic" id="mic" aria-pressed="false" aria-label="Start voice input" ${sup.usable ? "" : "disabled"}>${icon(sup.usable ? "mic" : "mic-off", 18)}</button>
    <label class="sr" for="vlang">Recognition language</label>
    <select id="vlang" class="vlang" title="Voice recognition language (support depends on your browser)" ${sup.usable ? "" : "disabled"}>
      ${LANGUAGES.map(l => `<option value="${l.code}" ${l.code === st.lang ? "selected" : ""}>${esc(l.label)}</option>`).join("")}</select>
    <input id="q" type="text" maxlength="${MAX_QUERY_CHARS}" placeholder="Type a question, e.g. What is the average ${esc(p.numerical_columns[0] || "value")}?" autocomplete="off" aria-label="Question">
    <button class="btn pri" id="send">${icon("send", 16)}Ask</button>
  </div>
  <p class="sub vnote" id="vnote"></p>
  <div class="sr" id="vlive" role="status" aria-live="polite"></div>`;

  const input = $("#q"), mic = $("#mic"), vp = $("#vp"), panel = $("#vpanel");
  const announce = (m) => { const n = $("#vlive"); if (!n) return; n.textContent = ""; setTimeout(() => { n.textContent = m; }, 30); };

  /* ───────────── answering ───────────── */
  const drawChat = () => draw(st);
  async function ask(text, { mode = "text", lang } = {}) {
    text = (text ?? "").trim();
    if (!text) { toast("Type or say a question first.", "info"); return; }
    S.thread.push({ query: text, pending: true, input_mode: mode }); drawChat();
    try {
      const body = { query: text, input_mode: mode, ...(mode === "voice" ? { lang } : {}) };
      const r = await api("/query", { method: "POST", body });
      S.thread[S.thread.length - 1] = r;
      S.history = [{ query: r.query, intent: r.intent, status: r.status, answer: r.answer, input_mode: r.input_mode }, ...S.history];
      window.dispatchEvent(new Event("dp:soft"));
      drawChat();
      if (st.out && speaker.supported) speakAnswer(S.thread.length - 1);
    } catch (e) { console.error(e); S.thread.pop(); drawChat(); toast(e.message, "bad"); }
  }
  $("#send").onclick = () => { const v = input.value; input.value = ""; ask(v); };
  input.onkeydown = (e) => { if (e.key === "Enter") { const v = input.value; input.value = ""; ask(v); } };
  $$("#sug .chip").forEach(c => c.onclick = () => ask(c.textContent));

  /* ───────────── voice output ───────────── */
  function speakAnswer(i) {
    const t = S.thread[i]; if (!t || t.pending) return;
    const text = speakableText(t);
    if (!text) return;
    if (recog.active) return;                                    // never talk over an active recording
    st.playing = i;
    const ok = speaker.speak(text, { voiceName: st.voiceName, rate: st.rate, onerror: (err) => { if (err) toast(`Couldn't play speech (${err}). Check your system volume and installed voices.`, "bad"); } });
    if (!ok) toast("Speech output isn't available in this browser.", "bad");
    paintSpeak();
  }
  function paintSpeak() {
    const speaking = speaker.speaking;
    $("#vstop").hidden = !speaking;
    $$("#chat .speak").forEach(b => {
      const on = speaking && +b.dataset.i === st.playing;
      b.innerHTML = `${icon(on ? "square" : "volume-2", 14)}${on ? "Stop" : "Listen"}`;
      b.setAttribute("aria-label", on ? "Stop reading this answer" : "Read this answer aloud");
    });
  }
  const offSpeaker = speaker.on(() => paintSpeak());
  $("#chat").addEventListener("click", (e) => {
    const b = e.target.closest(".speak"); if (!b) return;
    const i = +b.dataset.i;
    if (speaker.speaking && st.playing === i) { speaker.stop(); announce("Stopped speaking."); } else speakAnswer(i);
  });
  $("#vstop").onclick = () => { speaker.stop(); announce("Stopped speaking."); };
  $("#vo").onclick = () => {
    st.out = !st.out; prefs.set("out", st.out); S.voiceOut = st.out;
    $("#vo").classList.toggle("pri", st.out); $("#vo").setAttribute("aria-pressed", st.out);
    $("#vo").innerHTML = `${icon(st.out ? "volume-2" : "volume-off", 16)}Speak answers`;
    if (!st.out) speaker.stop();
    if (st.out && !speaker.supported) toast("This browser can't read answers aloud.", "bad");
    else if (st.out && !speaker.voices.length) toast("No speech voices were detected on this device — spoken answers may stay silent.", "info");
    announce(st.out ? "Spoken answers on." : "Spoken answers off.");
    drawPanel();
  };

  /* ───────────── voice input ───────────── */
  const recog = new Recognizer({
    onState: (s) => { if (s !== "idle") st.mode = s; else if (!["review", "error"].includes(st.mode)) st.mode = "idle"; paintMic(); if (s !== "idle") paintListening(); },
    onInterim: (t) => { const n = $("#vtext"); if (n) { n.textContent = t || "Listening… say your question"; n.classList.toggle("dim", !t); } },
    onResult: (r) => showReview(r),
    onError: (e) => showError(e),
  });
  let timerId = null, t0 = 0;
  const stopTimer = () => { clearInterval(timerId); timerId = null; };

  function paintMic() {
    const on = recog.state === "listening" || recog.state === "starting";
    mic.classList.toggle("rec", on); mic.setAttribute("aria-pressed", on);
    mic.setAttribute("aria-label", on ? "Stop recording" : recog.state === "processing" ? "Processing speech" : "Start voice input");
    mic.innerHTML = icon(on ? "square" : sup.usable ? "mic" : "mic-off", on ? 16 : 18);
  }
  function showPanel(html) {
    vp.hidden = !html; vp.innerHTML = html || "";
    if (html) {                                   // keep the panel clear of the sticky composer
      try { vp.scrollIntoView({ block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); } catch (e) { /* non-critical */ }
    }
  }
  function paintListening() {
    const s = recog.state;
    if (s === "starting") {                                    // fresh recording: (re)build the status panel
      st.review = null;
      showPanel(`<div class="vstat" role="group" aria-label="Recording status"><span class="vdot" aria-hidden="true"></span><b id="vstatus">Waiting for microphone…</b>
          <span class="vbars" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></span><span class="mono mut" id="vtime">0:00</span>
          <span class="badge">${esc(langLabel(st.lang))}</span><span class="sp"></span>
          <button class="btn sm pri" id="vdone">${icon("check", 15)}Done</button><button class="btn sm" id="vcancel">${icon("x", 15)}Cancel</button></div>
        <p class="vtext dim" id="vtext">Listening… say your question</p>
        <p class="sub">Nothing is run until you review and confirm. Press <span class="kbd">Esc</span> to cancel.</p>`);
      $("#vdone").onclick = () => recog.stop();
      $("#vcancel").onclick = () => { recog.cancel(); closePanel("Recording cancelled."); };
      announce("Waiting for microphone permission.");
    } else if (s === "listening") {                           // permission granted, audio is being captured
      const n = $("#vstatus"); if (n) n.textContent = "Listening";
      announce("Listening. Speak your question.");
      t0 = Date.now(); stopTimer();
      timerId = setInterval(() => { const n2 = $("#vtime"); if (!n2) return stopTimer(); const s2 = Math.floor((Date.now() - t0) / 1000); n2.textContent = `${Math.floor(s2 / 60)}:${String(s2 % 60).padStart(2, "0")}`; }, 500);
    } else if (s === "processing") {
      const n = $("#vstatus"); if (n) n.textContent = "Processing what you said…";
      stopTimer();
    }
  }
  function closePanel(msg) { stopTimer(); st.review = null; st.mode = "idle"; showPanel(""); if (msg) announce(msg); }

  async function startVoice() {
    if (!sup.usable) { toast(sup.issues[0] || "Voice input isn't available here.", "bad"); return; }
    if (recog.active) { if (recog.state === "listening") recog.stop(); return; }
    if (!st.consent && !(await askConsent(sup, st))) return;
    speaker.stop();
    if ((await micPermission()) === "denied") return showError({ kind: "permission", retry: false, title: "Microphone blocked", message: "The browser has blocked microphone access for this site. Click the lock icon in the address bar, allow the microphone, then try again." });
    st.review = null; st.mode = "starting";
    recog.start({ lang: st.lang, onDevice: st.local && st.onDevice === "available" });
  }
  mic.onclick = startVoice;

  function showReview({ text, confidence, alternatives }) {
    stopTimer();
    const english = isEnglish(st.lang);
    const norm = english ? normalizeTranscript(text) : { text, changes: [], changed: false };
    const ev = evaluateTranscript({ text, confidence, lang: st.lang });
    if (ev.status === "empty") return showError({ kind: "empty", retry: true, title: "I didn't catch that", message: "The recording didn't contain any words. Please try again, speaking a little closer to the microphone." });
    st.review = { raw: text, norm: norm.text, changes: norm.changes, alternatives, ev, confidence, useNorm: true };
    st.mode = "review"; drawReview();
    const ed = $("#vedit"); ed?.focus(); ed?.setSelectionRange(ed.value.length, ed.value.length);
    announce(`Heard: ${text}. ${ev.status === "uncertain" ? "I'm not sure I heard that correctly. " : ""}Review and press Run query to continue.`);
  }
  function drawReview() {
    const r = st.review; if (!r) return;
    const { ev } = r;
    const lvl = { high: ["ok", "High confidence"], medium: ["warn", "Medium confidence"], low: ["bad", "Low confidence"], unknown: ["", "Confidence unknown"], none: ["", ""] }[ev.level];
    const warn = [];
    if (ev.warnings.includes("low-confidence")) warn.push("The browser isn't sure it heard this correctly. Please read it carefully and fix any mistakes before running.");
    if (ev.warnings.includes("too-short")) warn.push("That was very short. Check that it's the whole question.");
    if (ev.warnings.includes("non-english-engine")) warn.push(`Your browser transcribed this as ${esc(langLabel(st.lang))}, but DataPilot's query engine understands English questions only. Rephrase in English (column names are in English) or it will be rejected.`);
    showPanel(`<div class="vstat"><span class="vdot ok" aria-hidden="true"></span><b>Check your question</b>
        <span class="badge ${lvl[0]}">${lvl[1] || "—"}</span><span class="badge">${esc(langLabel(st.lang))}</span><span class="sp"></span></div>
      <label class="sr" for="vedit">Recognised question (editable)</label>
      <div class="vedit-row">${icon("pencil", 16)}<input id="vedit" type="text" maxlength="${MAX_QUERY_CHARS}" value="${esc(r.useNorm ? r.norm : r.raw)}" autocomplete="off" spellcheck="false"></div>
      ${warn.length ? `<ul class="vwarn" role="alert">${warn.map(w => `<li>${icon("triangle-alert", 15)}<span>${w}</span></li>`).join("")}</ul>` : ""}
      ${r.changes.length && r.norm !== r.raw ? `<p class="sub">${icon("info", 13)} Adjusted for the query engine: ${r.changes.map(c => `<code>${esc(c.from)}</code> → <code>${esc(c.to)}</code>`).join(", ")}. <button class="linkbtn" id="vtoggle">${r.useNorm ? "Use my exact words" : "Use adjusted text"}</button></p>` : ""}
      ${r.alternatives.length ? `<div class="chips" aria-label="Other possible transcriptions"><span class="sub">Or did you say:</span>${r.alternatives.map(a => `<button class="chip valt">${esc(a)}</button>`).join("")}</div>` : ""}
      <div class="row" style="margin-top:12px"><button class="btn pri" id="vrun">${icon("play", 15)}Run query</button><button class="btn" id="vagain">${icon("mic", 15)}Record again</button><button class="btn ghost" id="vdiscard">${icon("trash-2", 15)}Discard</button>
        <span class="sub">Nothing runs until you press <b>Run query</b> or <span class="kbd">Enter</span>.</span></div>`);
    const ed = $("#vedit");
    const run = () => { const v = ed.value.trim(); if (!v) { toast("The question is empty — edit it or record again.", "info"); ed.focus(); return; } closePanel(); ask(v, { mode: "voice", lang: st.lang }); };
    ed.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); run(); } };
    $("#vrun").onclick = run;
    $("#vagain").onclick = () => { closePanel(); startVoice(); };
    $("#vdiscard").onclick = () => { closePanel("Discarded. Nothing was run."); mic.focus(); };
    $("#vtoggle")?.addEventListener("click", () => { r.useNorm = !r.useNorm; drawReview(); $("#vedit").focus(); });
    $$(".valt").forEach(b => b.onclick = () => { ed.value = isEnglish(st.lang) ? normalizeTranscript(b.textContent).text : b.textContent; ed.focus(); });
  }
  function showError(e) {
    stopTimer(); st.review = null;
    if (e.kind === "aborted") { closePanel(); return; }
    st.mode = "error";
    showPanel(`<div class="callout ${e.kind === "empty" ? "info" : "bad"}" role="alert">${icon(e.kind === "empty" ? "info" : "triangle-alert", 18)}<div><b>${esc(e.title)}</b><br>${esc(e.message)}</div></div>
      <div class="row" style="margin-top:12px">${e.retry ? `<button class="btn pri" id="vretry">${icon("mic", 15)}Try again</button>` : ""}<button class="btn ghost" id="vclose">Dismiss</button>
      <span class="sub">You can always type your question instead.</span></div>`);
    $("#vretry")?.addEventListener("click", () => { closePanel(); startVoice(); });
    $("#vclose").onclick = () => { closePanel(); input.focus(); };
    announce(`${e.title}. ${e.message}`);
  }

  /* language + panel */
  async function refreshLangNote() {
    const n = $("#vnote");
    const bits = [];
    if (!isEnglish(st.lang)) bits.push(`${icon("languages", 14)} ${esc(langLabel(st.lang))}: your browser may or may not support this language. DataPilot's query engine currently understands English questions only, so non-English speech can be transcribed but probably can't be answered.`);
    else if (sup.usable) bits.push(`${icon("lock", 14)} ${sup.needsInternet ? `Voice recognition uses your browser's online speech service${sup.service ? ` (${sup.service})` : ""} and needs an internet connection.` : ""} DataPilot never receives or stores your audio.`);
    n.innerHTML = bits.join(" ");
    st.onDevice = sup.recognition ? await onDeviceStatus(st.lang) : "unsupported";
    drawPanel();
  }
  $("#vlang").onchange = (e) => { st.lang = e.target.value; prefs.set("lang", st.lang); refreshLangNote(); };
  const toggleBtn = $("#vset");
  toggleBtn.onclick = () => { const open = panel.hidden; panel.hidden = !open; toggleBtn.setAttribute("aria-expanded", open); if (open) drawPanel(); };

  function drawPanel() {
    if (panel.hidden) return;
    const vs = englishVoices(speaker.voices), list = vs.length ? vs : speaker.voices;
    const perm = st.perm || "unknown";
    panel.innerHTML = `<div class="grid g3">
      <div><h3 class="vh">${icon("mic", 16)} Voice input</h3>
        <dl class="kv"><dt>Recognition</dt><dd>${sup.recognition ? "supported" : "not supported"}</dd><dt>Browser</dt><dd>${esc(sup.browser)}</dd>
          <dt>Service</dt><dd>${sup.service ? `${esc(sup.service)} (online)` : "—"}</dd><dt>Microphone</dt><dd>${esc(perm)}</dd></dl>
        ${st.onDevice !== "unsupported" ? `<label class="switch"><input type="checkbox" id="vlocal" ${st.local ? "checked" : ""} ${st.onDevice === "available" ? "" : "disabled"}><span class="tr"></span><span><b>Prefer on-device recognition</b><small>${st.onDevice === "available" ? "Audio stays on this computer (experimental, Chrome)." : `Not available for ${esc(langLabel(st.lang))} on this device (${esc(st.onDevice)}).`}</small></span></label>` : `<p class="sub">On-device recognition isn't offered by this browser, so audio is processed by the browser's online service.</p>`}
        <button class="btn sm" id="vreset" ${st.consent ? "" : "disabled"}>${icon("lock", 14)}Withdraw voice consent</button></div>
      <div><h3 class="vh">${icon("volume-2", 16)} Spoken answers</h3>
        ${speaker.supported ? `<div class="stack">
          <div class="field"><label for="vvoice">Voice</label><select id="vvoice"><option value="">Automatic (best English voice)</option>${list.map(v => `<option value="${esc(v.name)}" ${v.name === st.voiceName ? "selected" : ""}>${esc(v.name)} · ${esc(v.lang)}</option>`).join("")}</select></div>
          <div class="field"><label for="vrate">Speed: <b>${Number(st.rate).toFixed(1)}×</b></label><input id="vrate" type="range" min="0.6" max="1.5" step="0.1" value="${st.rate}"></div>
          <button class="btn sm" id="vtest" ${list.length ? "" : "disabled"}>${icon("volume-2", 14)}Test voice</button>
          ${list.length ? "" : `<p class="sub">${icon("triangle-alert", 13)} No speech voices were found on this device. Install a system voice to hear answers.</p>`}</div>`
        : `<p class="sub">${icon("triangle-alert", 13)} This browser can't read answers aloud.</p>`}</div>
      <div><h3 class="vh">${icon("shield-check", 16)} Privacy &amp; compatibility</h3>
        <ul class="finds small"><li>${icon("check", 14)}<span>Recording only starts when you click the microphone.</span></li>
          <li>${icon("check", 14)}<span>${esc(privacyLine(sup))}</span></li>
          <li>${icon("check", 14)}<span>Your dataset is never sent to any speech service; spoken words (including column names) are part of the audio.</span></li>
          <li>${icon("check", 14)}<span>Language support depends on your browser and its speech service — it can't be guaranteed.</span></li>
          <li>${icon("check", 14)}<span>Works best in desktop Chrome or Edge. Firefox has no speech recognition.</span></li></ul></div></div>`;
    $("#vlocal")?.addEventListener("change", (e) => { st.local = e.target.checked; prefs.set("local", st.local); });
    $("#vreset")?.addEventListener("click", () => { st.consent = false; prefs.set("consent", false); toast("Voice consent withdrawn. You'll be asked again before the next recording.", "ok"); drawPanel(); });
    $("#vvoice")?.addEventListener("change", (e) => { st.voiceName = e.target.value; prefs.set("voiceName", st.voiceName); });
    $("#vrate")?.addEventListener("input", (e) => { st.rate = +e.target.value; prefs.set("rate", st.rate); e.target.previousElementSibling.querySelector("b").textContent = st.rate.toFixed(1) + "×"; });
    $("#vtest")?.addEventListener("click", () => { st.playing = -1; speaker.speak("This is how DataPilot will read your answers.", { voiceName: st.voiceName, rate: st.rate, onerror: (err) => err && toast(`Couldn't play speech (${err}).`, "bad") }); });
  }

  /* ───────────── lifecycle ───────────── */
  const onKey = (e) => {
    if (e.key !== "Escape") return;
    if (recog.active) { e.preventDefault(); recog.cancel(); closePanel("Recording cancelled."); }
    else if (st.mode === "review") { e.preventDefault(); closePanel("Discarded. Nothing was run."); mic.focus(); }
  };
  document.addEventListener("keydown", onKey);
  const onUnload = () => { speaker.stop(); };
  window.addEventListener("beforeunload", onUnload);
  teardown = () => {
    recog.cancel(); speaker.stop(); stopTimer(); offSpeaker();
    document.removeEventListener("keydown", onKey); window.removeEventListener("beforeunload", onUnload);
    document.getElementById("vdlg")?.remove(); teardown = null;
  };
  window.addEventListener("dp:leave", () => teardown?.(), { once: true });

  draw(st);
  refreshLangNote();
  micPermission().then(p2 => { st.perm = p2; drawPanel(); });
  speaker.loadVoices().then(() => drawPanel());
  input.focus();
}

/* ───────────── pure view helpers ───────────── */
function privacyLine(sup) {
  if (!sup.recognition) return "Voice input isn't available in this browser.";
  if (sup.browser === "firefox") return "Speech recognition isn't provided by this browser.";
  const who = sup.service ? `${sup.service}'s online speech service` : "an online speech service";
  return `Your browser sends the audio to ${who} to transcribe it, so an internet connection is required. DataPilot itself never receives or stores audio.`;
}

function compatBanner(sup) {
  if (!sup.usable) return `<div style="margin-bottom:16px">${callout("warn", `<b>Voice input isn't available.</b> ${esc(sup.issues[0] || "")} You can still type questions.`)}</div>`;
  if (sup.offline) return `<div style="margin-bottom:16px">${callout("warn", "<b>You appear to be offline.</b> Browser speech recognition needs an internet connection; typing still works.")}</div>`;
  if (sup.issues.length) return `<div style="margin-bottom:16px">${callout("info", esc(sup.issues.join(" ")))}</div>`;
  return "";
}

function askConsent(sup, st) {
  return new Promise((resolve) => {
    let d = document.getElementById("vdlg");
    d?.remove();
    d = document.createElement("dialog"); d.id = "vdlg"; d.setAttribute("aria-labelledby", "vdlg-t");
    d.innerHTML = `<form method="dialog"><h2 id="vdlg-t">${icon("mic", 22)} Before you use voice input</h2>
      <ul class="finds"><li>${icon("check", 16)}<span><b>You're in control.</b> Nothing is recorded until you click the microphone, and nothing is run until you review and confirm the text.</span></li>
      <li>${icon("lock", 16)}<span><b>Your browser does the listening.</b> ${esc(privacyLine(sup))}</span></li>
      <li>${icon("shield-check", 16)}<span><b>Your data stays put.</b> Your dataset is never sent to a speech service. Words you speak — including column names — are part of the audio.</span></li>
      <li>${icon("info", 16)}<span><b>No guarantees.</b> Accuracy and language support depend on your browser and its speech service.</span></li></ul>
      <div class="row end"><button value="cancel" class="btn" id="vdlg-no">Cancel</button><button value="ok" class="btn pri" id="vdlg-yes">${icon("check", 15)}I understand — enable voice input</button></div></form>`;
    document.body.appendChild(d);
    const done = (ok) => { if (ok) { st.consent = true; prefs.set("consent", true); } d.remove(); resolve(ok); };
    d.addEventListener("close", () => done(d.returnValue === "ok"));
    d.addEventListener("cancel", () => { d.returnValue = "cancel"; });
    if (typeof d.showModal === "function") { d.showModal(); $("#vdlg-yes", d).focus(); }
    else done(window.confirm("Voice input uses your browser's speech service, which may send audio over the internet. Continue?"));
  });
}

function draw(st) {
  const c = $("#chat"); if (!c) return;
  if (!S.thread.length) { c.innerHTML = `<div class="card empty"><div class="big">${icon("message-square", 28)}</div><h3>Ask anything about your data</h3><p>Try a suggestion below, type your own question, or tap the microphone and speak. You'll get to review the text before anything runs.</p></div>`; return; }
  c.innerHTML = S.thread.map((t, i) => `<div class="q">${t.input_mode === "voice" ? `<span class="vtag" title="Asked by voice">${icon("mic", 12)}</span>` : ""}${esc(t.query)}</div>` + (t.pending ? `<div class="a"><div class="card"><span class="typing"><i></i><i></i><i></i></span></div></div>` : answer(t, i))).join("");
  c.lastElementChild?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  const on = speaker.speaking;
  $$("#chat .speak").forEach(b => { if (on && +b.dataset.i === st.playing) { b.innerHTML = `${icon("square", 14)}Stop`; b.setAttribute("aria-label", "Stop reading this answer"); } });
}
function answer(t, i) {
  const ok = t.status === "SUCCESS";
  let data = "";
  if (t.data && t.data.columns && t.data.rows) data = `<div class="mt">${table(t.data, { maxH: 320 })}</div>`;
  else if (t.data && typeof t.data === "object") data = `<dl class="kv mt">${Object.entries(t.data).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(typeof v === "number" ? fmt(v) : typeof v === "object" ? JSON.stringify(v) : v)}</dd>`).join("")}</dl>`;
  return `<div class="a"><div class="card"><div class="head">${ok ? "" : `<span class="warn">${icon("triangle-alert", 20)}</span> `}${esc(t.answer)}</div>
    ${t.restored ? "" : `<div class="meta">${t.operation ? `<span class="badge acc">${icon("cpu", 12)}${esc(t.intent)}</span>` : ""}${t.records != null ? `<span class="badge">${(t.records || 0).toLocaleString()} records</span>` : ""}${t.missing_excluded ? `<span class="badge">${t.missing_excluded.toLocaleString()} nulls excluded</span>` : ""}${t.confidence ? `<span class="badge ${t.confidence === "HIGH" ? "ok" : "warn"}">${esc(t.confidence)} confidence</span>` : ""}${t.input_mode === "voice" ? `<span class="badge">${icon("mic", 12)}voice</span>` : ""}</div>`}
    ${t.operation ? `<p class="sub mt">${icon("cpu", 13)} ${esc(t.operation)}</p>` : ""}${(t.notes || []).map(n => `<p class="sub mt">${icon("info", 13)} ${esc(n)}</p>`).join("")}${data}
    ${speaker.supported ? `<div class="mt"><button class="btn sm ghost speak" data-i="${i}" aria-label="Read this answer aloud">${icon("volume-2", 14)}Listen</button></div>` : ""}</div></div>`;
}
