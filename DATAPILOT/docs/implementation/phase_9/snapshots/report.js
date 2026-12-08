// Phase 9 — Report page: configure, preview safely, and export PDF / HTML / CSV.
// Reports are generated on request from the current session; nothing is stored on the server.
import { api, SID } from "../api.js";
import { S } from "../store.js";
import { $, $$, esc, icon, kpi, pageHead, callout, busy, toast } from "../ui.js";
import * as C from "../report-core.js";

export async function render(el) {
  const head = pageHead("Deliver", "Report", "Compile everything you have run so far into one document. Choose the sections, preview it, then download a PDF or HTML report, or export the tables as CSV.");
  let opt;
  try { opt = await api("/report/options"); }
  catch (e) { el.innerHTML = head + callout("warn", esc(e.message)); return; }

  if (!S.rp || S.rp.key !== (S.profile.name || "")) S.rp = { key: S.profile.name || "", cfg: { ...opt.defaults }, tables: [], summary: null, html: "" };
  const st = S.rp, cfg = st.cfg;
  const secs = opt.sections;

  el.innerHTML = head + `
  <div class="split"><div class="card sticky rp-cfg"><form id="rp-form" class="stack" novalidate aria-label="Report settings">
    <fieldset class="rp-fs"><legend>Report details</legend>
      <div class="field"><label for="rp-title">Title</label><input id="rp-title" maxlength="${C.LIMITS.title}" autocomplete="off"></div>
      <div class="field"><label for="rp-ds">Dataset name</label><input id="rp-ds" maxlength="${C.LIMITS.dataset_name}" autocomplete="off"></div>
      <div class="field"><label for="rp-desc">Description <span class="sub">(optional)</span></label><textarea id="rp-desc" rows="3" maxlength="${C.LIMITS.description}"></textarea></div>
      <div class="field"><label for="rp-author">Author <span class="sub">(optional)</span></label><input id="rp-author" maxlength="${C.LIMITS.author}" autocomplete="off"></div>
      <p class="sub">Generation date is added automatically.</p></fieldset>
    <fieldset class="rp-fs"><legend>Sections</legend>
      <ul class="rp-secs">${secs.map(s => `<li><label class="rp-chk"><input type="checkbox" name="rp-sec" value="${esc(s.id)}"><span>${esc(s.title)}</span>
        ${s.available ? "" : `<span class="rp-miss" title="No results yet — this section will say so">not run yet</span>`}</label></li>`).join("")}</ul>
      <div class="row"><button type="button" class="btn sm ghost" id="rp-all">Select all</button><button type="button" class="btn sm ghost" id="rp-none">Clear</button></div>
      <p class="sub" id="rp-selnote" aria-live="polite"></p></fieldset>
    <div id="rp-err" role="alert"></div>
    <button type="submit" class="btn pri" id="rp-gen">${icon("file-text", 16)}Generate report</button>
  </form></div>
  <div class="stack">
    <div class="card"><div class="card-h"><h3>Export</h3><span class="sub" id="rp-status" role="status" aria-live="polite">Not generated yet</span></div>
      <div class="row rp-exp"><button class="btn" id="rp-pdf" ${opt.pdf ? "" : "disabled"} title="${opt.pdf ? "" : "Install reportlab to enable PDF"}">${icon("download", 16)}Download PDF</button>
        <button class="btn" id="rp-html">${icon("download", 16)}Download HTML</button>
        <span class="rp-csv"><select id="rp-tbl" aria-label="Table to export"><option value="all">All tables (ZIP of CSV files)</option></select><button class="btn" id="rp-csv">${icon("table-2", 16)}Export CSV</button></span></div>
      ${opt.pdf ? "" : `<p class="sub mt">PDF export needs the <code>reportlab</code> package on the server (<code>pip install reportlab</code>).</p>`}</div>
    <div id="rp-sum"></div>
    <div class="card tight"><div id="rp-empty" class="rp-empty">${icon("file-text", 28)}<p>Choose sections and press <b>Generate report</b> to preview it here.</p></div>
      <iframe class="rep" id="rp-frame" title="Report preview" sandbox="${C.PREVIEW_SANDBOX}" referrerpolicy="no-referrer" hidden></iframe></div>
  </div></div>`;

  // ---- form <-> state
  $("#rp-title").value = cfg.title; $("#rp-ds").value = cfg.dataset_name; $("#rp-desc").value = cfg.description || ""; $("#rp-author").value = cfg.author || "";
  const boxes = $$('input[name="rp-sec"]');
  boxes.forEach(b => { b.checked = cfg.sections.includes(b.value); });
  const read = () => { cfg.title = $("#rp-title").value; cfg.dataset_name = $("#rp-ds").value; cfg.description = $("#rp-desc").value; cfg.author = $("#rp-author").value; cfg.sections = boxes.filter(b => b.checked).map(b => b.value); };
  const note = () => { read(); const s = C.selectionStats(secs, cfg.sections); $("#rp-selnote").textContent = `${s.chosen} selected · ${s.available} with results` + (s.missing.length ? ` · will be marked “not generated”: ${s.missing.join(", ")}` : ""); };
  const showErr = (msgs) => { $("#rp-err").innerHTML = msgs.length ? callout("warn", msgs.map(esc).join("<br>")) : ""; };
  $("#rp-form").addEventListener("input", note); note();
  $("#rp-all").onclick = () => { boxes.forEach(b => b.checked = true); note(); };
  $("#rp-none").onclick = () => { boxes.forEach(b => b.checked = false); note(); };

  const setStatus = (t) => { $("#rp-status").textContent = t; };
  const fillTables = () => {
    const sel = $("#rp-tbl"), keep = sel.value;
    sel.innerHTML = `<option value="all">All tables (ZIP of CSV files)</option>` + st.tables.map(t => `<option value="${esc(t.id)}">${esc(t.title)} (${t.rows} rows)</option>`).join("");
    if ([...sel.options].some(o => o.value === keep)) sel.value = keep;
    $("#rp-csv").disabled = !st.tables.length;
  };
  const showPreview = () => {
    if (!st.html) return;
    $("#rp-frame").hidden = false; $("#rp-empty").hidden = true; $("#rp-frame").srcdoc = st.html;
    const sm = st.summary;
    $("#rp-sum").innerHTML = `<div class="grid g4">${kpi("Sections", sm.sections.length, "in this report", "list-checks")}${kpi("Generated", sm.sections.filter(s => s.status === "included").length, "with real results", "circle-check")}
      ${kpi("Not generated", sm.sections.filter(s => s.status !== "included").length, "no results yet", "circle-alert")}${kpi("CSV tables", sm.tables.length, "exportable", "table-2")}</div>` +
      (sm.sections.some(s => s.status !== "included") ? `<div class="mt">${callout("info", "Sections without results are included as “not generated” notes — nothing is invented. " + sm.sections.filter(s => s.status !== "included").map(s => `<b>${esc(s.title)}</b>: ${esc(s.reason || "")}`).join(" · "))}</div>` : "") +
      (sm.warnings.length ? `<div class="mt">${callout("warn", sm.warnings.map(esc).join("<br>"))}</div>` : "");
    fillTables(); setStatus(`Generated ${sm.generated_at}`);
  };
  fillTables(); $("#rp-csv").disabled = !st.tables.length; showPreview();

  const check = () => { read(); const p = C.validateReportConfig(cfg, C.SECTION_IDS); showErr(p); return !p.length; };

  $("#rp-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    if (!check()) return;
    busy($("#rp-gen"), async () => {
      setStatus("Generating…");
      try {
        const r = await api("/report/preview", { method: "POST", body: { config: C.buildPayload(cfg) }, quiet: true });
        st.html = r.html; st.summary = r.summary; st.tables = r.summary.tables; showErr([]); showPreview();
      } catch (e) { setStatus("Failed"); showErr([C.errorText(e.status, e.message)]); throw e; }
    }).catch(() => {});
  });

  // ---- downloads: POST with the session header, then save the blob (the session id never goes into a URL)
  async function download(btn, path, extra, fallback) {
    if (!check()) return;
    await busy(btn, async () => {
      setStatus("Preparing download…");
      try {
        const r = await fetch("/api" + path, { method: "POST", headers: { "X-Session": SID, "Content-Type": "application/json" }, body: JSON.stringify({ config: C.buildPayload(cfg), ...extra }) });
        if (!r.ok) { let m = r.statusText; try { const j = await r.json(); m = Array.isArray(j.detail) ? j.detail.map(x => x.msg).join("; ") : (j.detail || m); } catch { /* not json */ } const e = new Error(C.errorText(r.status, m)); e.status = r.status; throw e; }
        const blob = await r.blob();
        const name = C.filenameFrom(r.headers.get("content-disposition"), fallback);
        const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 4000);
        setStatus(`Downloaded ${name} (${C.fmtBytes(blob.size)})`); toast(`Downloaded ${name}`, "ok");
      } catch (e) { setStatus("Failed"); showErr([e.message]); throw e; }
    }).catch(() => {});
  }
  $("#rp-pdf").onclick = () => download($("#rp-pdf"), "/report/pdf", {}, "DataPilot_Report.pdf");
  $("#rp-html").onclick = () => download($("#rp-html"), "/report/html", {}, "DataPilot_Report.html");
  $("#rp-csv").onclick = () => { const t = $("#rp-tbl").value; download($("#rp-csv"), "/report/csv", { table: t }, t === "all" ? "DataPilot_Tables.zip" : "table.csv"); };
}
