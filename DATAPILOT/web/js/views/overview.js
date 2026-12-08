import { api, url } from "../api.js";
import { S } from "../store.js";
import { $, $$, esc, icon, fmt, pct, kpi, ring, table, pageHead, callout, empty, kindIcon, sparkBars, debounce, toast, tabs } from "../ui.js";
import { mount, donut, colors } from "../charts.js";
import { loadFile, loadSample, resetAll } from "../actions.js";

const FEATURES = [
  ["studio", "wand-sparkles", "Data Studio", "One-click cleaning: imputation, de-duplication, outliers, encoding, scaling."],
  ["insights", "activity", "Insights", "Descriptive stats, correlations, outliers and missing-value patterns."],
  ["visualize", "bar-chart-3", "Visualize", "Seven interactive chart types with live controls and PNG export."],
  ["analyst", "bot", "AI Analyst", "Evidence-based health score, risks and testable hypotheses."],
  ["ask", "message-square", "Ask Data", "Plain-English (and voice) questions answered by safe, deterministic queries."],
  ["predict", "flask-conical", "Predict Lab", "Train a baseline model, see what drives the target."],
];

export async function render(el) {
  const p = S.profile;
  if (!p) return landing(el);
  const n = p.col_count;
  const complete = Math.max(0, 100 - p.missing_pct_overall);
  const k = p.columns_detail;
  el.innerHTML = pageHead("Workspace", esc(p.name), `Profiled in <b>${p.processing_mode}</b> mode · ${p.file_size_mb} MB on disk · ${p.memory_usage_mb} MB in memory.`,
    `<div class="row"><button class="btn" id="dl">${icon("download", 16)}Download CSV</button><label class="btn" for="rep" style="cursor:pointer">${icon("upload", 16)}Replace</label><input type="file" id="rep" accept=".csv" class="sr"><button class="btn ghost" id="rst">${icon("trash-2", 16)}Clear</button></div>`) + `
  <div class="grid g5">
    ${kpi("Rows", p.row_count.toLocaleString(), `${p.processing_mode}`, "table-2")}
    ${kpi("Columns", p.col_count, `${p.numerical_columns.length} num · ${p.categorical_columns.length} cat`, "columns-3")}
    ${kpi("Missing cells", p.total_missing_cells.toLocaleString(), `${pct(p.missing_pct_overall, 2)} of all cells`, "circle-check", p.total_missing_cells ? "down" : "up")}
    ${kpi("Duplicate rows", p.duplicate_count == null ? "Deferred" : p.duplicate_count.toLocaleString(), p.duplicate_count ? "can be removed in Data Studio" : "none found", "copy", p.duplicate_count ? "down" : "up")}
    ${kpi("Memory", `${p.memory_usage_mb.toFixed(2)}<small style="font-size:14px;color:var(--mut)"> MB</small>`, `file ${p.file_size_mb} MB`, "cpu")}
  </div>
  ${p.chunked ? `<div class="mt">${callout("warn", `<b>Memory-aware mode:</b> this file exceeds the in-memory threshold and was profiled in streaming chunks. Cleaning, charts, EDA and queries need the data in memory — raise the threshold when uploading to enable them.`)}</div>` : ""}
  <div class="grid mt" style="grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,1.2fr)">
    <div class="card"><div class="card-h"><h3>Completeness</h3></div><div class="row" style="justify-content:center;padding:6px 0 4px">${ring(complete, { size: 168, stroke: 13, color: complete > 95 ? "var(--ok)" : complete > 80 ? "var(--warn)" : "var(--bad)", label: complete.toFixed(1) + "%", sub: "cells populated" })}</div></div>
    <div class="card"><div class="card-h"><h3>Column types</h3></div><div id="donut" style="height:215px"></div></div>
    <div class="card"><div class="card-h"><h3>Suggested next steps</h3></div><ul class="tl ${S.profile.has_clean ? "" : "idle"}" style="margin:0;padding-left:26px">${next(p)}</ul></div>
  </div>
  <div class="mt2"><div class="card-h"><h3 style="font-size:19px">Columns</h3><div class="sp"></div><div class="chips" id="kf"></div><input id="cs" type="search" placeholder="Filter columns…" style="width:190px"></div><div class="cc-grid" id="ccs"></div></div>
  <div class="mt2"><div class="card-h"><h3 style="font-size:19px">Data explorer</h3><div class="sp"></div><div id="srcseg"></div><input id="rq" type="search" placeholder="Search all cells…" style="width:230px"></div><div id="exp"></div></div>`;

  $("#dl").onclick = () => location.href = url("/dataset/download");
  $("#rst").onclick = resetAll;
  $("#rep").onchange = (e) => loadFile(e.target.files[0]);
  $$(".tl-go").forEach(b => b.onclick = () => location.hash = b.dataset.to);
  mount($("#donut"), donut([
    { name: "Numerical", value: p.numerical_columns.length, color: colors.numeric() }, { name: "Categorical", value: p.categorical_columns.length, color: colors.categorical() },
    { name: "Datetime", value: p.datetime_columns.length, color: colors.datetime() }, { name: "Boolean", value: p.boolean_columns.length, color: colors.boolean() }]));

  // columns grid
  const cols = k || p.missing_table.rows.map(r => ({ name: r[0], dtype: r[1], kind: p.numerical_columns.includes(r[0]) ? "numeric" : p.datetime_columns.includes(r[0]) ? "datetime" : p.boolean_columns.includes(r[0]) ? "boolean" : "categorical", missing: r[2], missing_pct: r[3], unique: null }));
  let kind = "all", q = "";
  const kinds = ["all", "numeric", "categorical", "datetime", "boolean"];
  const drawCols = () => {
    $("#kf").innerHTML = kinds.map(x => `<button class="chip ${kind === x ? "on" : ""}" data-k="${x}">${x[0].toUpperCase() + x.slice(1)}${x !== "all" ? ` <span class="mut">${cols.filter(c => c.kind === x).length}</span>` : ""}</button>`).join("");
    $$("#kf .chip").forEach(b => b.onclick = () => { kind = b.dataset.k; drawCols(); });
    const list = cols.filter(c => (kind === "all" || c.kind === kind) && c.name.toLowerCase().includes(q));
    $("#ccs").innerHTML = list.map(c => `<div class="cc k-${c.kind}"><div class="cc-h"><span class="ki">${icon(kindIcon[c.kind], 14)}</span><b title="${esc(c.name)}">${esc(c.name)}</b></div>
      ${c.spark ? sparkBars(c.spark) : ""}
      <div class="meta"><small>${esc(c.dtype)}</small><small>${c.unique != null ? c.unique.toLocaleString() + " unique" : ""}</small></div>
      ${c.kind === "numeric" && c.mean != null ? `<div class="meta"><small>μ ${fmt(c.mean)}</small><small>${fmt(c.min)} → ${fmt(c.max)}</small></div>` : c.top?.length ? `<small style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">Top: ${esc(c.top[0][0])} (${c.top[0][1].toLocaleString()})</small>` : ""}
      <div><div class="mbar"><i style="width:${Math.min(100, c.missing_pct)}%"></i></div><small>${c.missing ? `${c.missing.toLocaleString()} missing · ${pct(c.missing_pct)}` : "complete"}</small></div></div>`).join("") || `<p class="mut">No columns match.</p>`;
  };
  drawCols();
  $("#cs").oninput = (e) => { q = e.target.value.toLowerCase(); drawCols(); };

  // data explorer
  if (p.chunked) { $("#exp").innerHTML = `<p class="mut" style="margin-bottom:10px">Streaming mode — showing the first ${p.preview.rows.length} rows only.</p>` + table(p.preview); $("#rq").style.display = "none"; return; }
  const st = { page: 1, q: "", sort: "", desc: false, source: "auto" };
  const drawSeg = () => {
    if (!p.has_clean) { $("#srcseg").innerHTML = ""; return; }
    $("#srcseg").innerHTML = `<div class="seg">${[["auto", "Active"], ["raw", "Raw"], ["clean", "Cleaned"]].map(([v, l]) => `<button data-v="${v}" class="${st.source === v ? "on" : ""}">${l}</button>`).join("")}</div>`;
    $$("#srcseg button").forEach(b => b.onclick = () => { st.source = b.dataset.v; st.page = 1; drawSeg(); load(); });
  };
  async function load() {
    const d = await api(`/dataset/rows?page=${st.page}&size=12&q=${encodeURIComponent(st.q)}&sort=${encodeURIComponent(st.sort)}&desc=${st.desc}&source=${st.source}`);
    st.page = d.page;
    $("#exp").innerHTML = table(d, { sortable: true, sort: st.sort, desc: st.desc, maxH: 520 }) + `<div class="pager"><span>${d.total.toLocaleString()} row${d.total === 1 ? "" : "s"}${st.q ? " match" : ""} · page ${d.page} of ${d.pages}</span><div class="row"><button class="btn sm" id="pp" ${d.page <= 1 ? "disabled" : ""}>${icon("chevron-left", 15)}Prev</button><button class="btn sm" id="pn" ${d.page >= d.pages ? "disabled" : ""}>Next${icon("chevron-right", 15)}</button></div></div>`;
    $$("#exp th.sortable").forEach(th => th.onclick = () => { const c = th.dataset.col; st.desc = st.sort === c ? !st.desc : false; st.sort = c; load(); });
    $("#pp").onclick = () => { st.page--; load(); }; $("#pn").onclick = () => { st.page++; load(); };
  }
  drawSeg(); await load();
  $("#rq").oninput = debounce((e) => { st.q = e.target.value; st.page = 1; load(); }, 280);
}

function next(p) {
  const steps = [];
  const btn = (to, t) => `<button class="btn sm tl-go" data-to="${to}" style="margin-top:6px">${t}${icon("chevron-right", 14)}</button>`;
  if (p.chunked) return `<li><b>Raise the memory threshold</b><small>Re-upload with a higher limit to unlock the full toolkit.</small></li>`;
  steps.push(`<li><b>Clean the data</b><small>${p.total_missing_cells || p.duplicate_count ? `${p.total_missing_cells} missing cells and ${p.duplicate_count || 0} duplicates to handle.` : "Already tidy — optional encoding & scaling."}</small>${p.has_clean ? "" : btn("#/studio", "Open Data Studio")}</li>`);
  steps.push(`<li><b>Explore & visualise</b><small>Correlations, distributions and outliers.</small>${btn("#/insights", "Run Insights")}</li>`);
  steps.push(`<li><b>Ask or predict</b><small>Questions in plain English, or a baseline model.</small>${btn("#/ask", "Ask Data")}</li>`);
  return steps.join("");
}

async function landing(el) {
  let samples = []; try { samples = await api("/samples"); } catch {}
  el.innerHTML = `<section class="hero"><div>
      <div class="eyebrow">${icon("sparkles", 14)} AI-powered · voice-enabled · open-source stack</div>
      <h1>From raw CSV to <em>decisions</em>, in minutes.</h1>
      <p class="lead">DataPilot cleans your data, finds the patterns, draws the charts, answers questions in plain English and trains a baseline model — all in one workspace.</p>
      <div class="row"><button class="btn pri" id="try">${icon("zap", 17)}Try the demo dataset</button><button class="btn" id="browse">${icon("file-up", 17)}Upload a CSV</button></div></div>
    <div><div class="drop" id="drop" tabindex="0" role="button" aria-label="Upload CSV"><div class="big">${icon("file-up", 30)}</div><h3>Drop your CSV here</h3><p>or click to browse · up to 200 MB · UTF-8 / Latin-1</p>
      <div class="samples" id="smp">${samples.map(s => `<button class="chip" data-f="${esc(s.file)}">${icon("database", 14)}${esc(s.file.replace(".csv", ""))} <span class="mut">${s.rows} rows</span></button>`).join("")}</div></div>
      <details class="adv"><summary>${icon("settings-2", 15)} Memory &amp; ingestion settings</summary><div class="card"><p class="sub" style="margin-bottom:14px">Files above the threshold are streamed in chunks to protect RAM. Lower it to demonstrate chunk-based processing on small files.</p>
        <div class="grid g2"><div class="field"><label>Memory threshold: <b id="thv">25</b> MB</label><input type="range" id="thr" min="0.01" max="100" step="0.01" value="25"></div>
        <div class="field"><label>Chunk size (rows)</label><select id="chk">${[100, 500, 1000, 5000, 10000, 25000].map(v => `<option ${v === 10000 ? "selected" : ""}>${v}</option>`).join("")}</select></div></div></div></details>
      <input type="file" id="file" accept=".csv" class="sr"></div></section>
    <div class="grid g3 mt2">${FEATURES.map(([id, ic, t, d]) => `<button class="feat" data-id="${id}"><span class="fi">${icon(ic, 21)}</span><span><b>${t}</b><small>${d}</small></span></button>`).join("")}</div>`;
  const opts = () => ({ threshold: +$("#thr").value, chunk: +$("#chk").value });
  $("#thr").oninput = (e) => $("#thv").textContent = e.target.value;
  const pick = () => $("#file").click();
  $("#browse").onclick = pick; $("#drop").onclick = (e) => { if (!e.target.closest(".chip")) pick(); };
  $("#drop").onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } };
  $("#file").onchange = (e) => loadFile(e.target.files[0], opts());
  ["dragenter", "dragover"].forEach(ev => $("#drop").addEventListener(ev, e => { e.preventDefault(); $("#drop").classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => $("#drop").addEventListener(ev, e => { e.preventDefault(); $("#drop").classList.remove("over"); }));
  $("#drop").addEventListener("drop", e => loadFile(e.dataTransfer.files[0], opts()));
  $$("#smp .chip").forEach(b => b.onclick = (e) => { e.stopPropagation(); loadSample(b.dataset.f); });
  $("#try").onclick = () => loadSample(samples.find(s => s.rows > 100)?.file || samples[0]?.file);
  $$(".feat").forEach(b => b.onclick = () => toast("Load a dataset first — try the demo to see it in action.", "info"));
}
