import { api, url } from "../api.js";
import { S } from "../store.js";
import { $, $$, esc, icon, fmt, kpi, table, pageHead, callout, empty, busy, tabs, toast } from "../ui.js";
import { changed } from "../actions.js";

const STEPS = [["Normalise data types", "Safe parsing of numbers, booleans and dates."], ["Remove duplicates", "Exact-duplicate rows are dropped."], ["Impute missing values", "Median / mean for numbers; mode / constant for categories."], ["Detect outliers (IQR)", "Tukey fences: Q1 − 1.5·IQR … Q3 + 1.5·IQR."], ["Encode & scale", "Optional one-hot encoding and z-score standardisation."]];

export async function render(el) {
  const p = S.profile;
  if (p.chunked) { el.innerHTML = pageHead("Prepare", "Data Studio", "") + callout("warn", `<b>Memory consideration:</b> this dataset was streamed in chunks, so global imputation, scaling and encoding aren't available. Re-upload with a higher memory threshold to clean it here.`); return; }
  const cfg = S.prepCfg || { handle_missing: true, num_missing_strategy: "median", cat_missing_strategy: "mode", remove_duplicates: true, detect_outliers: true, remove_outliers: false, encode_categorical: false, max_cardinality: 50, scale_numerical: false, exclude_id_scaling: true };
  const sw = (k, t, d) => `<label class="switch"><input type="checkbox" data-k="${k}" ${cfg[k] ? "checked" : ""}><span class="tr"></span><span><b>${t}</b><small>${d}</small></span></label>`;
  el.innerHTML = pageHead("Prepare", "Data Studio", "Design a cleaning pipeline, run it, and compare before vs after. Your original data is never modified.") + `
  <div class="split"><div class="card sticky"><div class="card-h"><h3>Pipeline</h3></div>
    ${sw("handle_missing", "Handle missing values", "Impute numeric and categorical gaps")}
    ${sw("remove_duplicates", "Remove duplicate rows", "Drop exact duplicates")}
    ${sw("detect_outliers", "Detect outliers (IQR)", "Flag extreme values per numeric column")}
    ${sw("remove_outliers", "Remove outliers", "Drop flagged rows — off by default to preserve distributions")}
    ${sw("encode_categorical", "One-hot encode categories", "Machine-learning ready indicators")}
    ${sw("scale_numerical", "Standardise numeric columns", "z = (x − mean) / std")}
    <details class="adv"><summary>${icon("sliders-horizontal", 15)} Advanced</summary>
      <div class="stack" style="margin-top:12px"><div class="field"><label>Numeric imputation</label><select data-k="num_missing_strategy"><option>median</option><option>mean</option></select></div>
      <div class="field"><label>Categorical imputation</label><select data-k="cat_missing_strategy"><option>mode</option><option>constant</option></select></div>
      <div class="field"><label>Max cardinality to encode</label><input type="number" data-k="max_cardinality" min="5" max="200" step="5" value="${cfg.max_cardinality}"></div>
      <label class="switch"><input type="checkbox" data-k="exclude_id_scaling" ${cfg.exclude_id_scaling ? "checked" : ""}><span class="tr"></span><span><b>Skip ID columns when scaling</b></span></label></div></details>
    <button class="btn pri" id="run" style="width:100%;margin-top:18px">${icon("play", 16)}Run pipeline</button></div>
  <div id="res"></div></div>`;
  $$("select[data-k]").forEach(s => s.value = cfg[s.dataset.k]);
  const read = () => { const c = {}; $$("[data-k]").forEach(i => c[i.dataset.k] = i.type === "checkbox" ? i.checked : i.type === "number" ? +i.value : i.value); S.prepCfg = c; return c; };
  $("#run").onclick = () => busy($("#run"), async () => {
    const d = await api("/preprocess", { method: "POST", body: read() });
    S.profile = d.profile; S.eda = S.analyst = S.pred = null; S.prepRes = d; changed("soft"); window.dispatchEvent(new Event("dp:soft"));
    show(d); toast("Pipeline complete — downstream analyses will use the cleaned data.", "ok");
  });
  if (S.prepRes && p.has_clean) show(S.prepRes); else idle();

  function idle() {
    $("#res").innerHTML = `<div class="card"><div class="card-h"><h3>What will happen</h3></div><ol class="tl idle" style="margin:0;padding-left:26px">${STEPS.map(([t, d]) => `<li><b>${t}</b><small>${d}</small></li>`).join("")}</ol></div>`;
  }
  function show(d) {
    const s = d.summary, b = s.before, a = s.after;
    const dl = (x, inv) => { const v = x; return v === 0 ? "no change" : `${v > 0 ? "+" : ""}${v.toLocaleString()}`; };
    $("#res").innerHTML = `<div class="grid g4">
      ${kpi("Rows", a.rows.toLocaleString(), dl(a.rows - b.rows) + ` (was ${b.rows.toLocaleString()})`, "table-2", a.rows < b.rows ? "down" : "")}
      ${kpi("Columns", a.cols, dl(a.cols - b.cols) + ` (was ${b.cols})`, "columns-3")}
      ${kpi("Missing cells", a.missing_total.toLocaleString(), `${dl(a.missing_total - b.missing_total)} (was ${b.missing_total.toLocaleString()})`, "circle-check", a.missing_total < b.missing_total ? "up" : "")}
      ${kpi("Outliers flagged", s.outliers_detected.toLocaleString(), s.outliers_removed ? `${s.outliers_removed} removed` : "kept in data", "target")}</div>
    <div class="card mt"><div class="card-h"><h3>Before vs after</h3></div>${table(s.comparison_table)}</div>
    <div class="card mt" id="tb"></div>
    <div class="card mt"><div class="card-h"><h3>Cleaned data preview</h3><div class="sp"></div><a class="btn sm" href="${url('/dataset/download?source=clean')}">${icon("download", 15)}Download CSV</a><button class="btn sm pri" id="go">${icon("activity", 15)}Explore in Insights</button></div>${table(d.preview, { maxH: 380 })}</div>`;
    $("#go").onclick = () => location.hash = "#/insights";
    const log = s.pipeline_log, ot = log.outlier_detection?.summary_table;
    tabs($("#tb"), [
      { label: "Execution log", icon: "list-checks", render: () => `<ul class="finds">${(log.steps_executed || []).map(x => `<li>${icon("circle-check", 17)}<span>${esc(x)}</span></li>`).join("") || "<li class='mut'>No steps ran.</li>"}</ul>` },
      { label: "Missing values", icon: "layers", render: () => s.imputation_log?.length ? table({ columns: ["Column", "Missing before", "After", "Strategy", "Fill value"], rows: s.imputation_log.map(r => [r.column, r.missing_before, r.missing_after, r.strategy, String(r.fill_value)]) }, { bars: ["Missing before"] }) : callout("info", "No missing values were found, or imputation was disabled.") },
      { label: "Outliers (IQR)", icon: "target", render: () => ot?.rows?.length ? table(ot) + `<p class="sub" style="margin-top:10px">Lower = Q1 − 1.5×IQR · Upper = Q3 + 1.5×IQR. ${s.outliers_removed ? `<b class="warn">${s.outliers_removed} rows removed.</b>` : "Flagged rows were kept to preserve the original distribution."}</p>` : callout("info", "No outlier statistics available.") },
      { label: "Encoding & scaling", icon: "sliders-horizontal", render: () => `<div class="grid g2"><div><div class="lbl">One-hot encoded (${s.encoded_columns.length})</div><p style="margin-top:8px">${s.encoded_columns.map(c => `<code>${esc(c)}</code> `).join("") || '<span class="mut">None</span>'}</p><p class="sub mt">${s.generated_dummy_columns.length} indicator columns generated.</p></div><div><div class="lbl">Standardised (${s.scaled_columns.length})</div><p style="margin-top:8px">${s.scaled_columns.map(c => `<code>${esc(c)}</code> `).join("") || '<span class="mut">None</span>'}</p></div></div>` },
    ]);
  }
}
