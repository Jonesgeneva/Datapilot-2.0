// Phase 8 — Predictive Analytics page (replaces the Phase "Predict Lab" baseline view; the old /api/predict routes remain for compatibility).
import { api } from "../api.js";
import { S } from "../store.js";
import { $, $$, esc, icon, fmt, kpi, pageHead, callout, busy, toast, table, tabs, debounce, badge, kindIcon } from "../ui.js";
import { mount, pal, css } from "../charts.js";
import * as C from "../predictive-core.js";

export async function render(el) {
  const p = S.profile;
  const head = pageHead("Intelligence", "Predictive analytics", "Pick what to predict, choose the inputs, train a model on part of your data and see how it does on rows it has never seen. Nothing leaves your computer.");
  if (p.chunked) { el.innerHTML = head + callout("warn", "<b>This dataset was streamed in chunks.</b> Model training needs the data in memory and chunk-based training is not implemented. Re-upload with a higher memory threshold, or upload a smaller sample of rows."); return; }
  let ov;
  try { ov = await api("/predictive/overview"); }
  catch (e) { el.innerHTML = head + callout("warn", esc(e.message)); return; }

  const key = `${p.name || ""}|${ov.rows}|${ov.columns.length}`;
  if (!S.pm || S.pm.key !== key) S.pm = { key, cfg: null, detect: null, result: null, cmp: null, models: [], active: null, form: {}, tab: 0, schemas: {} };
  const st = S.pm;
  st.models = ov.trained_models || st.models;
  const targets = ov.columns.filter(c => c.target_support.regression || c.target_support.classification);
  if (!targets.length) { el.innerHTML = head + callout("warn", "No column in this dataset is suitable as a prediction target (each needs at least two distinct values)."); return; }
  if (!st.cfg) {
    const last = targets[targets.length - 1].name;
    st.cfg = { target: last, task: null, features: [], model: null, test_size: ov.defaults.test_size, seed: ov.defaults.seed, params: {}, drop_duplicates: true, metric: null };
  }
  const cfg = st.cfg;
  const colByName = Object.fromEntries(ov.columns.map(c => [c.name, c]));
  if (!colByName[cfg.target]) cfg.target = targets[0].name;

  el.innerHTML = head + `
  <div class="grid g4 pa-sum">${kpi("Rows", fmt(ov.rows), ov.source, "table-2")}${kpi("Columns", ov.columns.length, "", "columns-3")}
    ${kpi("Usable inputs", ov.columns.filter(c => c.usable_as_feature).length, "identifiers/dates excluded", "list-checks")}${kpi("Trained models", `<span id="pa-nmodels">${st.models.length}</span>`, `kept in memory only`, "flask-conical")}</div>
  <div class="split mt"><div class="card sticky pa-cfg"><div class="stack">
    <form id="pa-form" novalidate class="stack" aria-label="Model configuration">
      <fieldset class="pa-fs"><legend>1 · Target &amp; task</legend>
        <div class="field"><label for="pa-target">What do you want to predict?</label>
          <select id="pa-target">${targets.map(t => `<option value="${esc(t.name)}" ${t.name === cfg.target ? "selected" : ""}>${esc(t.name)}</option>`).join("")}</select></div>
        <div id="pa-detect" class="pa-detect" aria-live="polite"></div>
        <div class="pa-radios" role="radiogroup" aria-label="Task type">
          <label class="pa-radio"><input type="radio" name="pa-task" value="regression"><span><b>Regression</b><small>predict a number</small></span></label>
          <label class="pa-radio"><input type="radio" name="pa-task" value="classification"><span><b>Classification</b><small>predict a category</small></span></label></div></fieldset>
      <fieldset class="pa-fs"><legend>2 · Input features</legend>
        <div class="row"><span class="sub" id="pa-fcount"></span><span class="sp"></span><button type="button" class="linkbtn" id="pa-all">Select usable</button><button type="button" class="linkbtn" id="pa-none">Clear</button></div>
        <div id="pa-feats" class="pa-feats" role="group" aria-label="Feature columns"></div>
        <div id="pa-issues" aria-live="polite"></div></fieldset>
      <fieldset class="pa-fs"><legend>3 · Model &amp; training</legend>
        <div class="field"><label for="pa-model">Algorithm</label><select id="pa-model"></select></div>
        <div class="field"><label for="pa-ts">Test split: <b id="pa-tsv"></b></label><input type="range" id="pa-ts" min="10" max="50" step="5"><small class="sub">Share of rows held back to measure accuracy on unseen data.</small></div>
        <div class="field"><label for="pa-seed">Random state</label><input type="number" id="pa-seed" min="0" max="2147483647" step="1"><small class="sub">Same value = same split and same results.</small></div>
        <div id="pa-params" class="stack"></div>
        <label class="pa-check"><input type="checkbox" id="pa-dedup"> Remove exact duplicate rows from the training copy</label></fieldset>
      <div class="stack">
        <button type="button" class="btn pri" id="pa-train">${icon("play", 16)}<span id="pa-trainlbl">Train model</span></button>
        <div class="field"><label for="pa-metric">Pick the best model by (test set)</label><select id="pa-metric"></select></div>
        <button type="button" class="btn" id="pa-compare">${icon("bar-chart-3", 16)}Compare all models</button></div>
    </form>
    <p class="sub">${icon("shield-check", 13)} Missing values are filled and categories encoded <b>inside</b> the pipeline, fitted on training rows only. Your dataset is never modified.</p></div></div>
  <div id="pa-res" aria-live="polite"></div></div>`;

  // ---------------------------------------------------------------- configuration panel
  const radios = $$('input[name="pa-task"]', el);
  const paintTask = () => radios.forEach(r => { const col = colByName[cfg.target]; r.checked = r.value === cfg.task; r.disabled = !col.target_support[r.value]; r.closest("label").classList.toggle("off", r.disabled); });
  const paintFeats = () => {
    $("#pa-feats").innerHTML = ov.columns.filter(c => c.name !== cfg.target).map((c, i) => {
      const on = cfg.features.includes(c.name), dis = !c.usable_as_feature;
      return `<label class="pa-feat ${dis ? "off" : ""}" title="${esc(dis ? c.reason : c.name)}"><input type="checkbox" data-f="${i}" ${on ? "checked" : ""} ${dis ? "disabled" : ""}>
        <span class="pa-fn">${esc(c.name)}</span><span class="badge">${icon(kindIcon[c.kind] || "hash", 12)}${esc(c.kind)}</span>${c.missing_pct > 0 ? `<span class="pa-miss">${c.missing_pct}% missing</span>` : ""}${dis ? `<small class="pa-why">${esc(c.reason)}</small>` : ""}</label>`;
    }).join("");
    const cand = ov.columns.filter(c => c.name !== cfg.target);
    $$("#pa-feats input", el).forEach(cb => cb.onchange = () => { const n = cand[+cb.dataset.f].name; cfg.features = cb.checked ? [...new Set([...cfg.features, n])] : cfg.features.filter(f => f !== n); featChanged(); });
    $("#pa-fcount").textContent = `${cfg.features.length} selected`;
  };
  const paintModel = () => {
    const ms = C.modelsFor(ov.catalog, cfg.task);
    if (!ms.find(m => m[0] === cfg.model)) { cfg.model = ms[0] && ms[0][0]; cfg.params = {}; }
    $("#pa-model").innerHTML = ms.map(([k, v]) => `<option value="${k}" ${k === cfg.model ? "selected" : ""}>${esc(v)}</option>`).join("");
    const specs = C.paramSpecs(ov.catalog, cfg.model, cfg.task);
    for (const s of specs) if (!(s.name in cfg.params)) cfg.params[s.name] = s.default;
    for (const k of Object.keys(cfg.params)) if (!specs.find(s => s.name === k)) delete cfg.params[k];
    $("#pa-params").innerHTML = specs.map((s, i) => s.type === "bool"
      ? `<label class="pa-check"><input type="checkbox" data-p="${i}" ${cfg.params[s.name] ? "checked" : ""}> ${esc(s.label)}</label>`
      : `<div class="field"><label for="pa-p${i}">${esc(s.label)} <small class="sub">(${s.min}–${s.max})</small></label><input id="pa-p${i}" data-p="${i}" type="number" min="${s.min}" max="${s.max}" step="${s.type === "int" ? 1 : "any"}" value="${cfg.params[s.name]}"></div>`).join("")
      + (specs.length ? "" : `<p class="sub">No settings for this algorithm.</p>`);
    $$("#pa-params [data-p]", el).forEach(inp => inp.oninput = inp.onchange = () => { const s = specs[+inp.dataset.p]; cfg.params[s.name] = s.type === "bool" ? inp.checked : inp.value; });
    $("#pa-trainlbl").textContent = `Train ${C.taskLabel(cfg.task).toLowerCase()} model`;
    const mets = C.compareMetrics(ov.catalog, cfg.task);
    if (!mets.find(m => m.key === cfg.metric)) cfg.metric = mets[0] && mets[0].key;
    $("#pa-metric").innerHTML = mets.map(m => `<option value="${m.key}" ${m.key === cfg.metric ? "selected" : ""}>${esc(m.label)} (${m.higher ? "higher" : "lower"} is better)</option>`).join("");
  };
  const paintDetect = () => {
    const d = st.detect, box = $("#pa-detect");
    if (!d) { box.innerHTML = ""; return; }
    box.innerHTML = `<div class="callout ${d.confidence === "high" ? "info" : "warn"}">${icon(d.confidence === "high" ? "sparkles" : "triangle-alert", 16)}<div><b>Suggested: ${C.taskLabel(d.task)}</b> <span class="sub">(${esc(d.confidence)} confidence)</span><br><span class="sub">${esc(d.reason)}. ${d.confidence === "high" ? "You can change it below." : "Please confirm the task below."}</span></div></div>`;
  };
  const showIssues = (v) => {
    const box = $("#pa-issues");
    if (!v) { box.innerHTML = ""; return; }
    const li = (a, kind) => a.map(x => `<li class="pa-${kind}">${icon(kind === "err" ? "circle-alert" : "triangle-alert", 14)}<span>${esc(x.message || x)}</span></li>`).join("");
    box.innerHTML = (v.errors.length || v.warnings.length) ? `<ul class="pa-issues">${li(v.errors, "err")}${li(v.warnings.slice(0, 6), "warn")}${v.warnings.length > 6 ? `<li class="sub">+${v.warnings.length - 6} more notices</li>` : ""}</ul>` : `<p class="sub pa-okmsg">${icon("circle-check", 14)} Configuration looks valid.</p>`;
  };
  const validateNow = debounce(async () => {
    if (!cfg.task || !cfg.features.length) { showIssues(cfg.features.length ? null : { errors: [{ message: "Select at least one feature." }], warnings: [] }); return; }
    try { st.validation = await api("/predictive/validate", { method: "POST", body: { target: cfg.target, features: cfg.features, task: cfg.task } }); showIssues(st.validation); }
    catch (e) { showIssues({ errors: [{ message: e.message }], warnings: [] }); }
  }, 300);
  const featChanged = () => { $("#pa-fcount").textContent = `${cfg.features.length} selected`; validateNow(); };
  async function detect(applySuggestion) {
    try {
      st.detect = await api("/predictive/detect-task", { method: "POST", body: { target: cfg.target } });
      if (applySuggestion || !cfg.task || !colByName[cfg.target].target_support[cfg.task]) cfg.task = st.detect.task;
    } catch (e) { st.detect = null; toast(e.message, "bad"); }
    paintDetect(); paintTask(); paintModel(); validateNow();
  }
  $("#pa-target").onchange = (e) => { cfg.target = e.target.value; cfg.features = C.defaultFeatures(ov.columns, cfg.target); cfg.task = null; paintFeats(); detect(true); };
  radios.forEach(r => r.onchange = () => { cfg.task = r.value; paintTask(); paintModel(); validateNow(); });
  $("#pa-all").onclick = () => { cfg.features = C.defaultFeatures(ov.columns, cfg.target); paintFeats(); validateNow(); };
  $("#pa-none").onclick = () => { cfg.features = []; paintFeats(); validateNow(); };
  $("#pa-model").onchange = (e) => { cfg.model = e.target.value; cfg.params = {}; paintModel(); };
  $("#pa-metric").onchange = (e) => { cfg.metric = e.target.value; };
  const ts = $("#pa-ts"), tsv = $("#pa-tsv"), seed = $("#pa-seed"), dedup = $("#pa-dedup");
  ts.value = Math.round(cfg.test_size * 100); tsv.textContent = `${ts.value}%`; seed.value = cfg.seed; dedup.checked = cfg.drop_duplicates;
  ts.oninput = () => { cfg.test_size = +ts.value / 100; tsv.textContent = `${ts.value}%`; };
  seed.oninput = () => { cfg.seed = seed.value === "" ? "" : +seed.value; };
  dedup.onchange = () => { cfg.drop_duplicates = dedup.checked; };
  $("#pa-form").onsubmit = (e) => e.preventDefault();

  const payload = () => {
    const params = {};
    for (const s of C.paramSpecs(ov.catalog, cfg.model, cfg.task)) {
      const r = C.coerceParam(s, cfg.params[s.name]);
      if (!r.ok) throw new Error(r.error);
      params[s.name] = r.value;
    }
    const problems = C.validateConfig(cfg, ov);
    if (problems.length) throw new Error(problems[0]);
    return { target: cfg.target, features: cfg.features, task: cfg.task, model: cfg.model, params, test_size: cfg.test_size, seed: +cfg.seed, drop_duplicates: cfg.drop_duplicates, metric: cfg.metric };
  };
  const status = (msg) => { $("#pa-res").innerHTML = `<div class="card pa-wait" role="status">${icon("rotate-ccw", 22)}<div><b>${esc(msg)}</b><br><span class="sub">Preparing data → splitting → fitting on the training rows → scoring on the held-out rows. This runs in one request, so there is no step-by-step progress bar.</span></div></div>`; };

  $("#pa-train").onclick = () => busy($("#pa-train"), async () => {
    let body; try { body = payload(); } catch (e) { toast(e.message, "bad"); showIssues({ errors: [{ message: e.message }], warnings: [] }); return; }
    status(`Training ${C.modelsFor(ov.catalog, cfg.task).find(m => m[0] === cfg.model)?.[1] || "model"}…`);
    try {
      st.result = await api("/predictive/train", { method: "POST", body });
      S.pred = { headline: st.result.headline };
      st.schemas[st.result.model_id] = st.result.schema; st.active = st.result.model_id; st.form = {};
      await refreshModels(); st.tab = 0; paintResults(); window.dispatchEvent(new Event("dp:soft"));
    } catch (e) { paintResults(); throw e; }
  }).catch(() => {});
  $("#pa-compare").onclick = () => busy($("#pa-compare"), async () => {
    let body; try { body = payload(); } catch (e) { toast(e.message, "bad"); showIssues({ errors: [{ message: e.message }], warnings: [] }); return; }
    const { model, params, ...rest } = body;
    status("Training and comparing all models on the same split…");
    try {
      st.cmp = await api("/predictive/compare", { method: "POST", body: { ...rest, params: { [model]: params } } });
      await refreshModels(); st.tab = 1; paintResults();
      const best = st.cmp.results.find(r => r.model_id === (st.cmp.best && st.cmp.best.model_id));
      if (best) { st.active = best.model_id; }
    } catch (e) { paintResults(); throw e; }
  }).catch(() => {});

  async function refreshModels() {
    st.models = (await api("/predictive/models")).models;
    const n = $("#pa-nmodels"); if (n) n.textContent = st.models.length;
  }

  // ---------------------------------------------------------------- results
  function paintResults() {
    const box = $("#pa-res");
    if (!st.result && !st.cmp && !st.models.length) {
      box.innerHTML = `<div class="card empty"><div class="big">${icon("flask-conical", 28)}</div><h3>Train your first model</h3><p>Choose a target, review the suggested task and features on the left, then train. You'll see honest metrics on held-out data, a comparison against a naive baseline, and a form to try the model on new values.</p></div>`;
      return;
    }
    tabs(box, [
      { label: "Evaluation", icon: "activity", render: () => st.result ? evalHtml(st.result) : emptyTab("Train a model to see its evaluation."), after: (b) => st.result && evalAfter(b, st.result) },
      { label: "Compare", icon: "bar-chart-3", render: () => st.cmp ? cmpHtml(st.cmp) : emptyTab("Use “Compare all models” to train every algorithm on the same split and rank them on the test set."), after: (b) => st.cmp && cmpAfter(b, st.cmp) },
      { label: "Predict", icon: "wand-sparkles", render: predictHtml, after: predictAfter },
    ], st.tab);
    $$(".tabs button", box).forEach((b, i) => b.addEventListener("click", () => { st.tab = i; }));
  }
  const emptyTab = (t) => `<div class="card empty"><p>${esc(t)}</p></div>`;

  function evalHtml(r) {
    const v = C.verdict(r), m = r.metrics, keys = C.kpiKeys(r.task, m);
    const dn = C.dataNote(r.data || {});
    const base = r.task === "regression" ? kpi("Baseline RMSE", C.fmtMetric("RMSE", r.baseline.RMSE), r.baseline.label, "target") : kpi("Baseline accuracy", C.fmtMetric("Accuracy", r.baseline.Accuracy), r.baseline.label, "target");
    const warns = (r.warnings || []).filter(w => !["missing_values", "duplicates_removed", "sampled", "missing_target"].includes(w.code));
    const info = (r.warnings || []).filter(w => ["duplicates_removed", "sampled", "missing_target"].includes(w.code));
    return `<div class="callout ${v.level === "ok" ? "ok" : "warn"}">${icon(v.level === "ok" ? "circle-check" : "triangle-alert", 20)}<div><b>${esc(v.title)}</b><br><span class="sub">${esc(v.text)}</span></div></div>
    <p class="sub mt pa-meta"><b>${esc(r.model)}</b> · ${C.taskLabel(r.task)} · target <code>${esc(r.target)}</code> · trained on ${fmt(r.n_train)} rows, tested on ${fmt(r.n_test)} unseen rows · ${Math.round(r.test_size * 100)}% split · random state ${esc(r.seed)} · ${r.features.length} features${dn ? ` · ${esc(dn)}` : ""}</p>
    <div class="grid g4 mt">${keys.map(k => kpi(k, C.fmtMetric(k, m[k]), k === "R²" ? "1 = perfect, 0 = same as guessing the mean" : "", "zap")).join("")}${base}</div>
    ${warns.length ? `<div class="mt">${callout("warn", `<b>Read with care</b><ul class="pa-ul">${warns.map(w => `<li>${esc(w.message)}</li>`).join("")}</ul>`)}</div>` : ""}
    ${r.task === "regression" ? `<div class="grid g2 mt"><div class="card"><div class="card-h"><h3>Actual vs predicted</h3><small>test rows</small></div><div id="pa-avp" class="ch" role="img" aria-label="Scatter of actual versus predicted values"></div></div>
      <div class="card"><div class="card-h"><h3>Residuals</h3><small>actual − predicted</small></div><div id="pa-resid" class="ch" role="img" aria-label="Histogram of prediction errors"></div></div></div>`
      : `<div class="grid g2 mt"><div class="card"><div class="card-h"><h3>Confusion matrix</h3><small>% of each actual class</small></div><div id="pa-cm" class="ch" role="img" aria-label="Confusion matrix heatmap"></div></div>
      <div class="card"><div class="card-h"><h3>Per-class results</h3><small>test set</small></div>${table({ columns: ["Class", "Precision", "Recall", "F1", "Rows"], rows: r.per_class.map(c => [c.label, +c.precision.toFixed(3), +c.recall.toFixed(3), +c.f1.toFixed(3), c.support]) })}</div></div>`}
    <div class="card mt"><div class="card-h"><h3>What does this model rely on?</h3><small>${esc(r.importance.method)}</small></div>
      <div class="grid g2"><div id="pa-imp" class="ch" role="img" aria-label="Feature importance chart"></div>
      <div>${r.importance.coefficients ? table({ columns: ["Input", "Coefficient"], rows: r.importance.coefficients.map(c => [c.term, +c.coefficient.toFixed(4)]), }, { maxH: 280 }) : ""}
      <p class="sub mt">${icon("info", 13)} ${esc(r.importance.note)} ${r.importance.coefficients_note ? esc(r.importance.coefficients_note) : ""}</p></div></div></div>
    ${info.length ? `<ul class="pa-ul sub mt">${info.map(w => `<li>${esc(w.message)}</li>`).join("")}</ul>` : ""}
    <details class="card mt pa-det"><summary>How this was trained</summary><ul class="pa-ul">${r.pipeline.map(s => `<li>${esc(s)}</li>`).join("")}<li>Trained in ${r.train_seconds}s from ${r.encoded_inputs} model inputs. ${esc(r.notes[0])}</li></ul></details>`;
  }
  function axis(n) { return { type: "value", name: n, nameLocation: "middle", nameGap: 36, scale: true, nameTextStyle: { color: css("--mut") }, axisLabel: { color: css("--mut") }, splitLine: { lineStyle: { color: css("--line") } } }; }
  function evalAfter(b, r) {
    const P = pal(), imp = r.importance.items.slice(0, 12);
    mount($("#pa-imp", b), { grid: { left: 8, right: 24, top: 8, bottom: 8, containLabel: true }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, formatter: (a) => `${esc(a[0].name)}: <b>${a[0].value}%</b> of model reliance` },
      xAxis: { type: "value", axisLabel: { formatter: "{value}%", color: css("--mut") }, splitLine: { lineStyle: { color: css("--line") } } },
      yAxis: { type: "category", inverse: true, data: imp.map(i => i.feature), axisLabel: { color: css("--text2") } },
      series: [{ type: "bar", data: imp.map(i => +(i.importance * 100).toFixed(1)), itemStyle: { color: P[0], borderRadius: [0, 6, 6, 0] }, barMaxWidth: 22 }] });
    if (r.task === "regression") {
      const pts = r.charts.actual_vs_pred, lo = Math.min(...pts.map(a => Math.min(a[0], a[1]))), hi = Math.max(...pts.map(a => Math.max(a[0], a[1])));
      mount($("#pa-avp", b), { grid: { left: 12, right: 18, top: 20, bottom: 8, containLabel: true }, tooltip: { trigger: "item", formatter: (p) => p.seriesType === "scatter" ? `Actual <b>${fmt(p.value[0])}</b><br>Predicted <b>${fmt(p.value[1])}</b>` : "" }, xAxis: axis("Actual"), yAxis: axis("Predicted"),
        series: [{ type: "line", data: [[lo, lo], [hi, hi]], symbol: "none", lineStyle: { type: "dashed", color: css("--mut") }, silent: true }, { type: "scatter", data: pts, symbolSize: 7, itemStyle: { color: P[0], opacity: .6 } }] });
      const bars = C.residualBars(r.charts.residuals);
      mount($("#pa-resid", b), { grid: { left: 12, right: 18, top: 20, bottom: 8, containLabel: true }, tooltip: { trigger: "axis", formatter: (a) => `Error near <b>${fmt(a[0].value[0])}</b><br>${a[0].value[1]} rows` },
        xAxis: axis("Error (actual − predicted)"), yAxis: { ...axis("Rows"), scale: false },
        series: [{ type: "bar", data: bars.map(x => [x.x, x.count]), itemStyle: { color: P[1] || P[0], borderRadius: [4, 4, 0, 0] }, barCategoryGap: "8%" }] });
    } else {
      const c = r.charts.confusion, pct = C.confusionPct(c.matrix), data = [];
      c.matrix.forEach((row, y) => row.forEach((v, x) => data.push([x, y, v, pct[y][x]])));
      mount($("#pa-cm", b), { grid: { left: 8, right: 14, top: 10, bottom: 30, containLabel: true }, tooltip: { formatter: p => `Actual <b>${esc(c.labels[p.value[1]])}</b> → predicted <b>${esc(c.labels[p.value[0]])}</b><br>${p.value[2]} rows (${p.value[3]}% of actual)` },
        xAxis: { type: "category", data: c.labels, name: "Predicted", nameLocation: "middle", nameGap: 28, axisLabel: { color: css("--text2") }, nameTextStyle: { color: css("--mut") } },
        yAxis: { type: "category", data: c.labels, inverse: true, name: "Actual", axisLabel: { color: css("--text2") }, nameTextStyle: { color: css("--mut") } },
        visualMap: { show: false, min: 0, max: 100, dimension: 3, inRange: { color: [css("--surface2"), P[0]] } },
        series: [{ type: "heatmap", data, label: { show: true, color: css("--text"), fontWeight: 700, formatter: (p) => p.value[2] }, itemStyle: { borderColor: css("--surface"), borderWidth: 3, borderRadius: 6 } }] });
    }
  }

  function cmpHtml(c) {
    const rows = C.comparisonRows(c), reg = c.task === "regression";
    const cols = reg ? ["R²", "RMSE", "MAE"] : ["Accuracy", "F1 (macro)", "F1 (weighted)"];
    return `${c.best ? callout("ok", `<b>Best on the test set: ${esc(c.best.model)}</b> — ${esc(c.metric_label)} ${esc(C.fmtMetric(c.metric_label, c.best.score))}<br><span class="sub">${esc(c.best.statement)}</span>`, "circle-check") : callout("warn", "No model could be trained with this configuration.")}
    ${c.note ? `<div class="mt">${callout("info", esc(c.note))}</div>` : ""}
    <p class="sub mt pa-meta">Same split for every model: ${fmt(c.n_train)} training rows · ${fmt(c.n_test)} test rows · random state ${esc(c.seed)}. Ranking uses <b>test-set</b> ${esc(c.metric_label)} only.</p>
    <div class="card mt"><div class="tw"><table class="t pa-cmp"><caption class="sr">Model comparison</caption><thead><tr><th>Rank</th><th>Model</th><th>Status</th>${cols.map(k => `<th class="n">${esc(k)} (test)</th>`).join("")}<th class="n">${reg ? "R²" : "Accuracy"} (train)</th><th class="n">Time</th><th></th></tr></thead><tbody>
    ${rows.map((r, i) => r.status !== "trained" ? `<tr><td>—</td><td>${esc(r.model)}</td><td>${badge("failed", "bad")}</td><td colspan="${cols.length + 3}" class="sub">${esc(r.error)}</td></tr>`
      : `<tr class="${c.best && r.model_id === c.best.model_id ? "pa-best" : ""}"><td>${r.rank ?? "—"}</td><td><b>${esc(r.model)}</b>${r.warnings.length ? ` <span class="pa-flag" title="${esc(r.warnings.map(w => w.message).join(" "))}">${icon("triangle-alert", 13)}</span>` : ""}</td><td>${badge("trained", "ok")}</td>${cols.map(k => `<td class="n">${C.fmtMetric(k, r.metrics[k])}</td>`).join("")}<td class="n">${C.fmtMetric(reg ? "R²" : "Accuracy", r.train_score)}</td><td class="n">${r.train_seconds}s</td><td><button type="button" class="btn sm" data-use="${esc(r.model_id)}">Use</button></td></tr>`).join("")}</tbody></table></div></div>
    <div class="card mt"><div class="card-h"><h3>${esc(c.metric_label)} by model</h3><small>test set · ${c.higher_is_better ? "higher" : "lower"} is better</small></div><div id="pa-cmpchart" class="ch" role="img" aria-label="Bar chart comparing models on the test set"></div></div>
    <p class="sub mt">${esc(c.notes[0])}</p>`;
  }
  function cmpAfter(b, c) {
    const ok = c.results.filter(r => r.status === "trained" && r.score !== null), P = pal();
    mount($("#pa-cmpchart", b), { grid: { left: 8, right: 24, top: 16, bottom: 8, containLabel: true }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      xAxis: { type: "category", data: ok.map(r => r.model), axisLabel: { color: css("--text2"), interval: 0 } }, yAxis: { type: "value", axisLabel: { color: css("--mut") }, splitLine: { lineStyle: { color: css("--line") } } },
      series: [{ type: "bar", data: ok.map(r => ({ value: +(+r.score).toFixed(4), itemStyle: { color: c.best && r.model_id === c.best.model_id ? P[0] : css("--surface3"), borderRadius: [6, 6, 0, 0] } })), barMaxWidth: 64, label: { show: true, position: "top", color: css("--text2") } }] });
    $$("[data-use]", b).forEach(btn => btn.onclick = async () => { st.active = btn.dataset.use; st.form = {}; st.tab = 2; paintResults(); });
  }

  // ---------------------------------------------------------------- predict
  const activeInfo = async () => {
    if (!st.active) return null;
    if (!st.schemas[st.active]) { const i = await api(`/predictive/models/${st.active}`); st.schemas[st.active] = i.schema; }
    return st.models.find(m => m.model_id === st.active) || null;
  };
  function predictHtml() {
    if (!st.models.length) return emptyTab("Train a model first, then enter new values here to get a prediction.");
    return `<div class="card"><div class="stack"><div class="field"><label for="pa-active">Model to use</label><select id="pa-active">${st.models.map(m => `<option value="${esc(m.model_id)}" ${m.model_id === st.active ? "selected" : ""}>${esc(m.model)} → ${esc(m.target)} · ${esc(m.task === "regression" ? "R² " + C.fmtMetric("R²", m.metrics["R²"]) : "acc " + C.fmtMetric("Accuracy", m.metrics.Accuracy))}</option>`).join("")}</select></div>
      <form id="pa-pform" novalidate class="stack" aria-label="Prediction inputs"><div id="pa-fields" class="pa-fields"></div>
        <div class="row"><button type="submit" class="btn pri" id="pa-go">${icon("wand-sparkles", 16)}Predict</button><button type="button" class="btn" id="pa-fill">Fill typical values</button><button type="button" class="linkbtn" id="pa-clear">Clear</button><span class="sp"></span><button type="button" class="linkbtn" id="pa-del">${icon("trash-2", 13)} Remove this model</button></div></form>
      <div id="pa-out" aria-live="polite"></div></div></div>`;
  }
  async function predictAfter(b) {
    const sel = $("#pa-active", b); if (!sel) return;
    sel.onchange = () => { st.active = sel.value; st.form = {}; paintResults(); };
    let info; try { info = await activeInfo(); } catch (e) { $("#pa-fields", b).innerHTML = callout("warn", esc(e.message)); return; }
    const schema = st.schemas[st.active];
    $("#pa-fields", b).innerHTML = schema.map((f, i) => f.kind === "numeric"
      ? `<div class="field"><label for="pa-i${i}">${esc(f.name)}</label><input id="pa-i${i}" data-i="${i}" type="text" inputmode="decimal" autocomplete="off" placeholder="e.g. ${fmt(f.median)}" value="${esc(st.form[f.name] ?? "")}"><small class="sub">seen ${fmt(f.min)} – ${fmt(f.max)}${f.integer ? " · whole numbers" : ""}</small></div>`
      : `<div class="field"><label for="pa-i${i}">${esc(f.name)}</label><select id="pa-i${i}" data-i="${i}"><option value="">(leave blank)</option>${f.categories.map(c => `<option ${st.form[f.name] === c ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></div>`).join("");
    const read = () => { $$("[data-i]", b).forEach(inp => { st.form[schema[+inp.dataset.i].name] = inp.value; }); };
    $$("[data-i]", b).forEach(inp => inp.oninput = inp.onchange = read);
    $("#pa-fill", b).onclick = () => { $$("[data-i]", b).forEach(inp => { const f = schema[+inp.dataset.i]; inp.value = f.kind === "numeric" ? String(+f.median.toFixed(4)) : (f.default ?? ""); }); read(); };
    $("#pa-clear", b).onclick = () => { $$("[data-i]", b).forEach(inp => inp.value = ""); read(); $("#pa-out", b).innerHTML = ""; };
    $("#pa-del", b).onclick = async () => { await api(`/predictive/models/${st.active}`, { method: "DELETE" }); delete st.schemas[st.active]; if (st.result && st.result.model_id === st.active) st.result = null; await refreshModels(); st.active = st.models[0]?.model_id || null; paintResults(); toast("Model removed", "ok"); };
    $("#pa-pform", b).onsubmit = (e) => { e.preventDefault(); runPredict(b, schema, info); };
  }
  async function runPredict(b, schema, info) {
    const out = $("#pa-out", b), parsed = C.parseInputs(schema, st.form);
    if (parsed.errors.length) { out.innerHTML = callout("warn", `<ul class="pa-ul">${parsed.errors.map(x => `<li>${esc(x)}</li>`).join("")}</ul>`); return; }
    await busy($("#pa-go", b), async () => {
      let r; try { r = await api("/predictive/predict", { method: "POST", body: { model_id: st.active, values: parsed.values } }); }
      catch (e) { out.innerHTML = callout("warn", esc(e.message)); if (e.status === 404) { await refreshModels(); } return; }
      const warn = r.warnings.length ? `<ul class="pa-ul sub mt">${r.warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : "";
      out.innerHTML = r.task === "regression"
        ? `<div class="pa-pred"><div class="eyebrow">Predicted ${esc(r.target)}</div><div class="pa-big">${esc(fmt(r.prediction))}</div><p class="sub">From ${esc(r.model)}. Typical error on unseen data: ±${esc(C.fmtMetric("MAE", info?.metrics?.MAE))} (MAE).</p></div>${warn}`
        : `<div class="pa-pred"><div class="eyebrow">Predicted ${esc(r.target)}</div><div class="pa-big">${esc(r.prediction)}</div>
           <div class="pa-probs">${r.probabilities.slice(0, 6).map(p => `<div class="pa-prob"><span>${esc(p.label)}</span><div class="mbar"><i style="width:${(p.probability * 100).toFixed(1)}%"></i></div><b>${(p.probability * 100).toFixed(1)}%</b></div>`).join("")}</div>
           <p class="sub">${esc(r.probability_note)}</p></div>${warn}`;
    }).catch(() => {});
  }

  // ---------------------------------------------------------------- init
  if (!cfg.features.length) cfg.features = C.defaultFeatures(ov.columns, cfg.target);
  cfg.features = cfg.features.filter(f => colByName[f] && colByName[f].usable_as_feature && f !== cfg.target);
  paintFeats();
  if (cfg.task) { paintDetect(); paintTask(); paintModel(); validateNow(); detect(false); } else detect(true);
  paintResults();
  if (st.active && !st.models.find(m => m.model_id === st.active)) st.active = st.models[0]?.model_id || null;
}
