import { api } from "../api.js";
import { S } from "../store.js";
import { md, $, $$, esc, icon, fmt, pct, kpi, table, pageHead, callout, busy, toast, tabs } from "../ui.js";
import { mount, heat, simpleBar, css } from "../charts.js";

export async function render(el, alive) {
  const p = S.profile;
  if (p.chunked) { el.innerHTML = pageHead("Explore", "Insights", "") + callout("warn", "Statistical EDA needs the dataset in memory. Re-upload with a higher memory threshold."); return; }
  el.innerHTML = `<div class="skel" style="height:90px"></div><div class="grid g5 mt"><div class="skel" style="height:96px"></div><div class="skel" style="height:96px"></div><div class="skel" style="height:96px"></div><div class="skel" style="height:96px"></div><div class="skel" style="height:96px"></div></div>`;
  if (!S.eda) { S.eda = await api("/eda", { method: "POST", body: { method: S.edaMethod || "pearson", threshold: S.edaThr || 0.7 } }); S.analyst = null; window.dispatchEvent(new Event("dp:soft")); }
  if (!alive()) return;
  draw(el);
}

function draw(el) {
  const e = S.eda, sm = e.summary, thr = e.threshold;
  el.innerHTML = pageHead("Explore", "Insights", `Statistical profile of the <b>${e.source}</b> dataset — ${e.shape[0].toLocaleString()} rows × ${e.shape[1]} columns.`,
    `<div class="row"><div class="seg" id="mseg">${["pearson", "spearman", "kendall"].map(m => `<button data-m="${m}" class="${e.corr?.method === m ? "on" : ""}">${m[0].toUpperCase() + m.slice(1)}</button>`).join("")}</div>
     <div class="field" style="width:170px"><label>Strong |r| ≥ <b id="tv">${thr}</b></label><input type="range" id="thr" min="0.5" max="0.99" step="0.05" value="${thr}"></div>
     <button class="btn pri" id="rerun">${icon("rotate-ccw", 15)}Recompute</button></div>`) + `
  <div class="grid g5">
    ${kpi("Rows", sm.dataset_shape[0].toLocaleString(), "", "table-2")}${kpi("Columns", sm.dataset_shape[1], "", "columns-3")}
    ${kpi("Numerical", sm.numerical_count, "", "hash")}${kpi("Categorical", sm.categorical_count, "", "type")}
    ${kpi("Missing", pct(sm.overall_missing_pct, 2), `${sm.columns_with_missing_count} columns affected`, "circle-check", sm.overall_missing_pct ? "down" : "up")}</div>
  <div class="grid g2 mt"><div class="card"><div class="card-h"><h3>Key findings</h3></div><ul class="finds">${sm.key_findings.map(f => `<li>${icon("sparkles", 16)}<span>${md(f)}</span></li>`).join("")}</ul>
    ${sm.warnings.length ? `<div class="stack mt">${sm.warnings.map(w => callout("warn", md(w))).join("")}</div>` : ""}</div>
    <div class="card"><div class="card-h"><h3>Column classification</h3></div>${table({ columns: ["Type", "Count", "Columns"], rows: [["Numerical", e.col_types.numerical.length, e.col_types.numerical.join(", ") || "—"], ["Categorical", e.col_types.categorical.length, e.col_types.categorical.join(", ") || "—"], ["Datetime", e.col_types.datetime.length, e.col_types.datetime.join(", ") || "—"], ["Constant", e.col_types.constant.length, e.col_types.constant.join(", ") || "—"], ["High-cardinality", e.col_types.high_cardinality.length, e.col_types.high_cardinality.join(", ") || "—"]] }, { firstBold: true })}</div></div>
  <div class="card mt" id="tb"></div>`;
  $("#thr").oninput = (x) => $("#tv").textContent = x.target.value;
  let method = e.corr?.method || "pearson";
  $$("#mseg button").forEach(b => b.onclick = () => { method = b.dataset.m; $$("#mseg button").forEach(x => x.classList.toggle("on", x === b)); });
  $("#rerun").onclick = () => busy($("#rerun"), async () => {
    S.edaMethod = method; S.edaThr = +$("#thr").value;
    S.eda = await api("/eda", { method: "POST", body: { method, threshold: S.edaThr } }); S.analyst = null; draw(el); toast("EDA recomputed", "ok");
  });
  const catCols = Object.keys(e.top_values);
  tabs($("#tb"), [
    { label: "Statistics", icon: "table-2", render: () => e.desc.rows.length ? `<p class="sub" style="margin-bottom:12px">Computed on non-null observations. ${e.skewed.length ? `<b class="warn">Highly skewed:</b> ${e.skewed.map(c => `<code>${esc(c)}</code>`).join(" ")} — consider a log / Box-Cox transform.` : "All numeric columns have low-to-moderate skew."}</p>` + table(e.desc, { firstBold: true, bars: ["Std Dev"] }) : callout("info", "No numerical columns detected.") },
    { label: "Correlations", icon: "grid-3x3", render: () => !e.corr ? callout("info", "Need at least two numerical columns.") : `<div class="grid" style="grid-template-columns:minmax(0,1.5fr) minmax(0,1fr)"><div><div id="hm" class="ch lg"></div></div><div><div class="card-h"><h3>Strong pairs (|r| ≥ ${thr})</h3></div>${e.pairs.length ? e.pairs.map(pr => `<div class="pair"><div class="pn">${esc(pr.column_a)} <span class="mut">↔</span> ${esc(pr.column_b)}<small>${esc(pr.strength)}</small></div><div class="meter"><i style="width:${Math.abs(pr.correlation) * 100}%;background:${pr.correlation > 0 ? "var(--bad)" : "var(--info)"}"></i></div><b class="mono">${pr.correlation > 0 ? "+" : ""}${pr.correlation.toFixed(2)}</b></div>`).join("") + `<p class="sub mt">Strong pairs can signal multicollinearity. Correlation does not imply causation.</p>` : callout("ok", `No pair exceeds ${thr} — features look reasonably independent.`)}</div></div>`,
      after: () => e.corr && mount($("#hm"), heat(e.corr.labels, e.corr.matrix)) },
    { label: "Categories", icon: "type", render: () => catCols.length ? `<div class="grid" style="grid-template-columns:minmax(0,1fr) minmax(0,1.3fr)"><div>${table(e.cat, { firstBold: true })}</div><div><div class="field" style="max-width:260px"><label>Top values of</label><select id="cc">${catCols.map(c => `<option>${esc(c)}</option>`).join("")}</select></div><div id="cch" class="ch sm mt"></div></div></div>` : callout("info", "No categorical columns."),
      after: () => { if (!catCols.length) return; const d = () => { const v = e.top_values[$("#cc").value]; mount($("#cch"), simpleBar(v.map(x => x.value), v.map(x => x.pct), { name: "% of rows", fmtv: x => x + "%" })); }; $("#cc").onchange = d; d(); } },
    { label: "Outliers", icon: "target", render: () => e.outliers.rows.length ? `<p class="sub" style="margin-bottom:12px">IQR fences are a statistical flag — use domain knowledge before removing anything.</p>` + table(e.outliers, { firstBold: true, bars: ["Outlier Count"] }) : callout("info", "No numerical columns available.") },
    { label: "Missing values", icon: "layers", render: () => { const m = e.missing; return `<div class="grid g4" style="margin-bottom:16px">${kpi("Missing cells", m.total_missing_cells.toLocaleString(), "", "circle-check")}${kpi("Overall", pct(m.overall_missing_pct, 2), "", "activity")}${kpi("Complete rows", m.complete_rows.toLocaleString(), "", "check")}${kpi("Rows with gaps", m.rows_with_any_missing.toLocaleString(), "", "triangle-alert")}</div>` + (e.missing_table ? table({ columns: e.missing_table.columns, rows: e.missing_table.rows.filter(r => r[1] > 0) }, { firstBold: true, bars: ["Missing Count"] }) : "") + (m.total_missing_cells === 0 ? callout("ok", "No missing values — the dataset is complete.") : ""); } },
    { label: "Export", icon: "download", render: () => `<div class="row"><button class="btn" id="e1">${icon("download", 16)}Descriptive statistics (CSV)</button>${e.corr ? `<button class="btn" id="e2">${icon("download", 16)}Correlation matrix (CSV)</button>` : ""}</div>`,
      after: () => { const csv = (t) => [t.columns, ...t.rows].map(r => r.map(v => `"${String(v ?? "").replace(/"/g, '""')}"`).join(",")).join("\n");
        import("../ui.js").then(({ download }) => { $("#e1").onclick = () => download("eda_descriptive_statistics.csv", csv(e.desc), "text/csv"); if (e.corr) $("#e2").onclick = () => download("eda_correlation_matrix.csv", csv({ columns: ["", ...e.corr.labels], rows: e.corr.matrix.map((r, i) => [e.corr.labels[i], ...r]) }), "text/csv"); }); } },
  ]);
}
