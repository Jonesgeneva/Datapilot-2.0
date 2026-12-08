import { api, url } from "../api.js";
import { S } from "../store.js";
import { md, $, $$, esc, icon, fmt, kpi, ring, table, pageHead, callout, tabs, busy, toast } from "../ui.js";

export async function render(el, alive) {
  const p = S.profile;
  if (!S.analyst) {
    el.innerHTML = `<div class="skel" style="height:220px"></div>`;
    S.analyst = await api("/analyst", { method: "POST" }); window.dispatchEvent(new Event("dp:soft"));
    if (!alive()) return;
  }
  draw(el);
}
function draw(el) {
  const r = S.analyst, h = r.health, risk = r.risks.risk_level;
  const col = h.health_score >= 85 ? "var(--ok)" : h.health_score >= 65 ? "var(--accent)" : h.health_score >= 45 ? "var(--warn)" : "var(--bad)";
  const rc = /low/i.test(risk) ? "ok" : /moderate|medium/i.test(risk) ? "warn" : "bad";
  el.innerHTML = pageHead("Intelligence", "AI Data Analyst", `A deterministic expert system synthesises profiling, preprocessing and EDA evidence into findings, risks and testable hypotheses. No data leaves your machine.`,
    `<div class="row"><button class="btn" id="regen">${icon("rotate-ccw", 15)}Regenerate</button><a class="btn pri" href="${url("/analyst/report.md")}">${icon("download", 16)}Download report (.md)</a></div>`) + `
  ${r.used_eda ? "" : `<div style="margin-bottom:16px">${callout("info", `<b>Tip:</b> run <a href="#/insights">Insights</a> first and this report gains skewness, outlier and correlation findings.`)}</div>`}
  <div class="grid" style="grid-template-columns:minmax(0,300px) minmax(0,1fr)">
    <div class="card" style="text-align:center"><div class="lbl" style="margin-bottom:14px">DATASET HEALTH</div><div class="row" style="justify-content:center">${ring(h.health_score, { size: 190, stroke: 15, color: col, label: h.health_score, sub: "out of 100" })}</div>
      <div class="row" style="justify-content:center;margin-top:16px"><span class="badge acc">${esc(h.health_tier)}</span><span class="badge ${rc}">Risk: ${esc(risk)}</span></div></div>
    <div class="stack"><div class="grid g3">${kpi("Completeness", h.completeness_pct + "%", "", "circle-check")}${kpi("Observed rows", fmt(h.key_metrics.total_rows), "", "table-2")}${kpi("Quality issues", r.risks.flagged_issues.length, "flagged", "triangle-alert", r.risks.flagged_issues.length ? "down" : "up")}</div>
      <div class="card"><div class="card-h"><h3>Executive assessment</h3><small>${esc(r.dataset_name)}</small></div><ul class="finds">${h.narrative.map(x => `<li>${icon("sparkles", 16)}<span>${md(x)}</span></li>`).join("")}</ul></div></div></div>
  <div class="card mt2" id="tb"></div>`;
  $("#regen").onclick = () => busy($("#regen"), async () => { S.analyst = await api("/analyst", { method: "POST" }); draw(el); toast("Report regenerated", "ok"); });
  const list = (a, ic = "circle-check") => `<ul class="finds">${a.map(x => `<li>${icon(ic, 16)}<span>${md(x)}</span></li>`).join("") || '<li class="mut">Nothing to report.</li>'}</ul>`;
  tabs($("#tb"), [
    { label: "Distributions", icon: "bar-chart-3", render: () => list(r.distributions.findings) + (r.distributions.skewed_features?.length ? `<div class="mt">${table({ columns: Object.keys(r.distributions.skewed_features[0]), rows: r.distributions.skewed_features.map(o => Object.values(o)) })}</div>` : "") },
    { label: "Associations", icon: "git-compare", render: () => `<p class="sub" style="margin-bottom:12px">Correlation measures simultaneous variation; it does not establish causation.</p>` + list(r.correlations.findings) },
    { label: "Risks & fixes", icon: "shield-check", render: () => `<div class="grid g2"><div><div class="lbl" style="margin-bottom:10px">Identified issues (${r.risks.flagged_issues.length})</div>${list(r.risks.flagged_issues, "triangle-alert")}</div><div><div class="lbl" style="margin-bottom:10px">Recommended actions</div>${list(r.risks.recommendations, "zap")}</div></div>` },
    { label: "Hypotheses", icon: "brain-circuit", render: () => `<div class="grid g2">${r.hypotheses.map((x, i) => `<div class="hyp"><span class="n">HYPOTHESIS ${String(i + 1).padStart(2, "0")}</span><h4>${esc(x.hypothesis)}</h4><p><b>Why:</b> ${esc(x.rationale)}</p><p><b>Verify with:</b> <code>${esc(x.suggested_analysis)}</code></p></div>`).join("")}</div>` },
  ]);
}
