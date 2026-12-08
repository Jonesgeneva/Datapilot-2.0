import { api } from "../api.js";
import { S } from "../store.js";
import { $, $$, esc, icon, pageHead, callout, debounce, toast, fmt } from "../ui.js";
import { mount, build } from "../charts.js";

const TYPES = [["histogram", "bar-chart-3", "Histogram"], ["box", "box", "Box plot"], ["bar", "align-start-vertical", "Bar chart"], ["scatter", "scatter-chart", "Scatter"], ["heatmap", "grid-3x3", "Heatmap"], ["compare", "git-compare", "Compare"], ["missing", "layers", "Missing"]];

export async function render(el) {
  const p = S.profile;
  if (p.chunked) { el.innerHTML = pageHead("Explore", "Visualize", "") + callout("warn", "Interactive charts need the dataset in memory. Re-upload with a higher memory threshold."); return; }
  const cd = p.columns_detail;
  const isId = (n) => /(^|_)id$/i.test(n);
  const numAll = cd.filter(c => c.kind === "numeric").map(c => c.name);
  const num = [...numAll.filter(n => !isId(n)), ...numAll.filter(isId)];   // ID-like columns sort last so defaults are meaningful
  const cat = cd.filter(c => c.kind !== "numeric" || c.unique <= 15).map(c => c.name);
  const all = cd.map(c => c.name);
  const st = S.viz || (S.viz = { type: "histogram", bins: 20, kde: true, method: "pearson", max_categories: 20, source: "auto" });
  el.innerHTML = pageHead("Explore", "Visualize", "Pick a chart and tune it — it redraws instantly. Hover for detail, scroll to zoom scatter plots.") + `
  <div class="split"><div class="stack sticky"><div class="card"><div class="lbl" style="margin-bottom:10px">Chart type</div><div class="types">${TYPES.map(([id, ic, l]) => `<button class="tt ${st.type === id ? "on" : ""}" data-t="${id}">${icon(ic, 18)}${l}</button>`).join("")}</div></div>
    <div class="card"><div class="lbl" style="margin-bottom:12px">Options</div><div class="stack" id="opts"></div></div></div>
  <div class="card"><div class="card-h"><h3 id="ct">—</h3><div class="sp"></div>${p.has_clean ? `<div class="seg" id="sseg">${[["auto", "Active"], ["raw", "Raw"], ["clean", "Cleaned"]].map(([v, l]) => `<button data-v="${v}" class="${st.source === v ? "on" : ""}">${l}</button>`).join("")}</div>` : ""}<button class="btn sm" id="png">${icon("image", 15)}PNG</button></div>
  <div id="chart" class="ch lg"></div><div class="stat-row" id="stats"></div><p class="sub mt" id="note"></p></div></div>`;

  const sel = (id, label, opts, val, none) => `<div class="field"><label>${label}</label><select id="${id}">${none ? `<option value="">None</option>` : ""}${opts.map(o => `<option ${o === val ? "selected" : ""}>${esc(o)}</option>`).join("")}</select></div>`;
  function opts() {
    const t = st.type, need = (n, msg) => n ? "" : callout("warn", msg);
    const pick = (k, list, i = 0) => (st[k] && list.includes(st[k])) ? st[k] : (st[k] = list[i] ?? list[0]);
    let h = "";
    if (t === "histogram") h = num.length ? sel("o-col", "Numerical feature", num, pick("col", num)) + `<div class="field"><label>Bins: <b id="bv">${st.bins}</b></label><input type="range" id="o-bins" min="5" max="60" step="1" value="${st.bins}"></div><label class="switch"><input type="checkbox" id="o-kde" ${st.kde ? "checked" : ""}><span class="tr"></span><span><b>Density curve (KDE)</b></span></label>` : need(0, "No numerical columns.");
    if (t === "box") h = num.length ? sel("o-col", "Numerical feature", num, pick("col", num)) + sel("o-group", "Group by (optional)", cat, st.group, true) : need(0, "No numerical columns.");
    if (t === "bar") h = sel("o-col", "Feature to count", cat.length ? cat : all, pick("col", cat.length ? cat : all)) + `<div class="field"><label>Max categories: <b id="mv">${st.max_categories}</b></label><input type="range" id="o-max" min="5" max="40" step="1" value="${st.max_categories}"></div>`;
    if (t === "scatter") h = num.length > 1 ? sel("o-x", "X axis", num, pick("x", num, 0)) + sel("o-y", "Y axis", num, pick("y", num, 1)) + sel("o-hue", "Colour by (optional)", cat, st.hue, true) : need(0, "Scatter plots need two numerical columns.");
    if (t === "heatmap") h = num.length > 1 ? sel("o-method", "Method", ["pearson", "spearman", "kendall"], st.method) : need(0, "Heatmaps need two numerical columns.");
    if (t === "compare") h = num.length > 1 ? sel("o-c1", "First feature", num, pick("c1", num, 0)) + sel("o-c2", "Second feature", num, pick("c2", num, 1)) : need(0, "Comparison needs two numerical columns.");
    if (t === "missing") h = `<p class="sub">Completeness of every column in the active dataset.</p>`;
    $("#opts").innerHTML = h;
    const g = (id) => $("#" + id);
    [["o-col", "col"], ["o-group", "group"], ["o-x", "x"], ["o-y", "y"], ["o-hue", "hue"], ["o-method", "method"], ["o-c1", "c1"], ["o-c2", "c2"]].forEach(([id, k]) => g(id) && (g(id).onchange = (e) => { st[k] = e.target.value || null; draw(); }));
    g("o-bins") && (g("o-bins").oninput = (e) => { st.bins = +e.target.value; $("#bv").textContent = st.bins; drawD(); });
    g("o-max") && (g("o-max").oninput = (e) => { st.max_categories = +e.target.value; $("#mv").textContent = st.max_categories; drawD(); });
    g("o-kde") && (g("o-kde").onchange = (e) => { st.kde = e.target.checked; draw(); });
  }
  let chart, last, seq = 0;
  async function draw() {
    const t = st.type, my = ++seq;
    const body = { type: t, col: st.col, bins: st.bins, kde: st.kde, group: st.group, x: st.x, y: st.y, hue: st.hue, method: st.method, max_categories: st.max_categories, c1: st.c1, c2: st.c2, source: st.source };
    if (!$("#chart")) return;
    try {
      const d = await api("/chart", { method: "POST", body });
      if (my !== seq || !$("#chart")) return;
      last = d; chart = mount($("#chart"), build(d));
      $("#ct").textContent = title(d); $("#note").innerHTML = `${icon("info", 14)} ${esc(d.note || "")}`;
      $("#stats").innerHTML = stats(d);
    } catch (e) { if (my !== seq) return; $("#chart").innerHTML = ""; $("#note").textContent = ""; $("#stats").innerHTML = ""; $("#ct").textContent = "Cannot draw this chart"; toast(e.message, "bad"); }
  }
  const drawD = debounce(draw, 160);
  $$(".tt").forEach(b => b.onclick = () => { st.type = b.dataset.t; $$(".tt").forEach(x => x.classList.toggle("on", x === b)); opts(); draw(); });
  $$("#sseg button").forEach(b => b.onclick = () => { st.source = b.dataset.v; $$("#sseg button").forEach(x => x.classList.toggle("on", x === b)); draw(); });
  $("#png").onclick = () => { if (!chart) return; const a = document.createElement("a"); a.href = chart.getDataURL({ pixelRatio: 2, backgroundColor: getComputedStyle(document.documentElement).getPropertyValue("--surface").trim() }); a.download = `datapilot_${st.type}.png`; a.click(); };
  opts(); draw();
}
const title = (d) => ({
  histogram: () => `Distribution of ${d.column}`, box: () => `${d.column}${d.group_by ? " by " + d.group_by : ""} — box plot`, bar: () => `Frequency of ${d.column}`,
  scatter: () => `${d.y} vs ${d.x}`, heatmap: () => `${d.method[0].toUpperCase() + d.method.slice(1)} correlation heatmap`, compare: () => `${d.c1} vs ${d.c2}`, missing: () => "Missing values by column" }[d.type])();
const st1 = (l, v) => `<div><small>${l}</small><b>${v}</b></div>`;
function stats(d) {
  if (d.type === "histogram") { const s = d.stats; return st1("n", fmt(s.n)) + st1("mean", fmt(s.mean)) + st1("median", fmt(s.median)) + st1("std", fmt(s.std)) + st1("min", fmt(s.min)) + st1("max", fmt(s.max)) + (s.skew != null ? st1("skew", fmt(s.skew)) : ""); }
  if (d.type === "scatter") return st1("points", fmt(d.n)) + (d.r != null ? st1("Pearson r", d.r.toFixed(3)) : "");
  if (d.type === "bar") return st1("rows", fmt(d.total)) + st1("unique", fmt(d.unique));
  if (d.type === "box") return d.groups.slice(0, 4).map(g => st1(esc(g.name) + " median", fmt(g.median))).join("");
  return "";
}
