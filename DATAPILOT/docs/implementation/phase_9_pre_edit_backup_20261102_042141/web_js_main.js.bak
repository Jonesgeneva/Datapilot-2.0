import { api, url } from "./api.js";
import { S } from "./store.js";
import { $, $$, esc, icon, toast, fmt } from "./ui.js";
import { disposeAll } from "./charts.js";
import { setProfile, loadSample, resetAll } from "./actions.js";
import * as overview from "./views/overview.js";
import * as studio from "./views/studio.js";
import * as insights from "./views/insights.js";
import * as visualize from "./views/visualize.js";
import * as analyst from "./views/analyst.js";
import * as ask from "./views/ask.js";
import * as predict from "./views/predict.js";
import * as report from "./views/report.js";

const ROUTES = [
  { id: "overview", label: "Overview", icon: "layout-dashboard", group: "Workspace", mod: overview, free: true, done: () => !!S.profile },
  { id: "studio", label: "Data Studio", icon: "wand-sparkles", group: "Prepare", mod: studio, done: () => S.profile?.has_clean },
  { id: "insights", label: "Insights", icon: "activity", group: "Explore", mod: insights, done: () => !!S.eda || S.profile?.has_eda },
  { id: "visualize", label: "Visualize", icon: "bar-chart-3", group: "Explore", mod: visualize },
  { id: "analyst", label: "AI Analyst", icon: "bot", group: "Intelligence", mod: analyst, done: () => !!S.analyst || S.profile?.has_analyst },
  { id: "ask", label: "Ask Data", icon: "message-square", group: "Intelligence", mod: ask, done: () => S.history.length > 0 },
  { id: "predict", label: "Predictive Analytics", icon: "flask-conical", group: "Intelligence", mod: predict, done: () => !!S.pred },
  { id: "report", label: "Report", icon: "file-text", group: "Deliver", mod: report },
];
const cur = () => ROUTES.find(r => r.id === (location.hash.replace(/^#\//, "") || "overview")) || ROUTES[0];

function theme(t) {
  S.theme = t; document.documentElement.dataset.theme = t;
  try { localStorage.setItem("dp_theme", t); } catch {}
  renderTop(); render();
}
const toggleTheme = () => theme(document.documentElement.dataset.theme === "light" ? "dark" : "light");

function renderSide() {
  let last = "", html = "";
  ROUTES.forEach(r => {
    if (r.group !== last) { html += `<div class="nav-label">${r.group}</div>`; last = r.group; }
    const lock = !r.free && !S.profile;
    html += `<a href="#/${r.id}" class="${cur().id === r.id ? "on" : ""} ${lock ? "lock" : ""}" ${lock ? 'aria-disabled="true" tabindex="-1"' : ""}>${icon(r.icon, 18)}<span>${r.label}</span>${r.done ? `<span class="dot ${r.done() ? "done" : ""}" title="${r.done() ? "Completed" : ""}"></span>` : ""}</a>`;
  });
  const p = S.profile;
  $("#side").innerHTML = `<div class="brand"><div class="logo">${icon("sparkles", 20)}</div><div><b>DataPilot</b><small>2.0 · Analytics Studio</small></div></div>
    <nav class="nav">${html}</nav>
    <div class="side-foot">${p ? `<div class="ds-chip">${icon("database", 20)}<div><b title="${esc(p.name)}">${esc(p.name)}</b><small>${p.row_count.toLocaleString()} rows · ${p.col_count} cols</small></div></div>`
      : `<div class="ds-chip ds-empty">${icon("file-up", 18)}<span>No dataset loaded</span></div>`}</div>`;
  $$("#side a").forEach(a => a.addEventListener("click", () => $("#side").classList.remove("open")));
}
function renderTop() {
  const r = cur(), light = document.documentElement.dataset.theme === "light";
  $("#top").innerHTML = `<button class="btn ghost icon" id="menu" aria-label="Menu">${icon("panel-left", 20)}</button>
    <div class="crumb">DataPilot <span>/</span> <b>${r.label}</b></div><div class="sp"></div>
    ${S.profile ? `<span class="badge ${S.profile.chunked ? "warn" : "ok"}">${S.profile.chunked ? "Chunk-based" : "In-memory"}</span>` : ""}
    <button class="btn sm" id="open-pal">${icon("search", 15)}<span>Search</span> <span class="kbd">Ctrl K</span></button>
    <button class="btn ghost icon" id="theme" aria-label="Toggle theme" title="Toggle theme">${icon(light ? "moon" : "sun", 18)}</button>`;
  $("#menu").onclick = () => $("#side").classList.toggle("open");
  $("#theme").onclick = toggleTheme;
  $("#open-pal").onclick = openPal;
}
let token = 0;
async function render() {
  const r = cur(); const my = ++token;
  if (!r.free && !S.profile) { location.hash = "#/overview"; return; }
  window.dispatchEvent(new Event("dp:leave"));   // lets pages stop recordings / speech before they are replaced
  disposeAll(); renderSide(); renderTop();
  const el = $("#view"); el.style.animation = "none"; void el.offsetWidth; el.style.animation = "";
  el.innerHTML = "";
  try { await r.mod.render(el, () => my === token); }
  catch (e) { if (my === token) el.innerHTML = `<div class="card empty"><div class="big">${icon("triangle-alert", 28)}</div><h3>Something went wrong</h3><p>${esc(e.message)}</p></div>`; console.error(e); }
  window.scrollTo({ top: 0 });
}

/* ───────── command palette ───────── */
let sel = 0, items = [];
function actions() {
  const a = ROUTES.filter(r => r.free || S.profile).map(r => ({ t: `Go to ${r.label}`, i: r.icon, k: r.group, run: () => location.hash = `#/${r.id}` }));
  a.push({ t: "Toggle light / dark theme", i: "sun", k: "Action", run: toggleTheme });
  a.push({ t: "Load sample: retail orders (648 rows)", i: "database", k: "Sample", run: () => loadSample("sample_retail_orders.csv") });
  a.push({ t: "Load sample: sales (15 rows)", i: "database", k: "Sample", run: () => loadSample("sample_sales.csv") });
  if (S.profile) { a.push({ t: "Download current dataset (CSV)", i: "download", k: "Action", run: () => location.href = url("/dataset/download") }); a.push({ t: "Clear dataset & start over", i: "trash-2", k: "Action", run: resetAll }); }
  return a;
}
function drawPal() {
  const q = $("#pal-in").value.toLowerCase();
  items = actions().filter(x => x.t.toLowerCase().includes(q)); sel = Math.min(sel, Math.max(items.length - 1, 0));
  $("#pal-list").innerHTML = items.map((x, i) => `<li class="${i === sel ? "sel" : ""}" data-i="${i}">${icon(x.i, 17)}<span>${esc(x.t)}</span><small>${x.k}</small></li>`).join("") || `<li>No matches</li>`;
  $$("#pal-list li[data-i]").forEach(li => li.onclick = () => run(+li.dataset.i));
}
function run(i) { const x = items[i]; closePal(); x && x.run(); }
function openPal() { $("#pal").classList.add("on"); $("#pal-in").value = ""; sel = 0; drawPal(); $("#pal-in").focus(); }
function closePal() { $("#pal").classList.remove("on"); }
$("#pal-in").addEventListener("input", () => { sel = 0; drawPal(); });
$("#pal").addEventListener("mousedown", e => { if (e.target.id === "pal") closePal(); });
document.addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); $("#pal").classList.contains("on") ? closePal() : openPal(); return; }
  if (!$("#pal").classList.contains("on")) return;
  if (e.key === "Escape") closePal();
  else if (e.key === "ArrowDown") { e.preventDefault(); sel = (sel + 1) % items.length; drawPal(); }
  else if (e.key === "ArrowUp") { e.preventDefault(); sel = (sel - 1 + items.length) % items.length; drawPal(); }
  else if (e.key === "Enter") { e.preventDefault(); run(sel); }
});

window.addEventListener("hashchange", render);
window.addEventListener("dp:change", (e) => { renderSide(); renderTop(); if (e.detail === "data") render(); });
window.addEventListener("dp:soft", () => { renderSide(); renderTop(); });

(async function init() {
  S.theme = document.documentElement.dataset.theme;
  try { const d = await api("/dataset"); if (d.loaded) { S.profile = d.profile; S.history = d.history || []; } } catch (e) { toast("Cannot reach the DataPilot server: " + e.message, "bad"); }
  render();
})();
