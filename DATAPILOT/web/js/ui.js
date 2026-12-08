import { icon } from "./icons.js";
export { icon };
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/** escape + render `code` spans */
export const md = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>");
export function fmt(v, d) {
  if (v === null || v === undefined || v === "") return "—";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v !== "number") return String(v);
  if (Number.isInteger(v)) return v.toLocaleString();
  const a = Math.abs(v);
  const dp = d ?? (a >= 1000 ? 1 : a >= 10 ? 2 : a >= 0.01 ? 3 : 4);
  return v.toLocaleString(undefined, { maximumFractionDigits: dp });
}
export const pct = (v, d = 1) => v == null ? "—" : `${(+v).toFixed(d)}%`;
export const debounce = (f, ms = 250) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => f(...a), ms); }; };

export function toast(msg, type = "info") {
  const box = $("#toasts"); const el = document.createElement("div");
  el.className = `toast ${type}`; el.setAttribute("role", "status");
  el.innerHTML = `${icon(type === "bad" ? "triangle-alert" : type === "ok" ? "circle-check" : "info", 18)}<span>${esc(msg)}</span>`;
  box.append(el); setTimeout(() => el.remove(), type === "bad" ? 6500 : 3500);
}

export async function busy(btn, fn) {
  if (btn) { btn.classList.add("busy"); btn.disabled = true; }
  try { return await fn(); }
  catch (e) { console.error(e); toast(e.message || String(e), "bad"); throw e; }
  finally { if (btn) { btn.classList.remove("busy"); btn.disabled = false; } }
}

export const badge = (t, c = "") => `<span class="badge ${c}">${t}</span>`;
export const callout = (kind, html, ic) => `<div class="callout ${kind}">${icon(ic || (kind === "warn" ? "triangle-alert" : kind === "ok" ? "circle-check" : "info"), 18)}<div>${html}</div></div>`;
export const empty = (ic, title, text, actions = "") => `<div class="card empty"><div class="big">${icon(ic, 28)}</div><h3>${title}</h3><p>${text}</p>${actions}</div>`;

export function pageHead(eyebrow, title, sub, right = "") {
  return `<div class="page-h"><div><div class="eyebrow">${esc(eyebrow)}</div><h1>${title}</h1>${sub ? `<p>${sub}</p>` : ""}</div><div class="sp"></div>${right}</div>`;
}
export function kpi(label, value, sub = "", ic = "hash", cls = "") {
  return `<div class="card kpi tight"><div class="k-l">${icon(ic, 15)}${esc(label)}</div><div class="k-v">${value}</div>${sub ? `<div class="k-s ${cls}">${sub}</div>` : ""}</div>`;
}

/** Render {columns, rows} as a styled table. opts.bars: column names to draw inline data bars for. */
export function table(t, opts = {}) {
  if (!t || !t.columns.length) return `<p class="mut">No data.</p>`;
  const bars = new Set(opts.bars || []);
  const mx = {};
  t.columns.forEach((c, i) => { if (bars.has(c)) mx[i] = Math.max(...t.rows.map(r => Math.abs(+r[i]) || 0), 1e-12); });
  const numeric = t.columns.map((_, i) => t.rows.some(r => typeof r[i] === "number") && t.rows.every(r => r[i] === null || typeof r[i] === "number"));
  const head = t.columns.map((c, i) => `<th class="${numeric[i] ? "n" : ""} ${opts.sortable ? "sortable" : ""}" data-col="${esc(c)}">${esc(c)}${opts.sort === c ? (opts.desc ? " ↓" : " ↑") : ""}</th>`).join("");
  const body = t.rows.map(r => `<tr>${r.map((v, i) => {
    const isId = /(^|_|\s)id$/i.test(t.columns[i]);
    let inner = v === null || v === undefined ? `<span class="null">null</span>` : esc(typeof v === "number" ? (isId && Number.isInteger(v) ? String(v) : fmt(v)) : v);
    if (mx[i] !== undefined && typeof v === "number") inner = `<span class="db" style="--w:${Math.min(100, Math.abs(v) / mx[i] * 100)}%"><i></i><span>${inner}</span></span>`;
    return `<td class="${numeric[i] ? "n" : ""} ${i === 0 && opts.firstBold ? "first" : ""}" title="${esc(v)}">${inner}</td>`;
  }).join("")}</tr>`).join("");
  return `<div class="tw" style="${opts.maxH ? `max-height:${opts.maxH}px` : ""}"><table class="t"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

export function ring(value, { size = 150, stroke = 12, color = "var(--accent)", label = "", sub = "" } = {}) {
  const r = (size - stroke) / 2, c = 2 * Math.PI * r, v = Math.max(0, Math.min(100, value));
  return `<div class="ring" style="width:${size}px;height:${size}px"><svg width="${size}" height="${size}" style="transform:rotate(-90deg)"><circle cx="${size / 2}" cy="${size / 2}" r="${r}" fill="none" stroke="var(--surface3)" stroke-width="${stroke}"/><circle cx="${size / 2}" cy="${size / 2}" r="${r}" fill="none" stroke="${color}" stroke-width="${stroke}" stroke-linecap="round" stroke-dasharray="${c}" stroke-dashoffset="${c * (1 - v / 100)}" style="transition:stroke-dashoffset 1s cubic-bezier(.2,.8,.2,1)"/></svg><div class="rv"><b>${label || Math.round(v)}</b><small>${sub}</small></div></div>`;
}

export function tabs(el, defs, initial = 0) {
  el.innerHTML = `<div class="tabs" role="tablist">${defs.map((d, i) => `<button role="tab" data-i="${i}" class="${i === initial ? "on" : ""}">${d.icon ? icon(d.icon, 16) : ""}${d.label}</button>`).join("")}</div><div class="tab-body"></div>`;
  const body = $(".tab-body", el);
  const show = (i) => { $$(".tabs button", el).forEach(b => b.classList.toggle("on", +b.dataset.i === i)); body.innerHTML = defs[i].render(); defs[i].after?.(body); };
  $$(".tabs button", el).forEach(b => b.onclick = () => show(+b.dataset.i));
  show(initial);
}

export function sparkBars(vals, max) {
  const m = max ?? Math.max(...vals, 1);
  return `<div class="spark">${vals.map(v => `<i style="height:${Math.max(6, v / m * 100)}%"></i>`).join("")}</div>`;
}
export const kindIcon = { numeric: "hash", categorical: "type", datetime: "calendar", boolean: "toggle-left" };
export function download(name, text, type = "text/plain") {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
