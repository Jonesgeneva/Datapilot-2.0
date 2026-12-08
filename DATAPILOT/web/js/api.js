// Thin fetch wrapper: per-browser session id, JSON in/out, progress bar, readable errors.
let sid = "";
try { sid = localStorage.getItem("dp_sid") || ""; if (!sid) { sid = Math.random().toString(36).slice(2) + Date.now().toString(36); localStorage.setItem("dp_sid", sid); } }
catch { sid = "anon" + Math.random().toString(36).slice(2); }
export const SID = sid;

const bar = () => document.getElementById("bar");
let inflight = 0;
function tick(d) { inflight += d; const b = bar(); if (!b) return; if (inflight > 0) { b.style.opacity = 1; b.style.width = "70%"; } else { b.style.width = "100%"; setTimeout(() => { b.style.opacity = 0; b.style.width = "0"; }, 250); } }

export async function api(path, { method = "GET", body, form, quiet } = {}) {
  const opt = { method, headers: { "X-Session": SID } };
  if (form) opt.body = form;
  else if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  tick(1);
  try {
    const r = await fetch("/api" + path, opt);
    const ct = r.headers.get("content-type") || "";
    const data = ct.includes("json") ? await r.json() : await r.text();
    if (!r.ok) {
      let msg = data && data.detail ? data.detail : r.statusText;
      if (Array.isArray(msg)) msg = msg.map(m => m.msg).join("; ");
      const e = new Error(msg); e.status = r.status; throw e;
    }
    return data;
  } finally { tick(-1); }
}
export const url = (p) => `/api${p}${p.includes("?") ? "&" : "?"}sid=${encodeURIComponent(SID)}`;
