import { api } from "./api.js";
import { S } from "./store.js";
import { toast, busy } from "./ui.js";

export const changed = (what = "data") => window.dispatchEvent(new CustomEvent("dp:change", { detail: what }));
export function setProfile(p, { reset = false } = {}) {
  S.profile = p;
  if (reset) { S.eda = S.analyst = S.pred = S.prepRes = null; S.history = []; S.thread = []; S.viz = null; }
  changed();
}
export async function loadFile(file, opts = {}) {
  if (!file) return;
  const fd = new FormData(); fd.append("file", file);
  if (opts.threshold) fd.append("threshold_mb", opts.threshold);
  if (opts.chunk) fd.append("chunk_size", opts.chunk);
  const p = await busy(null, () => api("/dataset/upload", { method: "POST", form: fd }));
  setProfile(p, { reset: true });
  toast(`${p.name} loaded — ${p.row_count.toLocaleString()} rows × ${p.col_count} columns`, "ok");
  location.hash = "#/overview";
}
export async function loadSample(name) {
  const p = await busy(null, () => api(`/dataset/sample/${encodeURIComponent(name)}`, { method: "POST" }));
  setProfile(p, { reset: true });
  toast(`Sample “${name}” loaded`, "ok");
  location.hash = "#/overview";
}
export async function resetAll() {
  await api("/dataset/reset", { method: "POST" });
  S.profile = null; S.eda = S.analyst = S.pred = S.prepRes = null; S.history = []; S.thread = [];
  changed(); location.hash = "#/overview";
}
export const needData = () => !S.profile;
export const inMemory = () => S.profile && !S.profile.chunked;
