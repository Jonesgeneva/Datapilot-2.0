// Phase 8 — pure logic for the Predictive Analytics page (no DOM, no network). Tested from Node:
//   node --test tests/js/predictive_core.test.mjs
// The server (server/predictive.py) is always the authority; these helpers only give instant feedback and format results.

export const TEST_SIZE_RANGE = [0.1, 0.5];
export const MAX_SEED = 2147483647;
const PCT = /^(Accuracy|Balanced accuracy|Precision|Recall|F1)/;

export const taskLabel = (t) => t === "regression" ? "Regression" : t === "classification" ? "Classification" : "—";

/** Format a metric for display. null/NaN means the metric is undefined and is shown as such, never as 0. */
export function fmtMetric(name, v) {
  if (v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v))) return "undefined";
  if (typeof v !== "number") return String(v);
  if (PCT.test(name)) return `${(v * 100).toFixed(1)}%`;
  if (name === "R²") return v.toFixed(3);
  const a = Math.abs(v);
  if (a >= 1000) return v.toLocaleString("en-US", { maximumFractionDigits: 1 });
  if (a >= 10) return v.toFixed(2);
  if (a === 0) return "0";
  return String(+v.toPrecision(4));
}

/** KPI order for the evaluation header. */
export function kpiKeys(task, metrics) {
  const order = task === "regression" ? ["R²", "RMSE", "MAE", "MSE"] : ["Accuracy", "F1 (macro)", "Precision (macro)", "Recall (macro)", "Balanced accuracy", "F1 (weighted)"];
  return order.filter(k => k in metrics);
}

/** Features pre-selected for a target: every column the server says is usable, except the target itself. */
export function defaultFeatures(columns, target) {
  return columns.filter(c => c.name !== target && c.usable_as_feature).map(c => c.name);
}

export function paramSpecs(catalog, model, task) {
  return ((catalog && catalog.params && catalog.params[model]) || []).filter(p => !p.only || p.only === task);
}
export const defaultParams = (specs) => Object.fromEntries(specs.map(s => [s.name, s.default]));

/** Parse one hyper-parameter input. Returns {ok, value} or {ok:false, error}. */
export function coerceParam(spec, raw) {
  if (spec.type === "bool") return { ok: true, value: raw === true || raw === "true" };
  if (raw === "" || raw === null || raw === undefined) return { ok: false, error: `${spec.label} is required.` };
  const n = typeof raw === "number" ? raw : Number(String(raw).trim());
  if (!Number.isFinite(n)) return { ok: false, error: `${spec.label} must be a number.` };
  if (spec.type === "int" && !Number.isInteger(n)) return { ok: false, error: `${spec.label} must be a whole number.` };
  if (n < spec.min || n > spec.max) return { ok: false, error: `${spec.label} must be between ${spec.min} and ${spec.max}.` };
  return { ok: true, value: n };
}

/** Client-side pre-flight for a training request. Returns a list of human-readable problems (empty = OK to send). */
export function validateConfig(cfg, overview) {
  const out = [];
  const cols = (overview && overview.columns) || [];
  const byName = Object.fromEntries(cols.map(c => [c.name, c]));
  if (!cfg.target) out.push("Choose a target column.");
  else if (!byName[cfg.target]) out.push(`Target '${cfg.target}' is not in the dataset.`);
  if (cfg.task !== "regression" && cfg.task !== "classification") out.push("Confirm the task: regression or classification.");
  else if (byName[cfg.target] && !byName[cfg.target].target_support[cfg.task]) out.push(`'${cfg.target}' cannot be used for ${cfg.task}.`);
  const feats = cfg.features || [];
  if (!feats.length) out.push("Select at least one feature.");
  if (new Set(feats).size !== feats.length) out.push("A feature is selected more than once.");
  if (feats.includes(cfg.target)) out.push("The target cannot also be a feature.");
  for (const f of feats) {
    if (!byName[f]) out.push(`Feature '${f}' is not in the dataset.`);
    else if (!byName[f].usable_as_feature) out.push(`Feature '${f}' cannot be used: ${byName[f].reason}.`);
  }
  const lim = (overview && overview.limits) || {};
  if (lim.max_features && feats.length > lim.max_features) out.push(`At most ${lim.max_features} features can be used.`);
  const ts = Number(cfg.test_size);
  if (!Number.isFinite(ts) || ts < TEST_SIZE_RANGE[0] || ts > TEST_SIZE_RANGE[1]) out.push(`Test split must be between ${TEST_SIZE_RANGE[0] * 100}% and ${TEST_SIZE_RANGE[1] * 100}%.`);
  const sd = Number(cfg.seed);
  if (cfg.seed === "" || !Number.isInteger(sd) || sd < 0 || sd > MAX_SEED) out.push("Random state must be a whole number from 0 to 2147483647.");
  return out;
}

/**
 * Turn the raw prediction-form strings into the payload for /api/predictive/predict.
 * Blank fields are omitted (the model imputes them and the server says so). Returns {values, errors, filled}.
 */
export function parseInputs(schema, raw) {
  const values = {}, errors = [];
  for (const f of schema) {
    const r = raw[f.name];
    if (r === undefined || r === null || String(r).trim() === "") continue;
    if (f.kind === "numeric") {
      const s = String(r).trim();
      const n = Number(s);
      if (!/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(s) || !Number.isFinite(n)) errors.push(`${f.name}: enter a number (got "${s}").`);
      else values[f.name] = n;
    } else {
      const s = String(r).trim();
      values[f.name] = s;
    }
  }
  const filled = Object.keys(values).length;
  if (!errors.length && !filled) errors.push("Enter a value for at least one feature.");
  return { values, errors, filled };
}

/** Plain-language reading of a training result. Deliberately cautious: it never calls a model 'accurate' on its own. */
export function verdict(res) {
  const m = res.metrics || {};
  const leak = (res.warnings || []).some(w => w.code === "possible_leakage");
  let level, title, text;
  if (res.task === "regression") {
    const r2 = m["R²"], base = res.baseline && res.baseline.RMSE;
    if (r2 === null || r2 === undefined) { level = "warn"; title = "R² is undefined for this test split"; text = "The test target has no variance, so use RMSE/MAE instead."; }
    else if (r2 < 0) { level = "warn"; title = "Worse than predicting the average"; text = "On unseen rows this model does worse than always guessing the training mean."; }
    else if (r2 < 0.3) { level = "warn"; title = "Weak signal"; text = `The model explains ${(r2 * 100).toFixed(0)}% of the variation in the held-out rows.`; }
    else { level = "ok"; title = r2 >= 0.7 ? "Strong fit on this test split" : "Moderate fit on this test split"; text = `It explains ${(r2 * 100).toFixed(0)}% of the variation in held-out rows` + (base ? `; RMSE ${fmtMetric("RMSE", m.RMSE)} vs ${fmtMetric("RMSE", base)} for guessing the mean.` : "."); }
  } else {
    const acc = m.Accuracy, base = res.baseline && res.baseline.Accuracy;
    if (base !== undefined && acc <= base + 0.02) { level = "warn"; title = "No better than the naive baseline"; text = `Accuracy ${fmtMetric("Accuracy", acc)} vs ${fmtMetric("Accuracy", base)} for always predicting the most common class. Do not rely on this model.`; }
    else { level = "ok"; title = acc - base >= 0.1 ? "Clearly beats the naive baseline" : "Modestly beats the naive baseline"; text = `Accuracy ${fmtMetric("Accuracy", acc)} vs ${fmtMetric("Accuracy", base)} baseline; macro F1 ${fmtMetric("F1 (macro)", m["F1 (macro)"])}.`; }
  }
  if (leak) { level = "warn"; text += " A possible target-leakage feature was selected, so these results may be optimistic."; }
  return { level, title, text };
}

/** Row-normalised confusion matrix (percent of each actual class), safe for empty rows. */
export function confusionPct(matrix) {
  return matrix.map(row => { const s = row.reduce((a, b) => a + b, 0); return row.map(v => s ? Math.round(v / s * 100) : 0); });
}

/** Residual histogram payload -> bar labels/counts. */
export function residualBars(h) {
  const out = [];
  for (let i = 0; i < h.counts.length; i++) out.push({ x: (h.edges[i] + h.edges[i + 1]) / 2, count: h.counts[i] });
  return out;
}

/** Table rows for the comparison view, best first; failed models last. */
export function comparisonRows(cmp) {
  const ok = cmp.results.filter(r => r.status === "trained").sort((a, b) => (a.rank ?? 99) - (b.rank ?? 99));
  return [...ok, ...cmp.results.filter(r => r.status !== "trained")];
}

/** Models for the task, in the catalog's order. */
export const modelsFor = (catalog, task) => Object.entries((catalog && catalog.models && catalog.models[task]) || {});

/** Which metrics are offered for choosing the comparison winner. */
export const compareMetrics = (catalog, task) => Object.entries((catalog && catalog.metrics && catalog.metrics[task]) || {}).map(([k, v]) => ({ key: k, label: v.label, higher: v.higher_is_better }));

/** Short, safe text for how much data was used. */
export function dataNote(d) {
  const bits = [];
  if (d.dropped_missing_target) bits.push(`${d.dropped_missing_target.toLocaleString()} rows without a target value left out`);
  if (d.dropped_duplicates) bits.push(`${d.dropped_duplicates.toLocaleString()} duplicate rows removed from the training copy`);
  if (d.sampled_from) bits.push(`sampled from ${d.sampled_from.toLocaleString()} rows`);
  return bits.join(" · ");
}
