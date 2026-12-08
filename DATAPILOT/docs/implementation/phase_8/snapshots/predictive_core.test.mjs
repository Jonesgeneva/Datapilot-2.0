// Phase 8 — unit tests for web/js/predictive-core.js  (run: node --test tests/js/predictive_core.test.mjs)
import test from "node:test";
import assert from "node:assert/strict";
import * as C from "../../web/js/predictive-core.js";

const columns = [
  { name: "id", kind: "numeric", usable_as_feature: false, reason: "looks like a row identifier", target_support: { regression: false, classification: false } },
  { name: "when", kind: "datetime", usable_as_feature: false, reason: "date/time column", target_support: { regression: false, classification: false } },
  { name: "x1", kind: "numeric", usable_as_feature: true, reason: null, target_support: { regression: true, classification: false } },
  { name: "x2", kind: "numeric", usable_as_feature: true, reason: null, target_support: { regression: true, classification: false } },
  { name: "grp", kind: "categorical", usable_as_feature: true, reason: null, target_support: { regression: false, classification: true } },
  { name: "y", kind: "numeric", usable_as_feature: true, reason: null, target_support: { regression: true, classification: false } },
];
const overview = { columns, limits: { max_features: 3 } };
const catalog = {
  models: { regression: { linear: "Linear Regression", random_forest: "Random Forest Regressor" }, classification: { logistic: "Logistic Regression" } },
  params: { random_forest: [{ name: "n_estimators", type: "int", min: 10, max: 300, default: 100, label: "Trees" }, { name: "balanced", type: "bool", default: false, label: "Balance", only: "classification" }] },
  metrics: { regression: { rmse: { label: "RMSE", higher_is_better: false } } },
};

test("fmtMetric formats percentages, R², magnitudes and undefined", () => {
  assert.equal(C.fmtMetric("Accuracy", 0.9456), "94.6%");
  assert.equal(C.fmtMetric("F1 (macro)", 0.5), "50.0%");
  assert.equal(C.fmtMetric("R²", 0.91234), "0.912");
  assert.equal(C.fmtMetric("RMSE", 1234.56), "1,234.6");
  assert.equal(C.fmtMetric("RMSE", 35.0421), "35.04");
  assert.equal(C.fmtMetric("MAE", 0.012345), "0.01235");
  assert.equal(C.fmtMetric("R²", null), "undefined");
  assert.equal(C.fmtMetric("RMSE", NaN), "undefined");
  assert.equal(C.fmtMetric("MSE", 0), "0");
});

test("kpiKeys only returns metrics that exist, in display order", () => {
  assert.deepEqual(C.kpiKeys("regression", { MAE: 1, "R²": 0.5, RMSE: 2 }), ["R²", "RMSE", "MAE"]);
  assert.deepEqual(C.kpiKeys("classification", { Accuracy: 1, "F1 (macro)": 1, "Recall (rose)": 1 }), ["Accuracy", "F1 (macro)"]);
});

test("defaultFeatures excludes the target and unusable columns", () => {
  assert.deepEqual(C.defaultFeatures(columns, "y"), ["x1", "x2", "grp"]);
  assert.ok(!C.defaultFeatures(columns, "x1").includes("x1"));
  assert.ok(!C.defaultFeatures(columns, "y").includes("id") && !C.defaultFeatures(columns, "y").includes("when"));
});

test("paramSpecs filters by task and defaults are taken from the spec", () => {
  assert.deepEqual(C.paramSpecs(catalog, "random_forest", "regression").map(s => s.name), ["n_estimators"]);
  assert.deepEqual(C.paramSpecs(catalog, "random_forest", "classification").map(s => s.name), ["n_estimators", "balanced"]);
  assert.deepEqual(C.paramSpecs(catalog, "linear", "regression"), []);
  assert.deepEqual(C.defaultParams(C.paramSpecs(catalog, "random_forest", "classification")), { n_estimators: 100, balanced: false });
});

test("coerceParam validates type and bounds", () => {
  const spec = catalog.params.random_forest[0];
  assert.deepEqual(C.coerceParam(spec, "50"), { ok: true, value: 50 });
  for (const bad of ["", "abc", "9", "301", "12.5", null, "Infinity"]) assert.equal(C.coerceParam(spec, bad).ok, false, String(bad));
  assert.deepEqual(C.coerceParam(catalog.params.random_forest[1], "true"), { ok: true, value: true });
});

test("validateConfig accepts a good config", () => {
  assert.deepEqual(C.validateConfig({ target: "y", task: "regression", features: ["x1", "grp"], test_size: 0.2, seed: 42 }, overview), []);
});

test("validateConfig reports every kind of problem", () => {
  const bad = (cfg) => C.validateConfig({ target: "y", task: "regression", features: ["x1"], test_size: 0.2, seed: 1, ...cfg }, overview).join(" | ");
  assert.match(bad({ target: "" }), /Choose a target/);
  assert.match(bad({ target: "ghost" }), /not in the dataset/);
  assert.match(bad({ task: "" }), /Confirm the task/);
  assert.match(bad({ task: "classification" }), /cannot be used for classification/);
  assert.match(bad({ features: [] }), /at least one feature/);
  assert.match(bad({ features: ["x1", "x1"] }), /more than once/);
  assert.match(bad({ features: ["y", "x1"] }), /target cannot also be a feature/);
  assert.match(bad({ features: ["id"] }), /row identifier/);
  assert.match(bad({ features: ["ghost"] }), /not in the dataset/);
  assert.match(bad({ features: ["x1", "x2", "grp", "y"] }), /At most 3/);
  assert.match(bad({ test_size: 0.9 }), /between 10% and 50%/);
  assert.match(bad({ test_size: "abc" }), /between 10% and 50%/);
  assert.match(bad({ seed: -1 }), /Random state/);
  assert.match(bad({ seed: 1.5 }), /Random state/);
  assert.match(bad({ seed: "" }), /Random state/);
});

test("parseInputs: numbers, categories, blanks and errors", () => {
  const schema = [{ name: "age", kind: "numeric" }, { name: "city", kind: "categorical" }, { name: "n", kind: "numeric" }];
  assert.deepEqual(C.parseInputs(schema, { age: " 42.5 ", city: "N", n: "" }), { values: { age: 42.5, city: "N" }, errors: [], filled: 2 });
  assert.equal(C.parseInputs(schema, { age: "1e3" }).values.age, 1000);
  for (const bad of ["abc", "12abc", "NaN", "Infinity", "--1", "1,5"]) assert.equal(C.parseInputs(schema, { age: bad }).errors.length, 1, bad);
  assert.deepEqual(C.parseInputs(schema, {}).errors, ["Enter a value for at least one feature."]);
  assert.equal(C.parseInputs(schema, { city: "   " }).filled, 0);
});

test("verdict never praises a model that does not beat the baseline", () => {
  const weak = C.verdict({ task: "classification", metrics: { Accuracy: 0.946, "F1 (macro)": 0.486 }, baseline: { Accuracy: 0.946 }, warnings: [] });
  assert.equal(weak.level, "warn"); assert.match(weak.title, /No better than the naive baseline/);
  const good = C.verdict({ task: "classification", metrics: { Accuracy: 0.9, "F1 (macro)": 0.88 }, baseline: { Accuracy: 0.6 }, warnings: [] });
  assert.equal(good.level, "ok"); assert.match(good.title, /Clearly beats/);
  assert.equal(C.verdict({ task: "regression", metrics: { "R²": -0.2, RMSE: 5 }, baseline: { RMSE: 4 }, warnings: [] }).level, "warn");
  assert.equal(C.verdict({ task: "regression", metrics: { "R²": null, RMSE: 5 }, baseline: {}, warnings: [] }).title, "R² is undefined for this test split");
  const strong = C.verdict({ task: "regression", metrics: { "R²": 0.92, RMSE: 3 }, baseline: { RMSE: 10 }, warnings: [] });
  assert.equal(strong.level, "ok"); assert.match(strong.text, /92%/);
});

test("verdict downgrades to a warning when leakage is suspected", () => {
  const v = C.verdict({ task: "regression", metrics: { "R²": 0.99, RMSE: 1 }, baseline: { RMSE: 9 }, warnings: [{ code: "possible_leakage" }] });
  assert.equal(v.level, "warn"); assert.match(v.text, /optimistic/);
});

test("confusionPct is row-normalised and survives empty rows", () => {
  assert.deepEqual(C.confusionPct([[8, 2], [0, 0]]), [[80, 20], [0, 0]]);
  assert.deepEqual(C.confusionPct([[1, 1, 2]]), [[25, 25, 50]]);
});

test("residualBars centres bins", () => {
  assert.deepEqual(C.residualBars({ edges: [0, 2, 4], counts: [3, 5] }), [{ x: 1, count: 3 }, { x: 3, count: 5 }]);
});

test("comparisonRows orders by rank and puts failures last", () => {
  const rows = C.comparisonRows({ results: [{ model: "c", status: "failed" }, { model: "b", status: "trained", rank: 2 }, { model: "a", status: "trained", rank: 1 }] });
  assert.deepEqual(rows.map(r => r.model), ["a", "b", "c"]);
});

test("catalog helpers", () => {
  assert.deepEqual(C.modelsFor(catalog, "regression").map(m => m[0]), ["linear", "random_forest"]);
  assert.deepEqual(C.modelsFor(catalog, "nope"), []);
  assert.deepEqual(C.compareMetrics(catalog, "regression"), [{ key: "rmse", label: "RMSE", higher: false }]);
  assert.equal(C.taskLabel("classification"), "Classification"); assert.equal(C.taskLabel("x"), "—");
});

test("dataNote summarises what was changed in the training copy", () => {
  assert.equal(C.dataNote({}), "");
  assert.match(C.dataNote({ dropped_missing_target: 2, dropped_duplicates: 1000, sampled_from: 60000 }), /2 rows without a target.*1,000 duplicate.*sampled from 60,000/);
});
