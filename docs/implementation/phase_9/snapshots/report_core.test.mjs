// Phase 9 — unit tests for web/js/report-core.js  (run: node --test tests/js/report_core.test.mjs)
import test from "node:test";
import assert from "node:assert/strict";
import * as C from "../../web/js/report-core.js";

const ok = { title: "T", dataset_name: "d.csv", description: "", author: "", sections: ["summary", "overview"] };

test("validateReportConfig accepts a good configuration", () => assert.deepEqual(C.validateReportConfig(ok), []));

test("validateReportConfig reports each problem", () => {
  const bad = (o) => C.validateReportConfig({ ...ok, ...o }).join(" | ");
  assert.match(bad({ title: "   " }), /Enter a report title/);
  assert.match(bad({ dataset_name: "" }), /Enter a dataset name/);
  assert.match(bad({ title: "x".repeat(121) }), /Report title is too long/);
  assert.match(bad({ description: "x".repeat(1001) }), /Description is too long/);
  assert.match(bad({ author: "x".repeat(81) }), /Author is too long/);
  assert.match(bad({ sections: [] }), /at least one report section/);
  assert.match(bad({ sections: ["summary", "nope"] }), /Unknown section: nope/);
});

test("limits are measured after trimming", () => assert.deepEqual(C.validateReportConfig({ ...ok, title: " " + "x".repeat(120) + " " }), []));

test("buildPayload trims, orders sections canonically and drops duplicates/unknown", () => {
  const p = C.buildPayload({ title: "  A ", dataset_name: " b ", description: null, author: undefined, sections: ["conclusion", "summary", "summary", "zzz"] });
  assert.deepEqual(p, { title: "A", dataset_name: "b", description: "", author: "", sections: ["summary", "conclusion"] });
});

test("filenameFrom keeps only safe characters and falls back", () => {
  assert.equal(C.filenameFrom('attachment; filename="My_Report.pdf"', "x.pdf"), "My_Report.pdf");
  assert.equal(C.filenameFrom('attachment; filename="../../etc/passwd"', "x.pdf"), "etc_passwd");
  assert.equal(C.filenameFrom('attachment; filename="a<b>.pdf"', "x.pdf"), "a_b_.pdf");
  assert.equal(C.filenameFrom(null, "x.pdf"), "x.pdf");
  assert.equal(C.filenameFrom('attachment; filename="' + "a".repeat(200) + '"', "x.pdf"), "x.pdf");
  assert.equal(C.filenameFrom("attachment", "fallback.csv"), "fallback.csv");
});

test("selectionStats separates sections with results from those that will be marked not generated", () => {
  const secs = [{ id: "a", title: "A", available: true }, { id: "b", title: "B", available: false }, { id: "c", title: "C", available: true }];
  assert.deepEqual(C.selectionStats(secs, ["a", "b"]), { chosen: 2, available: 1, missing: ["B"] });
  assert.deepEqual(C.selectionStats(secs, []), { chosen: 0, available: 0, missing: [] });
});

test("fmtBytes", () => {
  assert.equal(C.fmtBytes(512), "512 B"); assert.equal(C.fmtBytes(2048), "2.0 KB"); assert.equal(C.fmtBytes(3 * 1048576), "3.0 MB");
  assert.equal(C.fmtBytes(NaN), "—"); assert.equal(C.fmtBytes(-1), "—");
});

test("the preview sandbox stays fully restrictive", () => {
  assert.equal(C.PREVIEW_SANDBOX, "");           // no allow-scripts / allow-same-origin / allow-popups / allow-forms
});

test("errorText gives readable messages and hides server internals for 5xx", () => {
  assert.equal(C.errorText(409, "Upload a dataset first."), "Upload a dataset first.");
  assert.match(C.errorText(501, ""), /not available/);
  assert.equal(C.errorText(422, "Select at least one report section."), "Select at least one report section.");
  assert.doesNotMatch(C.errorText(500, "Traceback /srv/app.py"), /Traceback|srv/);
});

test("section ids match the server's canonical list", () => assert.equal(C.SECTION_IDS.length, 9));
