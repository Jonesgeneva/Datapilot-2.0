// Phase 9 — pure logic for the Report page (no DOM, no network). Tested from Node:
//   node --test tests/js/report_core.test.mjs
// The server (server/reportgen.py) is always the authority; these helpers give instant feedback and shape requests.

export const LIMITS = { title: 120, dataset_name: 120, description: 1000, author: 80 };
export const SECTION_IDS = ["summary", "overview", "preprocessing", "eda", "visuals", "analyst", "queries", "predictive", "conclusion"];
const LABEL = { title: "Report title", dataset_name: "Dataset name", description: "Description", author: "Author" };

/** Problems with the form values (empty list = OK to send). */
export function validateReportConfig(cfg, sections = SECTION_IDS) {
  const out = [];
  for (const k of Object.keys(LIMITS)) {
    const v = cfg[k] == null ? "" : String(cfg[k]);
    if (v.trim().length > LIMITS[k]) out.push(`${LABEL[k]} is too long (maximum ${LIMITS[k]} characters).`);
  }
  if (!String(cfg.title || "").trim()) out.push("Enter a report title.");
  if (!String(cfg.dataset_name || "").trim()) out.push("Enter a dataset name.");
  const sel = cfg.sections || [];
  if (!sel.length) out.push("Select at least one report section.");
  const bad = sel.filter(s => !sections.includes(s));
  if (bad.length) out.push(`Unknown section: ${bad[0]}.`);
  return out;
}

/** Request body: trimmed text, sections in canonical order, no duplicates. */
export function buildPayload(cfg, sectionIds = SECTION_IDS) {
  const chosen = new Set(cfg.sections || []);
  return {
    title: String(cfg.title ?? "").trim(), dataset_name: String(cfg.dataset_name ?? "").trim(),
    description: String(cfg.description ?? "").trim(), author: String(cfg.author ?? "").trim(),
    sections: sectionIds.filter(s => chosen.has(s)),
  };
}

/** Filename from a Content-Disposition header, restricted to a safe character set (falls back when absent/odd). */
export function filenameFrom(header, fallback) {
  const m = /filename="?([^";]+)"?/i.exec(header || "");
  const n = m ? m[1].replace(/[^A-Za-z0-9._-]/g, "_").replace(/^[._-]+/, "") : "";
  return n && n.length <= 120 ? n : fallback;
}

/** Counts for the section picker: how many selected sections have real results vs will be marked "not generated". */
export function selectionStats(sections, selected) {
  const sel = new Set(selected);
  const chosen = sections.filter(s => sel.has(s.id));
  const missing = chosen.filter(s => !s.available);
  return { chosen: chosen.length, available: chosen.length - missing.length, missing: missing.map(s => s.title) };
}

/** Human-readable size for the status line. */
export function fmtBytes(n) {
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(1)} MB`;
}

/** The sandbox policy for the preview frame: empty = no scripts, no same-origin, no popups, no forms. Never relax this. */
export const PREVIEW_SANDBOX = "";

/** Plain message for a failed request. */
export function errorText(status, message) {
  if (status === 409) return message || "Upload a dataset first.";
  if (status === 501) return message || "This export format is not available on the server.";
  if (status === 422) return message || "The report settings are not valid.";
  if (status >= 500) return "The server could not build the report. Try fewer sections, or check the server log.";
  return message || "The report could not be generated.";
}
