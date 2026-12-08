"""
DataPilot 3.0 — Phase 9: automated report generation.

Pipeline:  validate config  ->  collect(session)  ->  structured report data  ->  render (HTML | PDF | CSV).

Design rules
  * Only REAL results from the caller's own session are used. A section whose analysis was not run is marked "not generated"
    (with the reason) instead of being filled with invented text.
  * Nothing is stored: reports are generated on request from in-memory session state (no database, no files).
  * Every dataset-derived or user-supplied string is escaped for its output format (HTML entities / ReportLab markup / CSV
    formula guard). HTML output is a self-contained document with no scripts and a restrictive Content-Security-Policy; the
    web UI additionally shows it inside a fully sandboxed iframe.
  * Charts are rendered server-side with matplotlib (existing modules/visualizer.py where possible) and embedded as PNG.
"""
from __future__ import annotations

import base64
import csv
import html
import io
import math
import os
import re
import threading
import zipfile
from datetime import datetime
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from modules import visualizer as viz  # noqa: E402

# ------------------------------------------------------------------ constants
SECTIONS = [
    ("summary", "Executive summary"),
    ("overview", "Dataset overview"),
    ("preprocessing", "Data preprocessing"),
    ("eda", "Exploratory data analysis"),
    ("visuals", "Visualizations"),
    ("analyst", "AI Data Analyst insights"),
    ("queries", "Natural-language analytics"),
    ("predictive", "Predictive analytics"),
    ("conclusion", "Conclusion"),
]
SECTION_IDS = [s[0] for s in SECTIONS]
SECTION_TITLES = dict(SECTIONS)
LIMITS = {"title": 120, "dataset_name": 120, "description": 1000, "author": 80}
BLOCK_ROWS = 30                  # table rows shown in HTML/PDF (CSV always has every row)
MAX_FIGURES = 14
MAX_QUERY_ROWS = 25
CONFIG_KEYS = {"title", "dataset_name", "description", "author", "sections"}
_MPL_LOCK = threading.Lock()     # matplotlib's pyplot state is not thread-safe; FastAPI runs sync endpoints in a thread pool
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_FORMULA = ("=", "+", "-", "@", "\t", "\r")


# ------------------------------------------------------------------ small helpers
def clean_text(v: Any, limit: int) -> str:
    s = _CTRL.sub("", str(v)).replace("\r\n", "\n").replace("\r", "\n").strip()
    return s[:limit]


def safe_filename(name: Any, ext: str, default: str = "DataPilot_Report") -> str:
    """ASCII-only, no path or header-breaking characters. `ext` is added by us (never taken from input)."""
    base = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", str(name or ""))
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")[:80] or default
    return f"{base}.{ext.lstrip('.')}"


def fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if f == int(f) and abs(f) < 1e15:
            return f"{int(f):,}"
        return f"{f:,.1f}" if abs(f) >= 1000 else f"{f:.4g}"
    return str(v)


def _tidy(v: Any) -> Any:
    """Round float-like values for display (e.g. 315.4600000000004 -> 315.46); leave other text untouched."""
    f = _num(v) if not isinstance(v, bool) else None
    return round(f, 4) if f is not None and not isinstance(v, str) or (isinstance(v, str) and f is not None) else v


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _df_table(df: pd.DataFrame, index: bool = False, index_name: str = "Column") -> tuple[list, list]:
    d = df.reset_index() if index else df
    if index:
        d = d.rename(columns={d.columns[0]: index_name})
    return [str(c) for c in d.columns], [[x for x in row] for row in d.itertuples(index=False, name=None)]


# ------------------------------------------------------------------ configuration
def default_config(profile: dict) -> dict:
    name = clean_text(profile.get("name", "dataset"), LIMITS["dataset_name"])
    return {"title": f"DataPilot Analytical Report — {name}"[:LIMITS["title"]], "dataset_name": name, "description": "", "author": "",
            "sections": list(SECTION_IDS)}


def parse_config(raw: Any, profile: dict) -> dict:
    """Validate user input; missing keys get sensible defaults. Raises ValueError with a readable message."""
    cfg = default_config(profile)
    if raw is None:
        return cfg
    if not isinstance(raw, dict):
        raise ValueError("Report configuration must be an object.")
    unknown = sorted(set(raw) - CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unknown report setting(s): {', '.join(clean_text(u, 30) for u in unknown[:5])}.")
    for k in ("title", "dataset_name", "description", "author"):
        if k in raw and raw[k] is not None:
            if not isinstance(raw[k], str):
                raise ValueError(f"'{k.replace('_', ' ')}' must be text.")
            if len(raw[k]) > LIMITS[k] * 3:
                raise ValueError(f"'{k.replace('_', ' ')}' is too long (maximum {LIMITS[k]} characters).")
            val = clean_text(raw[k], LIMITS[k] + 1)
            if len(val) > LIMITS[k]:
                raise ValueError(f"'{k.replace('_', ' ')}' is too long (maximum {LIMITS[k]} characters).")
            if val or k in ("description", "author"):
                cfg[k] = val
    if "sections" in raw and raw["sections"] is not None:
        sec = raw["sections"]
        if not isinstance(sec, list) or not all(isinstance(x, str) for x in sec):
            raise ValueError("sections must be a list of section ids.")
        bad = [x for x in sec if x not in SECTION_IDS]
        if bad:
            raise ValueError(f"Unknown section(s): {', '.join(clean_text(b, 30) for b in bad[:5])}. Choose from: {', '.join(SECTION_IDS)}.")
        if not sec:
            raise ValueError("Select at least one report section.")
        cfg["sections"] = [s for s in SECTION_IDS if s in set(sec)]        # canonical order, duplicates removed
    return cfg


# ------------------------------------------------------------------ figures
def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _viz_fig(fn, *a, **k) -> Optional[bytes]:
    try:
        fig, _note = fn(*a, **k)
        return _png(fig) if fig is not None else None
    except Exception:
        plt.close("all")
        return None


def _is_id_like(df: pd.DataFrame, c: str) -> bool:
    s = df[c]
    return len(df) > 0 and s.nunique(dropna=True) >= 0.95 * len(df) and pd.api.types.is_integer_dtype(s)


# ------------------------------------------------------------------ collection
class Collector:
    def __init__(self, s, cfg: dict):
        self.s, self.cfg = s, cfg
        self.p = s.profile
        self.tables: dict[str, dict] = {}
        self.warnings: list[str] = []
        self.figures_used = 0

    # --- block builders
    @staticmethod
    def P(text): return {"t": "p", "text": str(text)}
    @staticmethod
    def UL(items): return {"t": "ul", "items": [str(i) for i in items]}
    @staticmethod
    def H(text): return {"t": "h", "text": str(text)}
    @staticmethod
    def NOTE(text, level="info"): return {"t": "note", "text": str(text), "level": level}
    @staticmethod
    def KV(rows): return {"t": "kv", "rows": [(str(k), str(v)) for k, v in rows]}

    def TABLE(self, tid: str, title: str, columns: list, rows: list, shown: int = BLOCK_ROWS) -> dict:
        self.tables[tid] = {"id": tid, "title": title, "columns": [str(c) for c in columns], "rows": rows}
        return {"t": "table", "id": tid, "title": title, "columns": [str(c) for c in columns], "rows": rows[:shown], "total": len(rows)}

    def FIG(self, fid: str, title: str, png: Optional[bytes], caption: str = "") -> Optional[dict]:
        if png is None or self.figures_used >= MAX_FIGURES:
            return None
        self.figures_used += 1
        return {"t": "fig", "id": fid, "title": title, "png": png, "caption": caption}

    # --- sections
    def section(self, sid: str) -> dict:
        fn = getattr(self, f"_sec_{sid}")
        try:
            blocks, status, reason = fn()
        except Exception:                                   # a failing section must not break the whole report
            blocks, status, reason = [], "unavailable", "This section could not be generated because of an unexpected error."
            self.warnings.append(f"Section '{SECTION_TITLES[sid]}' failed to generate and was skipped.")
        if status == "unavailable":
            blocks = [self.NOTE(reason or "Not generated.", "warn")] + [b for b in blocks if b]
        return {"id": sid, "title": SECTION_TITLES[sid], "status": status, "reason": reason, "blocks": [b for b in blocks if b]}

    def _sec_overview(self):
        p, s = self.p, self.s
        rows = [("Dataset name", self.cfg["dataset_name"]), ("Source file", p["name"]), ("Rows", fmt(p["row_count"])), ("Columns", fmt(p["col_count"])),
                ("Missing cells", f"{fmt(p['total_missing_cells'])} of {fmt(p['total_cells'])} ({p['missing_pct_overall']}%)"),
                ("Duplicate rows", fmt(p["duplicate_count"]) if p.get("duplicate_count") is not None else "not computed (chunk-based processing)"),
                ("Processing mode", p.get("processing_mode", "—")), ("Memory in use", f"{p['memory_usage_mb']:.2f} MB" if p.get("memory_usage_mb") is not None else "—"),
                ("File size", f"{p['file_size_mb']:.2f} MB" if p.get("file_size_mb") is not None else "—")]
        blocks = [self.KV(rows)]
        types = [("Numerical", p["numerical_columns"]), ("Categorical", p["categorical_columns"]), ("Datetime", p["datetime_columns"]), ("Boolean", p["boolean_columns"])]
        blocks.append(self.UL([f"{k} ({len(v)}): {', '.join(v)}" for k, v in types if v] or ["No column-type information."]))
        mt = p["missing_table"]
        cols = ["Column", "Data type", "Missing count", "Missing %"]
        body = [[r["Column"], r["Data Type"], int(r["Missing Count"]), float(r["_pct_val"]) if "_pct_val" in mt.columns else r["Missing %"]] for _, r in mt.iterrows()]
        blocks.append(self.TABLE("dataset_columns", "Columns, data types and missing values", cols, body, shown=60))
        if p.get("duplicate_note"):
            blocks.append(self.NOTE(p["duplicate_note"]))
        if s.chunked:
            blocks.append(self.NOTE("This dataset was processed in chunks and is not held in memory, so analyses that need the full data are unavailable.", "warn"))
        return blocks, "included", None

    def _sec_preprocessing(self):
        ps = self.s.prep_summary
        if not ps:
            return [self.P("Preprocessing was NOT performed in this session. All analyses use the original, unmodified data.")], "unavailable", "Preprocessing has not been run."
        log = ps["pipeline_log"]
        done = list(log.get("steps_executed", []))
        b, a = ps["before"], ps["after"]
        blocks = [self.P("Operations actually performed:"), self.UL(done or ["(none recorded)"])]
        not_done = []
        if not ps.get("encoded_columns"):
            not_done.append("Categorical encoding")
        if not ps.get("scaled_columns"):
            not_done.append("Feature scaling")
        if not ps.get("outliers_removed"):
            not_done.append(f"Outlier removal (outliers were {'detected: ' + fmt(ps.get('outliers_detected')) if ps.get('outliers_detected') is not None else 'not assessed'}; none removed)")
        if not ps.get("duplicates_removed"):
            not_done.append("Duplicate removal (no duplicates were removed)")
        blocks += [self.P("Not performed / no effect:"), self.UL(not_done or ["Every available step ran."])]
        blocks.append(self.KV([("Rows before → after", f"{fmt(b['rows'])} → {fmt(a['rows'])}"), ("Columns before → after", f"{fmt(b['cols'])} → {fmt(a['cols'])}"),
                               ("Missing cells before → after", f"{fmt(b['missing_total'])} → {fmt(a['missing_total'])}"), ("Duplicate rows removed", fmt(ps.get("duplicates_removed"))),
                               ("Outliers detected / removed", f"{fmt(ps.get('outliers_detected'))} / {fmt(ps.get('outliers_removed'))}"),
                               ("Encoded columns", ", ".join(ps.get("encoded_columns") or []) or "none"), ("Scaled columns", f"{len(ps.get('scaled_columns') or [])}" if ps.get("scaled_columns") else "none")]))
        cols, rows = _df_table(ps["comparison_table"])
        blocks.append(self.TABLE("preprocessing_comparison", "Before / after comparison", cols, rows))
        if ps.get("imputation_log"):
            il = ps["imputation_log"]
            cols = ["Column", "Missing before", "Missing after", "Strategy", "Fill value"]
            blocks.append(self.TABLE("imputation_log", "Missing-value handling", cols, [[x.get("column"), x.get("missing_before"), x.get("missing_after"), x.get("strategy"), _tidy(x.get("fill_value"))] for x in il]))
        if ps.get("scaled_columns"):
            blocks.append(self.NOTE("Scaled data is in standardised units; later statistics and charts based on cleaned data reflect that.", "info"))
        return blocks, "included", None

    def _sec_eda(self):
        e = self.s.eda
        if not e:
            return [self.P("Exploratory analysis has not been run in this session.")], "unavailable", "Run Insights (EDA) to include this section."
        sm = e["summary"]
        src = "the cleaned dataset" if self.s.prep is not None else "the original dataset"
        blocks = [self.P(f"Analysis based on {src}."), self.UL(sm.get("key_findings") or ["No key findings recorded."])]
        for w in sm.get("warnings") or []:
            blocks.append(self.NOTE(w, "warn"))
        ds = e["desc_stats"]
        if ds.get("summary_df") is not None and len(ds["summary_df"]):
            cols, rows = _df_table(ds["summary_df"], index=True)
            blocks += [self.H("Descriptive statistics (numerical columns)"), self.TABLE("descriptive_statistics", "Descriptive statistics", cols, rows)]
            if ds.get("skewed_columns"):
                blocks.append(self.P("Skewed columns (|skew| above threshold): " + ", ".join(map(str, ds["skewed_columns"]))))
        na = e["num_analysis"]
        if na.get("outlier_df") is not None and len(na["outlier_df"]):
            cols, rows = _df_table(na["outlier_df"], index=True)
            blocks += [self.H("Numerical analysis — IQR outlier fences"), self.TABLE("numeric_outliers", "IQR outlier fences", cols, rows)]
        ca = e["cat_analysis"]
        if ca.get("cardinality_df") is not None and len(ca["cardinality_df"]):
            cols, rows = _df_table(ca["cardinality_df"], index=True)
            blocks += [self.H("Categorical analysis"), self.TABLE("categorical_summary", "Categorical summary", cols, rows)]
        sc = e.get("strong_correlations") or []
        blocks.append(self.H(f"Correlation analysis ({e.get('corr_method', 'pearson')}, threshold {e.get('corr_threshold', '—')})"))
        if sc:
            cols = ["Column A", "Column B", "Correlation", "Strength"]
            blocks.append(self.TABLE("strong_correlations", "Strong correlations", cols, [[x["column_a"], x["column_b"], x["correlation"], x["strength"]] for x in sc]))
            blocks.append(self.NOTE("Correlation does not imply causation.", "info"))
        else:
            blocks.append(self.P("No column pair exceeded the correlation threshold."))
        cm = e["corr_result"].get("corr_matrix")
        if cm is not None and len(cm):
            cols, rows = _df_table(cm.round(3), index=True)
            self.TABLE("correlation_matrix", "Correlation matrix", cols, rows)           # CSV only (too wide for the page)
        mp = e["missing_patterns"]
        blocks.append(self.H("Missing-value patterns"))
        blocks.append(self.P(f"{fmt(mp['total_missing_cells'])} missing cells ({mp['overall_missing_pct']}%) across {fmt(len(mp['columns_with_missing']) if isinstance(mp['columns_with_missing'], (list, tuple, set)) else mp['columns_with_missing'])} column(s); "
                             f"{fmt(len(mp['rows_with_any_missing']) if isinstance(mp['rows_with_any_missing'], (list, tuple, set)) else mp['rows_with_any_missing'])} row(s) have at least one missing value."))
        md = mp.get("missing_df")
        if md is not None and len(md):
            md = md[md["Missing Count"] > 0] if "Missing Count" in md.columns else md
            if len(md):
                cols, rows = _df_table(md, index=True)
                blocks.append(self.TABLE("missing_values", "Missing values by column", cols, rows))
        return blocks, "included", None

    def _sec_visuals(self):
        s, p = self.s, self.p
        if s.chunked:
            return [], "unavailable", "Charts need the dataset in memory; this dataset was processed in chunks."
        df = s.df()
        raw = s.raw
        nums = [c for c in p["numerical_columns"] if c in df.columns and not _is_id_like(df, c) and df[c].nunique(dropna=True) > 1]
        cats = [c for c in p["categorical_columns"] + p["boolean_columns"] if c in df.columns and 1 < df[c].nunique(dropna=True) <= 30]
        blocks: list = []
        note = "Charts use the cleaned dataset." if s.prep is not None else "Charts use the original dataset."
        blocks.append(self.P(f"{note} A fixed selection of standard charts is drawn; open Visualize in the app to explore any column."))
        figs = []
        with _MPL_LOCK:
            for c in nums[:4]:
                figs.append(self.FIG(f"hist_{c}", f"Distribution of {c}", _viz_fig(viz.create_histogram, df, c), "Histogram with density curve."))
            for c in cats[:2]:
                figs.append(self.FIG(f"bar_{c}", f"Frequency of {c}", _viz_fig(viz.create_bar_chart, df, c), "Category frequencies."))
            if nums:
                g = next((c for c in cats if df[c].nunique() <= 12), None)
                figs.append(self.FIG(f"box_{nums[0]}", f"Box plot of {nums[0]}" + (f" by {g}" if g else ""), _viz_fig(viz.create_box_plot, df, nums[0], g), "Box = interquartile range; points beyond the whiskers are outliers (1.5×IQR)."))
            if len(nums) >= 2:
                pair = None
                for x in (s.eda or {}).get("strong_correlations", []) if s.eda else []:
                    if x["column_a"] in df.columns and x["column_b"] in df.columns:
                        pair = (x["column_a"], x["column_b"]); break
                pair = pair or (nums[0], nums[1])
                figs.append(self.FIG(f"scatter_{pair[0]}_{pair[1]}", f"{pair[0]} vs {pair[1]}", _viz_fig(viz.create_scatter_plot, df, pair[0], pair[1]), "Scatter plot with the strongest relationship found." if s.eda else "Scatter plot of the first two numerical columns."))
                figs.append(self.FIG("heatmap", "Correlation heatmap", _viz_fig(viz.create_correlation_heatmap, df, {"numerical": nums[:12]}), "Pearson correlation of numerical columns. Correlation does not imply causation."))
            if raw is not None and int(raw.isna().sum().sum()) > 0:
                figs.append(self.FIG("missing", "Missing values by column (original data)", _viz_fig(viz.create_missing_values_chart, raw), "Share of missing values per column in the uploaded data."))
        figs = [f for f in figs if f]
        if not figs:
            return [self.P("No suitable charts could be drawn for this dataset.")], "unavailable", "No chartable columns were found."
        return blocks + figs, "included", None

    def _sec_analyst(self):
        a = self.s.analyst
        if not a:
            return [self.P("The AI Data Analyst has not been run in this session.")], "unavailable", "Run the AI Analyst to include this section."
        h, d, c, r = a["health"], a["distributions"], a["correlations"], a["risks"]
        blocks = [self.H("Executive insights"), self.KV([("Data health score", f"{h['health_score']}/100 ({h['health_tier']})"), ("Completeness", f"{h['completeness_pct']}%"), ("Data-quality risk level", r["risk_level"])]),
                  self.UL(h.get("narrative") or [])]
        blocks += [self.H("Distribution insights"), self.UL(d.get("findings") or ["No distribution concerns."])]
        if d.get("skewed_features"):
            blocks.append(self.TABLE("analyst_skewed", "Skewed features", ["Column", "Skewness", "Direction"], [[x["column"], x["skewness"], x["direction"]] for x in d["skewed_features"]]))
        blocks += [self.H("Correlation insights"), self.UL(c.get("findings") or ["No strong correlations."])]
        blocks += [self.H("Data-quality risks"), self.UL(r.get("flagged_issues") or []), self.P("Suggested actions:"), self.UL(r.get("recommendations") or [])]
        hyp = a.get("hypotheses") or []
        blocks.append(self.H("Analytical hypotheses (not established facts)"))
        blocks.append(self.NOTE("These are statistical ideas generated from patterns in the sample. They have NOT been tested and must not be read as conclusions.", "warn"))
        if hyp:
            blocks.append(self.TABLE("analyst_hypotheses", "Hypotheses to test", ["Hypothesis", "Rationale", "Suggested analysis"], [[x["hypothesis"], x["rationale"], x["suggested_analysis"]] for x in hyp], shown=20))
        else:
            blocks.append(self.P("No hypotheses were generated."))
        return blocks, "included", None

    def _sec_queries(self):
        hist = self.s.history
        if not hist:
            return [self.P("No natural-language questions were asked in this session.")], "unavailable", "Ask questions on the Ask Data page to include this section."
        voice = sum(1 for h in hist if h.get("input_mode") == "voice")
        ok = sum(1 for h in hist if h.get("status") == "SUCCESS")
        blocks = [self.KV([("Questions in this session (most recent kept)", fmt(len(hist))), ("Answered successfully", fmt(ok)), ("Asked by voice / typed", f"{voice} / {len(hist) - voice}")])]
        rows = [[h.get("query", ""), h.get("answer", "")[:400] if isinstance(h.get("answer"), str) else str(h.get("answer"))[:400], h.get("intent", ""), h.get("status", ""), h.get("confidence", ""), "voice" if h.get("input_mode") == "voice" else "typed"] for h in hist]
        blocks.append(self.TABLE("queries", "Questions and answers", ["Question", "Answer", "Intent", "Status", "Confidence", "Input"], rows, shown=MAX_QUERY_ROWS))
        blocks.append(self.NOTE("Answers come from the deterministic Phase 6 engine; unsupported or ambiguous questions are listed with their status and were not answered.", "info"))
        return blocks, "included", None

    # --- predictive
    def _predictive_state(self):
        s = self.s
        full, cmp_, summ = getattr(s, "pred_full", None), getattr(s, "pred_compare", None), s.prediction
        if full and summ and summ.get("model_id") != full.get("model_id"):
            full = None                                   # a later (legacy) run replaced it: do not show a stale model
        return full, cmp_, summ

    def _sec_predictive(self):
        full, cmp_, summ = self._predictive_state()
        if not full and not cmp_ and not summ:
            return [self.P("Predictive analytics was not performed in this session.")], "unavailable", "Train a model on the Predictive Analytics page to include this section."
        blocks: list = []
        if full:
            r = full
            blocks += [self.H("Predictive baseline — held-out test results"),
                       self.KV([("Task", r["task"].capitalize()), ("Target variable", r["target"]), ("Algorithm", r["model"]), ("Input features", f"{len(r['features'])}"),
                                ("Train / test rows", f"{fmt(r['n_train'])} / {fmt(r['n_test'])} (test split {round(r['test_size'] * 100)}%)"), ("Random state", fmt(r["seed"])),
                                ("Settings", ", ".join(f"{k}={v}" for k, v in r["params"].items()) or "defaults / none"), ("Data used", (r.get("data") or {}).get("source", "—"))]),
                       self.P("Features: " + ", ".join(r["features"])), self.P(r.get("headline", ""))]
            met = r["metrics"]
            base = r["baseline"]
            rows = [[k, v if v is not None else "undefined"] for k, v in met.items()]
            blocks.append(self.TABLE("model_metrics", "Evaluation metrics (test set)", ["Metric", "Value"], rows))
            blocks.append(self.P("Naive baseline: " + (f"RMSE {fmt(base['RMSE'])}" if r["task"] == "regression" else f"accuracy {fmt(base['Accuracy'])}") + f" ({base['label']})."))
            blocks.append(self.P(self._verdict(r)))
            if r["task"] == "classification" and r.get("per_class"):
                blocks.append(self.TABLE("per_class", "Per-class results (test set)", ["Class", "Precision", "Recall", "F1", "Rows"], [[x["label"], x["precision"], x["recall"], x["f1"], x["support"]] for x in r["per_class"]]))
            imp = r["importance"]["items"]
            blocks.append(self.H("Feature importance"))
            blocks.append(self.TABLE("feature_importance", "Feature importance (share of model reliance)", ["Feature", "Share"], [[x["feature"], round(x["importance"], 4)] for x in imp]))
            blocks.append(self.NOTE(r["importance"]["method"] + ". " + r["importance"]["note"], "info"))
            for ch in self._model_figs(r):
                blocks.append(ch)
            lk = [w for w in r.get("warnings", []) if w.get("code") not in ("duplicates_removed",)] + [{"message": f"Possible target leakage: '{x['column']}' {x['reason']}."} for x in (r.get("leakage") or []) if x.get("severity") != "error"]
            blocks.append(self.H("Warnings and limitations"))
            seen, msgs = set(), []
            for w in lk:
                m = w.get("message", "")
                if m and m not in seen:
                    seen.add(m); msgs.append(m)
            blocks.append(self.UL(msgs or ["No model warnings were raised."]))
            blocks.append(self.UL([r["notes"][0] if r.get("notes") else "Results depend on one random split of this dataset.", "Models are not stored permanently; they exist only while the server session lasts."]))
        elif summ:
            blocks += [self.H("Predictive baseline"), self.P(summ.get("headline", "")), self.P(f"{summ.get('model', '')} · {summ.get('task', '')} · target {summ.get('target', '')}"),
                       self.TABLE("model_metrics", "Evaluation metrics (test set)", ["Metric", "Value"], [[k, v] for k, v in (summ.get("metrics") or {}).items()]),
                       self.NOTE("Only a short summary is available for this model (it was trained with the legacy Predict Lab route); features and settings were not recorded.", "warn")]
        if cmp_ and not (full and cmp_.get("target") != full.get("target")):
            blocks += self._compare_blocks(cmp_)
        elif cmp_:
            blocks.append(self.NOTE(f"A model comparison for a different target ('{cmp_.get('target')}') exists in this session and is not shown.", "info"))
        return blocks, "included", None

    @staticmethod
    def _verdict(r: dict) -> str:
        m = r["metrics"]
        if r["task"] == "regression":
            r2 = m.get("R²")
            if r2 is None:
                return "R² is undefined for this test split; use RMSE and MAE."
            if r2 < 0:
                return "R² is below zero: on unseen rows this model does worse than always predicting the average."
            return f"On held-out rows the model explains {r2 * 100:.0f}% of the variation in the target (RMSE {fmt(m['RMSE'])} versus {fmt(r['baseline']['RMSE'])} for the naive baseline)."
        acc, base = m["Accuracy"], r["baseline"]["Accuracy"]
        if acc <= base + 0.02:
            return f"Accuracy ({acc:.1%}) is not meaningfully better than the naive baseline ({base:.1%}); this model should not be relied on."
        return f"Accuracy {acc:.1%} versus a naive baseline of {base:.1%}; macro F1 {m['F1 (macro)']:.2f}."

    def _compare_blocks(self, c: dict) -> list:
        reg = c["task"] == "regression"
        keys = ["R²", "RMSE", "MAE"] if reg else ["Accuracy", "F1 (macro)", "F1 (weighted)"]
        rows = []
        for r in sorted(c["results"], key=lambda x: (x.get("rank") is None, x.get("rank") or 99)):
            if r["status"] == "trained":
                rows.append([r.get("rank"), r["model"], "trained"] + [r["metrics"].get(k) for k in keys] + [r.get("train_score")])
            else:
                rows.append(["—", r["model"], "failed: " + str(r.get("error", ""))[:120]] + [None] * (len(keys) + 1))
        blocks = [self.H("Model comparison"), self.P(f"All models used the same split ({fmt(c['n_train'])} training / {fmt(c['n_test'])} test rows, random state {c['seed']}). Ranking uses the test-set {c['metric_label']} only."),
                  self.TABLE("model_comparison", "Model comparison (test set)", ["Rank", "Model", "Status"] + [f"{k} (test)" for k in keys] + [f"{'R²' if reg else 'Accuracy'} (train)"], rows)]
        if c.get("best"):
            blocks.append(self.P(f"Best on the test set: {c['best']['model']}. " + c["best"]["statement"]))
        if c.get("note"):
            blocks.append(self.NOTE(c["note"], "warn"))
        ok = [r for r in c["results"] if r["status"] == "trained" and r.get("score") is not None]
        if ok:
            with _MPL_LOCK:
                fig, ax = plt.subplots(figsize=(6.4, 3.2))
                ax.bar([r["model"].replace(" Regressor", "").replace(" Classifier", "") for r in ok], [r["score"] for r in ok], color="#5b5bd6")
                ax.set_ylabel(c["metric_label"]); ax.set_title(f"{c['metric_label']} by model (test set)"); ax.spines[["top", "right"]].set_visible(False)
                f = self.FIG("compare_chart", f"{c['metric_label']} by model", _png(fig), "Test-set score for each model on the same split.")
            if f:
                blocks.append(f)
        return blocks

    def _model_figs(self, r: dict) -> list:
        out = []
        with _MPL_LOCK:
            try:
                ch = r["charts"]
                if r["task"] == "regression":
                    pts = np.array(ch["actual_vs_pred"], dtype=float)
                    fig, ax = plt.subplots(figsize=(5.2, 4.4))
                    ax.scatter(pts[:, 0], pts[:, 1], s=12, alpha=.6, color="#5b5bd6")
                    lo, hi = pts.min(), pts.max(); ax.plot([lo, hi], [lo, hi], "--", color="#888")
                    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); ax.set_title("Actual vs predicted (test rows)"); ax.spines[["top", "right"]].set_visible(False)
                    out.append(self.FIG("avp", "Actual vs predicted", _png(fig), "Points near the dashed line are predicted well."))
                    h = ch["residuals"]
                    fig, ax = plt.subplots(figsize=(5.2, 3.6))
                    ax.bar(np.array(h["edges"][:-1]), h["counts"], width=np.diff(h["edges"]), align="edge", color="#2bb39b")
                    ax.set_xlabel("Error (actual − predicted)"); ax.set_ylabel("Rows"); ax.set_title("Residual distribution"); ax.spines[["top", "right"]].set_visible(False)
                    out.append(self.FIG("residuals", "Residual distribution", _png(fig), "Errors should be centred near zero without a strong skew."))
                else:
                    cm = np.array(ch["confusion"]["matrix"], dtype=float); labels = ch["confusion"]["labels"]
                    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
                    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * len(labels), 1 + 0.8 * len(labels)))
                    ax.imshow(pct, cmap="Purples", vmin=0, vmax=1)
                    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right"); ax.set_yticks(range(len(labels)), labels)
                    for i in range(len(labels)):
                        for j in range(len(labels)):
                            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", color="white" if pct[i, j] > .55 else "black")
                    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (test rows)")
                    out.append(self.FIG("confusion", "Confusion matrix", _png(fig), "Counts of test rows; shading is the share of each actual class."))
                imp = r["importance"]["items"][:12]
                fig, ax = plt.subplots(figsize=(6, 0.35 * len(imp) + 1.2))
                ax.barh([x["feature"] for x in imp][::-1], [x["importance"] * 100 for x in imp][::-1], color="#5b5bd6")
                ax.set_xlabel("% of model reliance"); ax.set_title("Feature importance (association, not causation)"); ax.spines[["top", "right"]].set_visible(False)
                out.append(self.FIG("importance", "Feature importance", _png(fig), "Model-specific; does not show that a feature causes the outcome."))
            except Exception:
                plt.close("all")
        return [o for o in out if o]

    # --- summary + conclusion
    def _facts(self) -> dict:
        s, p = self.s, self.p
        full, cmp_, summ = self._predictive_state()
        return {"p": p, "prep": s.prep_summary, "eda": s.eda, "an": s.analyst, "hist": s.history, "full": full, "cmp": cmp_, "summ": summ}

    def _sec_summary(self):
        f = self._facts(); p = f["p"]
        items = [f"Dataset “{self.cfg['dataset_name']}”: {fmt(p['row_count'])} rows × {fmt(p['col_count'])} columns; {fmt(p['total_missing_cells'])} missing cells ({p['missing_pct_overall']}%); "
                 + (f"{fmt(p['duplicate_count'])} duplicate rows." if p.get("duplicate_count") is not None else "duplicates not computed.")]
        if f["prep"]:
            b, a = f["prep"]["before"], f["prep"]["after"]
            items.append(f"Preprocessing was run: {', '.join(f['prep']['pipeline_log'].get('steps_executed', [])) or 'no steps recorded'}; rows {fmt(b['rows'])} → {fmt(a['rows'])}.")
        else:
            items.append("No preprocessing was run; findings describe the original data.")
        if f["eda"]:
            kf = f["eda"]["summary"].get("key_findings") or []
            items += [f"EDA: {x}" for x in kf[:2]]
            sc = f["eda"].get("strong_correlations") or []
            if sc:
                items.append(f"Strongest correlation: {sc[0]['column_a']} and {sc[0]['column_b']} (r = {sc[0]['correlation']}, {sc[0]['strength']}); correlation is not causation.")
            else:
                items.append("EDA found no column pair above the correlation threshold.")
        else:
            items.append("Exploratory data analysis was not run.")
        if f["an"]:
            h, r = f["an"]["health"], f["an"]["risks"]
            items.append(f"AI Data Analyst: data health {h['health_score']}/100 ({h['health_tier']}); data-quality risk level {r['risk_level']}; {len(f['an'].get('hypotheses') or [])} untested hypothesis(es) proposed.")
        else:
            items.append("The AI Data Analyst was not run.")
        if f["hist"]:
            items.append(f"{len(f['hist'])} natural-language question(s) asked ({sum(1 for h in f['hist'] if h.get('input_mode') == 'voice')} by voice).")
        if f["full"]:
            items.append(f"{f['full']['model']} predicting {f['full']['target']}: " + self._verdict(f["full"]))
        elif f["summ"]:
            items.append("Predictive result (limited detail): " + str(f["summ"].get("headline", "")))
        else:
            items.append("Predictive analytics was not performed.")
        blocks = [self.UL(items), self.H("Important limitations"), self.UL(self._limitations(f))]
        return blocks, "included", None

    def _limitations(self, f: dict) -> list:
        out = ["This report reflects only the analyses run in the current session and the data as uploaded; nothing here was estimated or filled in."]
        if self.s.chunked:
            out.append("The dataset was processed in chunks, so most analyses were unavailable.")
        if f["full"]:
            out.append("Model results come from a single random train/test split; they would change with a different split, features or settings.")
            if any(w.get("code") == "possible_leakage" for w in f["full"].get("warnings", [])):
                out.append("Possible target leakage was flagged for the model; its scores may be optimistic.")
        if f["an"] and f["an"].get("hypotheses"):
            out.append("Analyst hypotheses are untested ideas, not findings.")
        out.append("Associations and feature importance do not establish cause and effect.")
        return out

    def _sec_conclusion(self):
        f = self._facts(); p = f["p"]
        blocks = [self.H("Main findings")]
        main = [f"The dataset has {fmt(p['row_count'])} rows and {fmt(p['col_count'])} columns with {p['missing_pct_overall']}% missing cells."]
        if f["an"]:
            main.append(f"The AI Data Analyst rated data health {f['an']['health']['health_score']}/100 ({f['an']['health']['health_tier']}) with {f['an']['risks']['risk_level']} data-quality risk.")
        if f["eda"] and f["eda"].get("strong_correlations"):
            x = f["eda"]["strong_correlations"][0]; main.append(f"The strongest association found is between {x['column_a']} and {x['column_b']} (r = {x['correlation']}).")
        if f["full"]:
            main.append(self._verdict(f["full"]))
        blocks.append(self.UL(main))
        blocks.append(self.H("Practical implications"))
        impl = []
        if f["an"]:
            impl += list(f["an"]["risks"].get("recommendations") or [])[:3]
        if f["full"]:
            r = f["full"]
            weak = (r["task"] == "regression" and (r["metrics"].get("R²") or 0) < 0.3) or (r["task"] == "classification" and r["metrics"]["Accuracy"] <= r["baseline"]["Accuracy"] + 0.02)
            impl.append("The trained model does not beat a naive baseline on unseen data, so it should not be used for decisions with these inputs." if weak else
                        "The trained model predicts held-out rows better than a naive baseline; validate it on new data before relying on it.")
        blocks.append(self.UL(impl or ["No practical implications can be drawn without further analysis. This report makes no business recommendations."]))
        blocks.append(self.H("Limitations"))
        blocks.append(self.UL(self._limitations(f)))
        blocks.append(self.H("Recommendations for further analysis"))
        rec = []
        if not f["prep"]: rec.append("Run preprocessing (missing values, duplicates, outliers) before modelling.")
        if not f["eda"]: rec.append("Run exploratory data analysis to profile distributions and correlations.")
        if not f["an"]: rec.append("Run the AI Data Analyst for data-quality risks and testable hypotheses.")
        if not f["full"] and not f["summ"]: rec.append("Train and compare predictive models to see how predictable the target is.")
        if f["an"] and f["an"].get("hypotheses"): rec.append("Test the analyst's hypotheses with appropriate statistical methods before drawing conclusions.")
        if f["full"]: rec.append("Check the model on additional data and with cross-validation before relying on it.")
        blocks.append(self.UL(rec or ["All available analyses have been run; further work should focus on domain validation of the findings."]))
        return blocks, "included", None


def collect(s, raw_config: Any = None) -> dict:
    """Gather everything for a report from one session. Raises ValueError for an unusable dataset or invalid config."""
    if s.profile is None:
        raise ValueError("Upload a dataset first.")
    if not s.profile.get("row_count"):
        raise ValueError("The dataset has no rows, so there is nothing to report.")
    cfg = parse_config(raw_config, s.profile)
    c = Collector(s, cfg)
    secs = {sid: c.section(sid) for sid in SECTION_IDS if sid in cfg["sections"]}
    # tables that belong to deselected sections are not offered for CSV export
    keep = {"overview": {"dataset_columns"}, "preprocessing": {"preprocessing_comparison", "imputation_log"},
            "eda": {"descriptive_statistics", "numeric_outliers", "categorical_summary", "strong_correlations", "correlation_matrix", "missing_values"},
            "analyst": {"analyst_skewed", "analyst_hypotheses"}, "queries": {"queries"}, "predictive": {"model_metrics", "per_class", "feature_importance", "model_comparison"}}
    allowed = set().union(*(keep.get(sid, set()) for sid in cfg["sections"]))
    tables = {k: v for k, v in c.tables.items() if k in allowed}
    return {"config": cfg, "generated_at": datetime.now(), "sections": [secs[i] for i in SECTION_IDS if i in secs], "tables": tables,
            "warnings": c.warnings, "dataset": {"rows": s.profile["row_count"], "columns": s.profile["col_count"]}}


def summary(data: dict) -> dict:
    return {"sections": [{"id": s["id"], "title": s["title"], "status": s["status"], "reason": s["reason"]} for s in data["sections"]],
            "tables": [{"id": t["id"], "title": t["title"], "rows": len(t["rows"])} for t in data["tables"].values()],
            "warnings": data["warnings"], "generated_at": data["generated_at"].strftime("%d %b %Y, %H:%M"), "config": data["config"]}


# ------------------------------------------------------------------ HTML renderer
_E = lambda v: html.escape(str(v), quote=True)
CSS = """
body{font:15px/1.6 'Segoe UI',system-ui,-apple-system,sans-serif;color:#1b2230;max-width:920px;margin:0 auto;padding:32px 24px;background:#fff}
h1{font-size:30px;margin:6px 0 4px}h2{margin-top:38px;border-bottom:2px solid #5b5bd6;padding-bottom:6px;color:#3a3aa8;font-size:22px}
h3{margin:22px 0 6px;font-size:16px;color:#2a3150}.mut{color:#6b7385}.meta{color:#6b7385;font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:18px 0}.k{border:1px solid #e1e5ee;border-radius:10px;padding:10px 12px}
.k b{display:block;font-size:20px}.k span{font-size:11px;color:#6b7385;text-transform:uppercase;letter-spacing:.06em}
.toc{border:1px solid #e1e5ee;border-radius:10px;padding:10px 18px;background:#fafbfe}.toc a{color:#3a3aa8;text-decoration:none}.toc li{margin:3px 0}
.tw{overflow-x:auto}table.t{border-collapse:collapse;width:100%;font-size:12.5px;margin:6px 0 4px}.t th{background:#f1f3f9;text-align:left}.t th,.t td{padding:5px 8px;border-bottom:1px solid #e8ebf3;vertical-align:top;overflow-wrap:anywhere}
.t td.n{text-align:right;font-variant-numeric:tabular-nums}.cap{font-size:12px;color:#6b7385;margin:2px 0 14px}
.note{border-left:4px solid #5b5bd6;background:#f3f4fd;padding:8px 12px;border-radius:6px;margin:10px 0;font-size:14px}.note.warn{border-color:#d9822b;background:#fff6ec}
img.fig{max-width:100%;height:auto;border:1px solid #e8ebf3;border-radius:8px;display:block;margin:8px 0 2px}figure{margin:12px 0}figcaption{font-size:12px;color:#6b7385}
dl.kv{display:grid;grid-template-columns:minmax(120px,220px) 1fr;gap:4px 14px;margin:8px 0}dl.kv dt{color:#6b7385}dl.kv dd{margin:0;overflow-wrap:anywhere}
code{background:#f1f3f9;padding:1px 5px;border-radius:4px}footer{margin-top:44px;color:#6b7385;font-size:12px;border-top:1px solid #e8ebf3;padding-top:10px}
@media(max-width:560px){dl.kv{grid-template-columns:1fr}body{padding:18px 14px}}@media print{body{padding:0}h2{break-after:avoid}figure,table{break-inside:avoid}}
"""
CSP = "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"


def _h_table(b: dict) -> str:
    num = [any(isinstance(r[i], (int, float)) and not isinstance(r[i], bool) for r in b["rows"]) for i in range(len(b["columns"]))]
    head = "".join(f"<th>{_E(c)}</th>" for c in b["columns"])
    body = "".join("<tr>" + "".join(f"<td class='{'n' if num[i] else ''}'>{_E(fmt(v))}</td>" for i, v in enumerate(r)) + "</tr>" for r in b["rows"])
    more = f"<p class='cap'>Showing {len(b['rows'])} of {b['total']} rows. The CSV export contains every row.</p>" if b["total"] > len(b["rows"]) else ""
    return f"<h3 class='tt'>{_E(b['title'])}</h3><div class='tw'><table class='t'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{more}"


def _h_block(b: dict) -> str:
    t = b["t"]
    if t == "p": return f"<p>{_E(b['text'])}</p>" if b["text"] else ""
    if t == "h": return f"<h3>{_E(b['text'])}</h3>"
    if t == "ul": return "<ul>" + "".join(f"<li>{_E(i)}</li>" for i in b["items"]) + "</ul>"
    if t == "note": return f"<div class='note {'warn' if b['level'] == 'warn' else ''}'>{_E(b['text'])}</div>"
    if t == "kv": return "<dl class='kv'>" + "".join(f"<dt>{_E(k)}</dt><dd>{_E(v)}</dd>" for k, v in b["rows"]) + "</dl>"
    if t == "table": return _h_table(b)
    if t == "fig":
        return f"<figure><h3>{_E(b['title'])}</h3><img class='fig' alt='{_E(b['title'])}' src='data:image/png;base64,{base64.b64encode(b['png']).decode()}'><figcaption>{_E(b['caption'])}</figcaption></figure>"
    return ""


def render_html(data: dict) -> str:
    cfg, gen = data["config"], data["generated_at"]
    toc = "".join(f"<li><a href='#sec-{_E(s['id'])}'>{i}. {_E(s['title'])}</a>{'' if s['status'] == 'included' else ' <span class=mut>(not generated)</span>'}</li>" for i, s in enumerate(data["sections"], 1))
    secs = "".join(f"<h2 id='sec-{_E(s['id'])}'>{i}. {_E(s['title'])}</h2>" + "".join(_h_block(b) for b in s["blocks"]) for i, s in enumerate(data["sections"], 1))
    d = data["dataset"]
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta http-equiv='Content-Security-Policy' content=\"{CSP}\">"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{_E(cfg['title'])}</title><style>{CSS}</style></head><body>"
            f"<p class='meta'>DataPilot 3.0 · Automated analytics report · Generated {gen:%d %b %Y, %H:%M}" + (f" · Author: {_E(cfg['author'])}" if cfg["author"] else "") + "</p>"
            f"<h1>{_E(cfg['title'])}</h1><p class='mut'>Dataset: {_E(cfg['dataset_name'])}</p>" + (f"<p>{_E(cfg['description'])}</p>" if cfg["description"] else "") +
            f"<div class='kpis'><div class='k'><b>{fmt(d['rows'])}</b><span>Rows</span></div><div class='k'><b>{fmt(d['columns'])}</b><span>Columns</span></div></div>"
            f"<nav class='toc' aria-label='Contents'><b>Contents</b><ol>{toc}</ol></nav>{secs}"
            f"<footer>Generated deterministically from the analyses run in this session ({gen:%d %b %Y, %H:%M}). Correlation does not imply causation. Sections marked “not generated” were not run.</footer></body></html>")


def default_html(s) -> str:
    return render_html(collect(s, None))


# ------------------------------------------------------------------ PDF renderer (ReportLab)
def pdf_available() -> bool:
    try:
        import reportlab  # noqa: F401
        return True
    except Exception:
        return False


def render_pdf(data: dict) -> bytes:
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.platypus import BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.platypus.tableofcontents import TableOfContents
    except Exception as e:                                          # pragma: no cover - exercised only without reportlab
        raise RuntimeError("PDF export needs the 'reportlab' package. Run: pip install reportlab") from e
    from xml.sax.saxutils import escape as xesc

    ttf = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
    base, bold = "Helvetica", "Helvetica-Bold"
    try:
        for n, f in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf")):
            if n not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(n, os.path.join(ttf, f)))
        pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")
        base, bold = "DV", "DV-B"
    except Exception:
        pass
    X = lambda v: xesc(str(v)).replace("\n", "<br/>")
    ink, accent, mut = colors.HexColor("#1b2230"), colors.HexColor("#3a3aa8"), colors.HexColor("#6b7385")
    st = {"body": ParagraphStyle("body", fontName=base, fontSize=9.5, leading=13.5, textColor=ink, alignment=TA_LEFT, spaceAfter=5),
          "h1": ParagraphStyle("h1", fontName=bold, fontSize=16, leading=20, textColor=accent, spaceBefore=14, spaceAfter=8, keepWithNext=1),
          "h2": ParagraphStyle("h2", fontName=bold, fontSize=11.5, leading=15, textColor=colors.HexColor("#2a3150"), spaceBefore=9, spaceAfter=4, keepWithNext=1),
          "li": ParagraphStyle("li", fontName=base, fontSize=9.5, leading=13, textColor=ink, leftIndent=14, bulletIndent=3, spaceAfter=2),
          "cell": ParagraphStyle("cell", fontName=base, fontSize=7.8, leading=9.6, textColor=ink), "cellb": ParagraphStyle("cellb", fontName=bold, fontSize=7.8, leading=9.6, textColor=ink),
          "cap": ParagraphStyle("cap", fontName=base, fontSize=8, leading=10, textColor=mut, spaceAfter=8), "note": ParagraphStyle("note", fontName=base, fontSize=9, leading=12.5, textColor=ink, leftIndent=8, borderPadding=5, backColor=colors.HexColor("#f3f4fd"), spaceBefore=3, spaceAfter=8),
          "warn": ParagraphStyle("warn", fontName=base, fontSize=9, leading=12.5, textColor=ink, leftIndent=8, borderPadding=5, backColor=colors.HexColor("#fff6ec"), spaceBefore=3, spaceAfter=8)}
    cfg, gen = data["config"], data["generated_at"]
    gen_s = f"{gen:%d %b %Y, %H:%M}"
    W, Hh = A4
    margin = 2 * cm

    class Doc(BaseDocTemplate):
        def afterFlowable(self, fl):
            if isinstance(fl, Paragraph) and fl.style.name == "h1":
                key = f"s{self.seq.nextf('toc')}"
                self.canv.bookmarkPage(key); self.canv.addOutlineEntry(fl.getPlainText(), key, 0, 0)
                self.notify("TOCEntry", (0, fl.getPlainText(), self.page, key))

    def chrome(canv, doc):
        canv.saveState()
        canv.setFont(base, 8); canv.setFillColor(mut)
        canv.drawString(margin, Hh - 1.2 * cm, ("DataPilot · " + cfg["title"])[:95])
        canv.setStrokeColor(colors.HexColor("#d7dbe8")); canv.line(margin, Hh - 1.4 * cm, W - margin, Hh - 1.4 * cm)
        canv.line(margin, 1.5 * cm, W - margin, 1.5 * cm)
        canv.drawString(margin, 1.0 * cm, f"Generated {gen_s}")
        canv.drawRightString(W - margin, 1.0 * cm, f"Page {canv.getPageNumber()}")
        canv.restoreState()

    buf = io.BytesIO()
    doc = Doc(buf, pagesize=A4, leftMargin=margin, rightMargin=margin, topMargin=2 * cm, bottomMargin=2 * cm, title=cfg["title"][:200], author=cfg["author"] or "DataPilot", creator="DataPilot 3.0", subject=f"Analytical report for {cfg['dataset_name']}"[:200])
    fw = W - 2 * margin
    cover = PageTemplate(id="cover", frames=[Frame(margin, 2 * cm, fw, Hh - 4 * cm, id="c")])
    body = PageTemplate(id="body", frames=[Frame(margin, 2 * cm, fw, Hh - 4 * cm, id="b")], onPage=chrome)
    doc.addPageTemplates([cover, body])
    from reportlab.platypus import NextPageTemplate

    S: list = [Spacer(1, 5 * cm), Paragraph(X("DataPilot 3.0 · Automated Analytics Report"), ParagraphStyle("k", fontName=base, fontSize=10, textColor=mut)), Spacer(1, 6),
               Paragraph(X(cfg["title"]), ParagraphStyle("t", fontName=bold, fontSize=26, leading=32, textColor=accent)), Spacer(1, 10),
               Paragraph(X("Dataset: " + cfg["dataset_name"]), ParagraphStyle("d", fontName=base, fontSize=13, leading=17, textColor=ink))]
    if cfg["description"]:
        S += [Spacer(1, 12), Paragraph(X(cfg["description"]), st["body"])]
    S += [Spacer(1, 1.2 * cm), Paragraph(X(f"{fmt(data['dataset']['rows'])} rows · {fmt(data['dataset']['columns'])} columns"), st["body"])]
    if cfg["author"]:
        S.append(Paragraph(X("Author: " + cfg["author"]), st["body"]))
    S += [Paragraph(X("Generated: " + gen_s), st["body"]), NextPageTemplate("body"), PageBreak()]
    toc = TableOfContents(); toc.levelStyles = [ParagraphStyle("toc", fontName=base, fontSize=10.5, leading=17, textColor=ink)]
    S += [Paragraph("Contents", ParagraphStyle("tt", fontName=bold, fontSize=16, textColor=accent, spaceAfter=10)), toc, PageBreak()]

    def table_flow(b):
        cols, rows = b["columns"], b["rows"]
        n = len(cols)
        cs = ParagraphStyle("c2", parent=st["cell"], fontSize=7.8 if n <= 6 else 6.8 if n <= 9 else 6, leading=9.6 if n <= 6 else 8.4 if n <= 9 else 7.4)
        cb = ParagraphStyle("cb2", parent=cs, fontName=bold)
        data_ = [[Paragraph(X(c), cb) for c in cols]] + [[Paragraph(X(fmt(v)), cs) for v in r] for r in rows]
        first = min(fw * 0.28, fw / n * 1.6) if n > 2 else fw * 0.4
        widths = [first] + [(fw - first) / (n - 1)] * (n - 1) if n > 1 else [fw]
        t = Table(data_, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f3f9")), ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#d7dbe8")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        out = [Paragraph(X(b["title"]), st["h2"]), t]
        out.append(Paragraph(X(f"Showing {len(rows)} of {b['total']} rows. The CSV export contains every row." if b["total"] > len(rows) else ""), st["cap"]))
        return out

    for i, sec in enumerate(data["sections"], 1):
        S.append(Paragraph(X(f"{i}. {sec['title']}"), st["h1"]))
        for b in sec["blocks"]:
            t = b["t"]
            if t == "p" and b["text"]: S.append(Paragraph(X(b["text"]), st["body"]))
            elif t == "h": S.append(Paragraph(X(b["text"]), st["h2"]))
            elif t == "ul": S += [Paragraph(X(x), st["li"], bulletText="•") for x in b["items"]]
            elif t == "note": S.append(Paragraph(X(b["text"]), st["warn" if b["level"] == "warn" else "note"]))
            elif t == "kv":
                rows = [[Paragraph(X(k), st["cellb"]), Paragraph(X(v), st["cell"])] for k, v in b["rows"]]
                kt = Table(rows, colWidths=[fw * 0.32, fw * 0.68]); kt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#e8ebf3")), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
                S += [kt, Spacer(1, 6)]
            elif t == "table": S += table_flow(b)
            elif t == "fig":
                from PIL import Image as PILImage
                with PILImage.open(io.BytesIO(b["png"])) as im:
                    w, h = im.size
                width = min(fw, w * 72 / 110 * 0.9); height = width * h / w
                if height > 12.5 * cm:
                    height = 12.5 * cm; width = height * w / h
                S.append(KeepTogether([Paragraph(X(b["title"]), st["h2"]), Image(io.BytesIO(b["png"]), width=width, height=height), Paragraph(X(b["caption"]), st["cap"])]))
        S.append(Spacer(1, 6))
    S.append(Paragraph(X(f"Generated deterministically from the analyses run in this session ({gen_s}). Correlation does not imply causation. Sections marked not generated were not run."), st["cap"]))
    doc.multiBuild(S)
    return buf.getvalue()


# ------------------------------------------------------------------ CSV renderer
def _csv_cell(v: Any) -> Any:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, str) and v[:1] in _FORMULA:
        return "'" + v                                       # neutralise spreadsheet formula injection
    return v


def render_csv(data: dict, table_id: Any) -> tuple[bytes, str]:
    """One table -> UTF-8 (with BOM, for Excel) CSV; table_id == 'all' -> zip of every table."""
    tables = data["tables"]
    if not tables:
        raise ValueError("There are no tables to export for the selected sections.")
    if table_id == "all":
        mem = io.BytesIO()
        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
            for t in tables.values():
                z.writestr(f"{safe_filename(t['id'], 'csv')}", _one_csv(t))
        return mem.getvalue(), "zip"
    if not isinstance(table_id, str) or table_id not in tables:
        raise ValueError("Unknown table. Choose one of: " + ", ".join(tables) + ", or 'all'.")
    return _one_csv(tables[table_id]), "csv"


def _one_csv(t: dict) -> bytes:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\r\n")
    w.writerow([_csv_cell(str(c)) for c in t["columns"]])
    for r in t["rows"]:
        w.writerow([_csv_cell(v) for v in r])
    return out.getvalue().encode("utf-8-sig")
