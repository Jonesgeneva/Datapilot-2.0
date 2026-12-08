"""DataPilot 2.0 — FastAPI backend. Wraps the analytics modules; serves the web UI from /web."""
from __future__ import annotations

import io
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from typing import Literal
from pydantic import BaseModel

from modules.ai_analyst import generate_ai_analyst_report
from modules.dataset_loader import (determine_processing_mode, get_dataset_metadata, load_dataset,
                                    load_large_dataset_in_chunks, profile_dataset, validate_uploaded_file)
from modules.eda import (analyze_categorical_columns, analyze_missing_patterns, analyze_numerical_features,
                         calculate_correlation_matrix, calculate_descriptive_statistics, detect_eda_column_types,
                         generate_eda_summary, identify_strong_correlations)
from modules.nl_query import execute_analytical_query, get_supported_question_examples, parse_nl_query
from modules.preprocessor import preprocess_dataset
from server import charts, predict, predictive, report, reportgen, voice
from server.serialize import clean, df_to_table
from utils.config import (DEFAULT_CHUNK_SIZE, DEFAULT_CORRELATION_METHOD, DEFAULT_CORRELATION_THRESHOLD,
                          MAX_IN_MEMORY_SIZE_MB, NL_QUERY_MAX_HISTORY, PREVIEW_ROW_LIMIT)

app = FastAPI(title="DataPilot 2.0", version="3.0")
DATA_DIR = ROOT / "data"
MAX_UPLOAD_MB = 200


@dataclass
class Session:
    raw: Optional[pd.DataFrame] = None
    profile: Optional[dict] = None
    prep: Optional[pd.DataFrame] = None
    prep_summary: Optional[dict] = None
    eda: Optional[dict] = None
    analyst: Optional[dict] = None
    prediction: Optional[dict] = None
    pred_full: Optional[dict] = None                # Phase 9: full result of the last Phase 8 training run (for the report)
    pred_compare: Optional[dict] = None             # Phase 9: last Phase 8 model comparison
    models: dict = field(default_factory=dict)      # Phase 8: trained models, in memory only (never pickled to disk)
    history: list = field(default_factory=list)

    @property
    def chunked(self) -> bool:
        return bool(self.profile) and self.profile["processing_mode"] == "Chunk-Based"

    def df(self, source: str = "auto") -> pd.DataFrame:
        if self.profile is None:
            raise HTTPException(409, "Upload a dataset first.")
        if self.chunked:
            raise HTTPException(409, "This dataset was streamed in chunks and is not held in memory. Raise the memory threshold to enable this feature.")
        if source == "raw":
            return self.raw
        if source == "clean":
            if self.prep is None:
                raise HTTPException(409, "Run preprocessing first.")
            return self.prep
        return self.prep if self.prep is not None else self.raw


SESSIONS: dict[str, Session] = {}


def S(sid: Optional[str]) -> Session:
    sid = sid or "default"
    if sid not in SESSIONS:
        if len(SESSIONS) > 50:
            SESSIONS.pop(next(iter(SESSIONS)))
        SESSIONS[sid] = Session()
    return SESSIONS[sid]


@app.middleware("http")
async def _sid_from_query(request, call_next):
    """Plain <a href> downloads can't send headers, so accept ?sid= as an alias for X-Session."""
    sid = request.query_params.get("sid")
    if sid and "x-session" not in request.headers:
        request.scope["headers"] = list(request.scope["headers"]) + [(b"x-session", sid.encode())]
    return await call_next(request)


@app.exception_handler(ValueError)
async def _value_error(_, exc: ValueError):
    return JSONResponse({"detail": str(exc)}, status_code=422)


# ---------------------------------------------------------------- dataset
def serialize_profile(p: dict, s: Session) -> dict:
    out = {k: v for k, v in p.items() if k not in ("preview_df", "missing_table")}
    out["preview"] = df_to_table(p["preview_df"])
    mt = p["missing_table"].drop(columns=["_pct_val"], errors="ignore").rename(columns={"Missing %": "Missing Pct"})
    mt["Missing Pct"] = p["missing_table"]["_pct_val"].round(2)
    out["missing_table"] = df_to_table(mt)
    out["has_clean"] = s.prep is not None
    out["has_eda"] = s.eda is not None
    out["has_analyst"] = s.analyst is not None
    out["chunked"] = s.chunked
    if s.raw is not None:
        out["columns_detail"] = charts.column_cards(s.raw, p)
    return clean(out)


def ingest(s: Session, buf: io.BytesIO, name: str, size: int, threshold: float, chunk: int) -> dict:
    ok, msg, _ = validate_uploaded_file(file_obj=buf, filename=name, file_size_bytes=size)
    if not ok:
        raise HTTPException(422, msg)
    mode = determine_processing_mode(file_size_bytes=size, threshold_mb=threshold)
    new = Session()
    if mode == "In-Memory":
        df, err = load_dataset(buf)
        if err:
            raise HTTPException(422, err)
        new.raw, new.profile = df, profile_dataset(df=df, dataset_name=name, file_size_bytes=size)
    else:
        prof, err = load_large_dataset_in_chunks(file_obj=buf, chunk_size=chunk, dataset_name=name, file_size_bytes=size)
        if err:
            raise HTTPException(422, err)
        new.profile = prof
    s.__dict__.update(new.__dict__)
    return serialize_profile(s.profile, s)


@app.post("/api/dataset/upload")
async def upload(file: UploadFile = File(...), threshold_mb: float = Form(MAX_IN_MEMORY_SIZE_MB),
                 chunk_size: int = Form(DEFAULT_CHUNK_SIZE), x_session: Optional[str] = Header(None)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB limit.")
    return ingest(S(x_session), io.BytesIO(data), file.filename or "upload.csv", len(data), threshold_mb, chunk_size)


@app.get("/api/samples")
def samples():
    return [{"file": f.name, "size_kb": round(f.stat().st_size / 1024, 1),
             "rows": sum(1 for _ in f.open("rb")) - 1} for f in sorted(DATA_DIR.glob("*.csv"))]


@app.post("/api/dataset/sample/{fname}")
def load_sample(fname: str, x_session: Optional[str] = Header(None)):
    f = (DATA_DIR / Path(fname).name)
    if not f.exists() or f.suffix != ".csv":
        raise HTTPException(404, "Unknown sample dataset.")
    b = f.read_bytes()
    return ingest(S(x_session), io.BytesIO(b), f.name, len(b), MAX_IN_MEMORY_SIZE_MB, DEFAULT_CHUNK_SIZE)


@app.get("/api/dataset")
def dataset(x_session: Optional[str] = Header(None)):
    s = S(x_session)
    return {"loaded": s.profile is not None, "profile": serialize_profile(s.profile, s) if s.profile else None,
            "history": clean(s.history)}


@app.post("/api/dataset/reset")
def reset(x_session: Optional[str] = Header(None)):
    SESSIONS[x_session or "default"] = Session()
    return {"ok": True}


@app.get("/api/dataset/rows")
def rows(page: int = 1, size: int = 15, q: str = "", sort: str = "", desc: bool = False, source: str = "auto",
         x_session: Optional[str] = Header(None)):
    df = S(x_session).df(source)
    size = max(5, min(size, 100))
    if q:
        mask = df.astype(str).apply(lambda c: c.str.contains(q, case=False, regex=False)).any(axis=1)
        df = df[mask]
    if sort and sort in df.columns:
        df = df.sort_values(sort, ascending=not desc, na_position="last")
    total = len(df)
    page = max(1, min(page, max(1, -(-total // size))))
    t = df_to_table(df.iloc[(page - 1) * size: page * size])
    return {**t, "total": total, "page": page, "pages": max(1, -(-total // size))}


@app.get("/api/dataset/download")
def download(source: str = "auto", x_session: Optional[str] = Header(None)):
    s = S(x_session)
    df = s.df(source)
    name = reportgen.safe_filename(("preprocessed_" if df is s.prep else "") + s.profile["name"], "csv", "dataset")
    return Response(df.to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ---------------------------------------------------------------- preprocessing
class PrepCfg(BaseModel):
    handle_missing: bool = True
    num_missing_strategy: str = "median"
    cat_missing_strategy: str = "mode"
    remove_duplicates: bool = True
    detect_outliers: bool = True
    remove_outliers: bool = False
    encode_categorical: bool = False
    max_cardinality: int = 50
    scale_numerical: bool = False
    exclude_id_scaling: bool = True


@app.post("/api/preprocess")
def preprocess(cfg: PrepCfg, x_session: Optional[str] = Header(None)):
    s = S(x_session)
    df = s.df("raw")
    out, summ = preprocess_dataset(df, config=cfg.model_dump())
    s.prep, s.prep_summary = out, summ
    s.eda = s.analyst = s.prediction = s.pred_full = s.pred_compare = None  # downstream results are now stale
    return clean({"summary": summ, "preview": df_to_table(out.head(10)), "profile": serialize_profile(s.profile, s)})


# ---------------------------------------------------------------- EDA
class EdaReq(BaseModel):
    method: str = DEFAULT_CORRELATION_METHOD
    threshold: float = DEFAULT_CORRELATION_THRESHOLD


@app.post("/api/eda")
def eda(req: EdaReq, x_session: Optional[str] = Header(None)):
    s = S(x_session)
    df = s.df()
    ct = detect_eda_column_types(df)
    desc = calculate_descriptive_statistics(df, ct)
    cat = analyze_categorical_columns(df, ct)
    num = analyze_numerical_features(df, ct)
    corr = calculate_correlation_matrix(df, ct, method=req.method)
    pairs = identify_strong_correlations(corr["corr_matrix"], threshold=req.threshold)
    miss = analyze_missing_patterns(df)
    summ = generate_eda_summary(df, ct, desc, cat, num, pairs, miss)
    s.eda = {"col_types": ct, "desc_stats": desc, "cat_analysis": cat, "num_analysis": num, "corr_result": corr,
             "strong_correlations": pairs, "missing_patterns": miss, "summary": summ,
             "corr_method": req.method, "corr_threshold": req.threshold}
    s.analyst = None
    cm = corr["corr_matrix"]
    top = {c: [{"value": str(k), "count": int(v), "pct": round(v / len(df) * 100, 2)} for k, v in vc.items()]
           for c, vc in cat["top_values"].items()}
    return clean({
        "source": "preprocessed" if s.prep is not None else "raw", "shape": df.shape,
        "summary": summ, "col_types": ct,
        "desc": df_to_table(desc["summary_df"], index=True), "skewed": desc["skewed_columns"],
        "cat": df_to_table(cat["cardinality_df"], index=True), "top_values": top,
        "outliers": df_to_table(num["outlier_df"], index=True),
        "corr": {"labels": cm.columns.tolist(), "matrix": cm.values.round(4), "method": req.method,
                 "excluded": corr["excluded_columns"]} if not cm.empty else None,
        "pairs": pairs, "threshold": req.threshold,
        "missing": {k: v for k, v in miss.items() if k != "missing_df"},
        "missing_table": df_to_table(miss["missing_df"], index=True) if "missing_df" in miss else None,
    })


# ---------------------------------------------------------------- charts
class ChartReq(BaseModel):
    type: str
    col: Optional[str] = None
    bins: int = 20
    kde: bool = True
    group: Optional[str] = None
    x: Optional[str] = None
    y: Optional[str] = None
    hue: Optional[str] = None
    method: str = "pearson"
    max_categories: int = 20
    c1: Optional[str] = None
    c2: Optional[str] = None
    source: str = "auto"


@app.post("/api/chart")
def chart(req: ChartReq, x_session: Optional[str] = Header(None)):
    s = S(x_session)
    df = s.df(req.source)
    for c in (req.col, req.group, req.x, req.y, req.hue, req.c1, req.c2):
        if c and c not in df.columns:
            raise HTTPException(422, f"Column '{c}' is not in the selected dataset.")
    try:
        return charts.build(df, req.model_dump())
    except KeyError as e:
        raise HTTPException(422, f"Missing parameter {e}.")


# ---------------------------------------------------------------- analyst
@app.post("/api/analyst")
def analyst(x_session: Optional[str] = Header(None)):
    s = S(x_session)
    if s.profile is None:
        raise HTTPException(409, "Upload a dataset first.")
    s.analyst = generate_ai_analyst_report(profile=s.profile, prep_summary=s.prep_summary, eda_results=s.eda)
    return clean({**s.analyst, "used_eda": s.eda is not None})


@app.get("/api/analyst/report.md")
def analyst_md(x_session: Optional[str] = Header(None)):
    s = S(x_session)
    if not s.analyst:
        raise HTTPException(409, "Generate the analyst report first.")
    return Response(s.analyst["markdown_report"], media_type="text/markdown",
                    headers={"Content-Disposition": f'attachment; filename="{reportgen.safe_filename("DataPilot_Analyst_Report_" + str(s.analyst["dataset_name"]), "md")}"'})


# ---------------------------------------------------------------- natural-language query
class QueryReq(BaseModel):
    query: str
    input_mode: Literal["text", "voice"] = "text"   # Phase 7: how the question was entered (audio never reaches the server)
    lang: Optional[str] = None                       # Phase 7: recognition language for voice questions, e.g. "ta-IN"


@app.get("/api/query/examples")
def examples(x_session: Optional[str] = Header(None)):
    s = S(x_session)
    if s.profile is None:
        return []
    return get_supported_question_examples(list(s.df().columns) if not s.chunked else s.profile["columns"])


@app.post("/api/query")
def query(req: QueryReq, x_session: Optional[str] = Header(None)):
    s = S(x_session)
    if s.profile is None:
        raise HTTPException(409, "Upload a dataset first.")
    q = voice.clean_query_text(req.query)
    lang = voice.clean_lang(req.lang)
    df = None if s.chunked else s.df()
    cols = list(df.columns) if df is not None else s.profile["columns"]
    intent = parse_nl_query(q, cols)
    res = execute_analytical_query(intent=intent, df=df, eda_results=s.eda, profile=s.profile)
    item = {"query": q, "intent": intent.intent_id, "status": res.status, "answer": res.headline_answer,
            "operation": res.operation_performed, "confidence": intent.confidence,
            "input_mode": req.input_mode, "lang": lang}
    note = voice.advisory(req.input_mode, lang, res.status)
    s.history.insert(0, item)
    del s.history[NL_QUERY_MAX_HISTORY:]
    return clean({**item, "column": res.column_used, "records": res.records_evaluated, "missing_excluded": res.missing_excluded,
                  "notes": list(res.advisory_notes) + ([note] if note else []), "data": res.detailed_data})


# ---------------------------------------------------------------- predictive lab
class PredReq(BaseModel):
    target: str
    model: str = "random_forest"
    task: str = "auto"
    test_size: float = 0.2


@app.get("/api/predict/targets")
def pred_targets(x_session: Optional[str] = Header(None)):
    return predict.suggest_targets(S(x_session).df())


@app.post("/api/predict")
def pred(req: PredReq, x_session: Optional[str] = Header(None)):
    s = S(x_session)
    if req.model not in predict.MODELS:
        raise HTTPException(422, "Unknown model.")
    s.prediction = predict.run(s.df(), req.target, req.model, req.task, min(max(req.test_size, .1), .5))
    return s.prediction


# ---------------------------------------------------------------- Phase 8: predictive analytics
CHUNK_MSG = ("Predictive modelling needs the dataset held in memory. This dataset was streamed in chunks, and training on chunked data is not implemented. "
             "Re-upload it with a higher memory threshold (if your computer has enough RAM) or upload a smaller sample of the rows.")
log = logging.getLogger("datapilot.predictive")


def _frame(s: Session):
    if s.profile is None:
        raise HTTPException(409, "Upload a dataset first.")
    if s.chunked:
        raise HTTPException(409, CHUNK_MSG)
    return s.df(), ("cleaned dataset" if s.prep is not None else "original dataset")


def _guard(fn):
    """Run an engine call; ValueError -> 422 (global handler), unknown id -> 404, anything else -> generic 500 (no internals leaked)."""
    try:
        return fn()
    except (ValueError, HTTPException):
        raise
    except LookupError as e:
        raise HTTPException(404, str(e))
    except Exception:
        log.exception("predictive analytics failure")
        raise HTTPException(500, "Predictive analytics failed unexpectedly. Check the server log for details.")


class TargetReq(BaseModel):
    target: Any = None


class PredictiveReq(BaseModel):
    target: Any = None
    features: Any = None
    task: Any = None
    model: Any = None
    models: Any = None
    metric: Any = None
    test_size: Any = 0.2
    seed: Any = predictive.DEFAULT_SEED
    params: Any = None
    drop_duplicates: bool = True


class PredictiveValuesReq(BaseModel):
    model_id: Any = None
    values: Any = None


@app.get("/api/predictive/overview")
def predictive_overview(x_session: Optional[str] = Header(None)):
    s = S(x_session)
    df, src = _frame(s)
    return clean({**predictive.overview(df, src), "trained_models": [m.summary() for m in s.models.values()]})


@app.post("/api/predictive/detect-task")
def predictive_detect(req: TargetReq, x_session: Optional[str] = Header(None)):
    df, _ = _frame(S(x_session))
    if not isinstance(req.target, str) or req.target not in df.columns:
        raise ValueError(f"Target column '{req.target}' does not exist in the dataset.")
    return clean(_guard(lambda: predictive.detect_task(df[req.target])))


@app.post("/api/predictive/validate")
def predictive_validate(req: PredictiveReq, x_session: Optional[str] = Header(None)):
    df, _ = _frame(S(x_session))
    return clean(_guard(lambda: predictive.validate_request(df, req.target, req.features, req.task)))


@app.post("/api/predictive/train")
def predictive_train(req: PredictiveReq, x_session: Optional[str] = Header(None)):
    s = S(x_session)
    df, src = _frame(s)
    res = _guard(lambda: predictive.train(df, req.target, req.features, req.task, req.model, s.models, req.params, req.test_size, req.seed, req.drop_duplicates, src))
    s.prediction = predictive.report_summary(res)           # keeps the Report page (Phase 9 input) working
    s.pred_full = res
    return res


@app.post("/api/predictive/compare")
def predictive_compare(req: PredictiveReq, x_session: Optional[str] = Header(None)):
    s = S(x_session)
    df, src = _frame(s)
    res = _guard(lambda: predictive.compare(df, req.target, req.features, req.task, s.models, req.models, req.params, req.test_size, req.seed, req.metric, req.drop_duplicates, src))
    s.pred_compare = res
    return res


@app.post("/api/predictive/predict")
def predictive_predict(req: PredictiveValuesReq, x_session: Optional[str] = Header(None)):
    return _guard(lambda: predictive.predict(S(x_session).models, req.model_id, req.values))


@app.get("/api/predictive/models")
def predictive_models(x_session: Optional[str] = Header(None)):
    return clean({"models": [m.summary() for m in S(x_session).models.values()], "storage": "in memory for this browser session only; lost when the server restarts"})


@app.get("/api/predictive/models/{model_id}")
def predictive_model(model_id: str, x_session: Optional[str] = Header(None)):
    return _guard(lambda: predictive.model_info(predictive.get_record(S(x_session).models, model_id)))


@app.delete("/api/predictive/models/{model_id}")
def predictive_delete(model_id: str, x_session: Optional[str] = Header(None)):
    s = S(x_session)
    rec = _guard(lambda: predictive.get_record(s.models, model_id))
    s.models.pop(rec.id, None)
    return {"ok": True}


# ---------------------------------------------------------------- report (Phase 9)
# Reports are built on request from the caller's own in-memory session; nothing is stored. The session comes from the
# X-Session header only, so one browser can never read another's results.
class ReportReq(BaseModel):
    config: Optional[dict] = None
    table: Optional[str] = None             # CSV export: a table id or "all"


def _report_data(s: Session, config: Optional[dict]) -> dict:
    if s.profile is None:
        raise HTTPException(409, "Upload a dataset first.")
    return _guard(lambda: reportgen.collect(s, config))


def _download(content: bytes, media: str, name: str) -> Response:
    return Response(content, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"', "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})


@app.get("/api/report/options")
def report_options(x_session: Optional[str] = Header(None)):
    s = S(x_session)
    if s.profile is None:
        raise HTTPException(409, "Upload a dataset first.")
    avail = {"summary": True, "overview": True, "preprocessing": s.prep_summary is not None, "eda": s.eda is not None,
             "visuals": not s.chunked, "analyst": s.analyst is not None, "queries": bool(s.history),
             "predictive": bool(s.pred_full or s.pred_compare or s.prediction), "conclusion": True}
    return {"defaults": reportgen.default_config(s.profile), "limits": reportgen.LIMITS, "pdf": reportgen.pdf_available(),
            "sections": [{"id": i, "title": t, "available": avail[i]} for i, t in reportgen.SECTIONS]}


@app.post("/api/report/preview")
def report_preview(req: ReportReq, x_session: Optional[str] = Header(None)):
    data = _report_data(S(x_session), req.config)
    return {"html": reportgen.render_html(data), "summary": reportgen.summary(data)}


@app.post("/api/report/html")
def report_dl_html(req: ReportReq, x_session: Optional[str] = Header(None)):
    data = _report_data(S(x_session), req.config)
    name = reportgen.safe_filename(data["config"]["title"], "html")
    return _download(reportgen.render_html(data).encode("utf-8"), "text/html; charset=utf-8", name)


@app.post("/api/report/pdf")
def report_dl_pdf(req: ReportReq, x_session: Optional[str] = Header(None)):
    if not reportgen.pdf_available():
        raise HTTPException(501, "PDF export needs the 'reportlab' package. Run: pip install reportlab")
    data = _report_data(S(x_session), req.config)
    pdf = _guard(lambda: reportgen.render_pdf(data))
    return _download(pdf, "application/pdf", reportgen.safe_filename(data["config"]["title"], "pdf"))


@app.post("/api/report/csv")
def report_dl_csv(req: ReportReq, x_session: Optional[str] = Header(None)):
    data = _report_data(S(x_session), req.config)
    tid = req.table or "all"
    body, kind = _guard(lambda: reportgen.render_csv(data, tid))
    stem = data["config"]["title"] if tid == "all" else f"{data['config']['dataset_name']}_{tid}"
    return _download(body, "application/zip" if kind == "zip" else "text/csv; charset=utf-8", reportgen.safe_filename(stem, kind))


@app.get("/api/report.html")
def report_html(x_session: Optional[str] = Header(None), dl: int = 0):
    """Legacy route kept for compatibility: now rendered by the same escaped, CSP-protected generator."""
    s = S(x_session)
    if s.profile is None:
        raise HTTPException(409, "Upload a dataset first.")
    h = report.build(s)
    return HTMLResponse(h, headers={"Content-Disposition": 'attachment; filename="DataPilot_Report.html"', "X-Content-Type-Options": "nosniff"} if dl else {"X-Content-Type-Options": "nosniff"})


@app.get("/api/meta")
def meta():
    return {"version": "3.0", "memory_threshold_mb": MAX_IN_MEMORY_SIZE_MB, "chunk_size": DEFAULT_CHUNK_SIZE,
            "preview_rows": PREVIEW_ROW_LIMIT, "models": predict.MODELS}


# ---------------------------------------------------------------- static web UI
WEB = ROOT / "web"


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/", StaticFiles(directory=WEB), name="web")
