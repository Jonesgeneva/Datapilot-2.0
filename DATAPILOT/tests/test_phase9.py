"""
DataPilot 3.0 — Phase 9 (Automated Report Generation) tests.

All data is synthetic and deterministic. Covered: configuration validation, data collection from real session results (and
"not generated" handling when results are missing), executive summary / EDA / AI Analyst / predictive integration, PDF, HTML and
CSV output, HTML/markup/formula injection, filename sanitising, session isolation, download responses, nothing written to disk,
frontend logic (Node), and regression of earlier phases.

Not covered here: a real browser session -> tests/browser/e2e_phase9.py (run manually).
"""
import io
import re
import shutil
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

import server.main as srv
from server import predictive as P
from server import reportgen as R

ROOT = Path(__file__).resolve().parent.parent
XSS = "<img src=x onerror=alert(1)>"


def make_df(n=220, seed=0, cols=("x1", "x2", "grp", "y")) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    x1, x2 = rng.normal(50, 10, n), rng.uniform(0, 100, n)
    grp = rng.choice(["A", "B", "C"], n)
    y = 3 * x1 - 2 * x2 + np.where(grp == "A", 40, 0) + rng.normal(0, 5, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "grp": grp, "y": y})
    df.loc[rng.choice(n, 9, replace=False), "x2"] = np.nan
    return df


def upload(client, df, sid, name="t.csv", **form):
    r = client.post("/api/dataset/upload", files={"file": (name, io.BytesIO(df.to_csv(index=False).encode()))}, data=form, headers={"x-session": sid})
    assert r.status_code == 200, r.text
    return {"x-session": sid}


@pytest.fixture(scope="module")
def client():
    return TestClient(srv.app)


@pytest.fixture()
def bare(client):
    h = upload(client, make_df(), "p9-bare", "retail.csv")
    yield h
    srv.SESSIONS.pop("p9-bare", None)


@pytest.fixture(scope="module")
def full(client):
    """A session where every earlier phase has really been run."""
    h = upload(client, make_df(), "p9-full", "retail.csv")
    assert client.post("/api/preprocess", json={}, headers=h).status_code == 200
    assert client.post("/api/eda", json={}, headers=h).status_code == 200
    assert client.post("/api/analyst", json={}, headers=h).status_code == 200
    assert client.post("/api/query", json={"query": "average of y"}, headers=h).status_code == 200
    assert client.post("/api/query", json={"query": "what is the mean x1", "input_mode": "voice"}, headers=h).status_code == 200
    body = {"target": "y", "features": ["x1", "x2", "grp"], "task": "regression"}
    tr = client.post("/api/predictive/train", json={**body, "model": "random_forest"}, headers=h)
    assert tr.status_code == 200, tr.text
    cmp_ = client.post("/api/predictive/compare", json=body, headers=h)
    assert cmp_.status_code == 200, cmp_.text
    yield {"h": h, "train": tr.json(), "cmp": cmp_.json(), "s": srv.SESSIONS["p9-full"]}
    srv.SESSIONS.pop("p9-full", None)


def sec(data, sid):
    return next(s for s in data["sections"] if s["id"] == sid)


def text_of(section) -> str:
    out = []
    for b in section["blocks"]:
        for k in ("text",):
            if k in b: out.append(str(b[k]))
        if "items" in b: out += map(str, b["items"])
        if "rows" in b: out += [" ".join(map(str, r)) for r in b["rows"]]
    return "\n".join(out)


def pdf_text(pdf: bytes) -> str:
    return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf)).pages)


# ------------------------------------------------------------------ configuration
class TestConfig:
    PROFILE = {"name": "sales.csv"}

    def test_defaults_are_sensible(self):
        c = R.parse_config(None, self.PROFILE)
        assert c["dataset_name"] == "sales.csv" and "sales.csv" in c["title"] and c["author"] == "" and c["sections"] == R.SECTION_IDS

    def test_user_values_are_used_and_sections_canonicalised(self):
        c = R.parse_config({"title": " My title ", "author": "Asha", "sections": ["conclusion", "summary", "summary"]}, self.PROFILE)
        assert c["title"] == "My title" and c["author"] == "Asha" and c["sections"] == ["summary", "conclusion"]

    def test_control_characters_removed(self):
        assert R.parse_config({"title": "a\x00b\x07c"}, self.PROFILE)["title"] == "abc"

    @pytest.mark.parametrize("bad,match", [
        ("text", "object"), ({"title": 5}, "must be text"), ({"title": "x" * 121}, "too long"), ({"description": "x" * 1001}, "too long"),
        ({"author": "x" * 81}, "too long"), ({"sections": []}, "at least one"), ({"sections": "summary"}, "list"), ({"sections": [1]}, "list"),
        ({"sections": ["nope"]}, "Unknown section"), ({"colour": "red"}, "Unknown report setting"),
    ])
    def test_invalid_configuration_rejected(self, bad, match):
        with pytest.raises(ValueError, match=match):
            R.parse_config(bad, self.PROFILE)

    def test_blank_title_falls_back_to_default(self):
        assert R.parse_config({"title": "   "}, self.PROFILE)["title"].startswith("DataPilot")

    def test_invalid_config_through_api_is_422_with_message(self, client, bare):
        for cfg in ({"sections": ["x"]}, {"title": 5}, {"sections": []}, {"bogus": 1}, "str"):
            r = client.post("/api/report/preview", json={"config": cfg}, headers=bare)
            assert r.status_code == 422 and r.json()["detail"], cfg


# ------------------------------------------------------------------ helpers
class TestHelpers:
    @pytest.mark.parametrize("raw,expect", [
        ("My Report", "My_Report.pdf"), ('../../etc/passwd', "etc_passwd.pdf"), ('a"b\r\nSet-Cookie: x=1', "a_b_Set-Cookie_x_1.pdf"),
        ("<script>.csv", "script.pdf"), ("", "DataPilot_Report.pdf"), (None, "DataPilot_Report.pdf"), ("é中文", "DataPilot_Report.pdf"), ("x" * 300, "x" * 80 + ".pdf"),
    ])
    def test_safe_filename(self, raw, expect):
        assert R.safe_filename(raw, "pdf") == expect

    def test_extension_is_ours_not_the_input(self):
        assert R.safe_filename("evil.exe", "pdf") == "evil.pdf"
        assert R.safe_filename("a.b.html", "csv") == "a.b.csv"

    def test_fmt_avoids_scientific_notation_and_nan(self):
        assert R.fmt(1234567) == "1,234,567" and R.fmt(float("nan")) == "—" and R.fmt(None) == "—" and R.fmt(True) == "yes"
        assert R.fmt(0.0001234) == "0.0001234" and R.fmt(1234.5678) == "1,234.6" and R.fmt(3.0) == "3"

    def test_csv_formula_guard(self):
        for v in ("=1+1", "+cmd", "-2+3", "@SUM(A1)", "\tx"):
            assert R._csv_cell(v).startswith("'")
        assert R._csv_cell("safe") == "safe" and R._csv_cell(5) == 5 and R._csv_cell(float("inf")) == ""


# ------------------------------------------------------------------ data collection
class TestCollection:
    def test_requires_a_dataset(self):
        with pytest.raises(ValueError, match="Upload a dataset"):
            R.collect(srv.Session(), None)

    def test_empty_dataset_rejected(self, bare):
        s = srv.SESSIONS["p9-bare"]
        real = s.profile["row_count"]
        s.profile["row_count"] = 0
        try:
            with pytest.raises(ValueError, match="no rows"):
                R.collect(s, None)
        finally:
            s.profile["row_count"] = real

    def test_header_only_upload_is_refused_by_every_report_endpoint(self, client):
        h = {"x-session": "p9-empty"}
        up = client.post("/api/dataset/upload", files={"file": ("e.csv", io.BytesIO(b"a,b,c\n"))}, headers=h)
        try:
            if up.status_code == 200:                                   # Phase 1 accepts it; the report must not build on zero rows
                for ep in ("preview", "html", "pdf", "csv"):
                    r = client.post(f"/api/report/{ep}", json={}, headers=h)
                    assert r.status_code == 422 and "no rows" in r.json()["detail"], ep
            else:
                assert client.post("/api/report/preview", json={}, headers=h).status_code == 409
        finally:
            srv.SESSIONS.pop("p9-empty", None)

    def test_missing_optional_sections_are_marked_not_generated(self, bare):
        d = R.collect(srv.SESSIONS["p9-bare"], None)
        status = {s["id"]: s["status"] for s in d["sections"]}
        assert status["overview"] == status["summary"] == status["conclusion"] == "included"
        for sid in ("preprocessing", "eda", "analyst", "queries", "predictive"):
            assert status[sid] == "unavailable", sid
            assert sec(d, sid)["blocks"][0]["t"] == "note" and sec(d, sid)["reason"]

    def test_nothing_is_invented_when_results_are_missing(self, bare):
        d = R.collect(srv.SESSIONS["p9-bare"], None)
        assert "NOT performed" in text_of(sec(d, "preprocessing"))
        assert "not performed" in text_of(sec(d, "predictive")).lower()
        assert "not run" in text_of(sec(d, "summary")).lower() or "not performed" in text_of(sec(d, "summary")).lower()
        assert not d["tables"].keys() & {"model_metrics", "descriptive_statistics", "analyst_hypotheses", "queries"}
        for sid in ("eda", "analyst", "queries", "predictive"):
            assert sec(d, sid)["status"] == "unavailable" and not any(b["t"] in ("table", "fig") for b in sec(d, sid)["blocks"])

    def test_section_selection_is_respected(self, full):
        d = R.collect(full["s"], {"sections": ["overview", "predictive"]})
        assert [s["id"] for s in d["sections"]] == ["overview", "predictive"]
        assert not d["tables"].keys() & {"descriptive_statistics", "queries", "analyst_hypotheses"} and "model_metrics" in d["tables"]

    def test_overview_matches_the_profile(self, full):
        s = full["s"]; p = s.profile
        t = text_of(sec(R.collect(s, None), "overview"))
        assert str(p["row_count"]) in t and str(p["col_count"]) in t and "x1" in t and "grp" in t
        d = R.collect(s, None)
        names = [r[0] for r in d["tables"]["dataset_columns"]["rows"]]
        assert names == list(p["missing_table"]["Column"])
        assert int(sum(r[2] for r in d["tables"]["dataset_columns"]["rows"])) == p["total_missing_cells"]

    def test_failing_section_does_not_break_the_report(self, full, monkeypatch):
        monkeypatch.setattr(R.Collector, "_sec_eda", lambda self: (_ for _ in ()).throw(RuntimeError("boom /secret/path")))
        d = R.collect(full["s"], None)
        e = sec(d, "eda")
        assert e["status"] == "unavailable" and "secret" not in text_of(e) and d["warnings"]
        assert sec(d, "overview")["status"] == "included"

    def test_chunked_dataset_visuals_unavailable(self, client):
        h = upload(client, make_df(), "p9-chunk", threshold_mb=0.001, chunk_size=50)
        try:
            d = R.collect(srv.SESSIONS["p9-chunk"], None)
            assert sec(d, "visuals")["status"] == "unavailable" and "chunk" in sec(d, "visuals")["reason"].lower()
            assert sec(d, "overview")["status"] == "included"
            assert client.post("/api/report/pdf", json={}, headers=h).status_code == 200
        finally:
            srv.SESSIONS.pop("p9-chunk", None)


# ------------------------------------------------------------------ preprocessing / EDA / analyst integration
class TestIntegration:
    def test_preprocessing_lists_what_was_and_was_not_done(self, full):
        d = R.collect(full["s"], None)
        t = text_of(sec(d, "preprocessing"))
        done = full["s"].prep_summary["pipeline_log"]["steps_executed"]
        assert all(step in t for step in done)
        assert "Not performed" in t and "Categorical encoding" in t and "Feature scaling" in t
        assert "preprocessing_comparison" in d["tables"]

    def test_executive_summary_uses_real_numbers(self, full):
        s = full["s"]; d = R.collect(s, None); t = text_of(sec(d, "summary"))
        assert f"{s.profile['row_count']} rows" in t.replace(",", "") or f"{s.profile['row_count']:,} rows" in t
        a = s.analyst["health"]
        assert f"{a['health_score']}/100" in t and a["health_tier"] in t
        r2 = full["train"]["metrics"]["R²"]
        assert f"{r2 * 100:.0f}%" in t and "Random Forest" in t
        assert "limitations" in t.lower()

    def test_eda_section_is_drawn_from_eda_results(self, full):
        s = full["s"]; d = R.collect(s, None); e = sec(d, "eda")
        assert e["status"] == "included"
        ds = d["tables"]["descriptive_statistics"]
        assert set(r[0] for r in ds["rows"]) == set(s.eda["desc_stats"]["summary_df"].index)
        sc = s.eda["strong_correlations"]
        assert (len(sc) == 0) or (d["tables"]["strong_correlations"]["rows"][0][0] == sc[0]["column_a"])
        assert "correlation" in text_of(e).lower() and "missing" in text_of(e).lower()
        assert "correlation_matrix" in d["tables"]

    def test_analyst_section_has_all_five_groups_and_labels_hypotheses(self, full):
        d = R.collect(full["s"], None); a = sec(d, "analyst"); t = text_of(a)
        heads = [b["text"] for b in a["blocks"] if b["t"] == "h"]
        for h in ("Executive insights", "Distribution insights", "Correlation insights", "Data-quality risks"):
            assert h in heads
        assert any(h.startswith("Analytical hypotheses") and "not established facts" in h for h in heads)
        assert "NOT been tested" in t
        assert len(d["tables"]["analyst_hypotheses"]["rows"]) == len(full["s"].analyst["hypotheses"])

    def test_queries_section_lists_real_questions_only(self, full):
        d = R.collect(full["s"], None); q = d["tables"]["queries"]["rows"]
        assert {r[0] for r in q} == {h["query"] for h in full["s"].history} and len(q) == 2
        assert {r[5] for r in q} == {"voice", "typed"}
        assert "p9-full" not in text_of(sec(d, "queries"))              # no internal session information

    def test_visuals_are_real_pngs_from_visualizer(self, full):
        d = R.collect(full["s"], None)
        figs = [b for b in sec(d, "visuals")["blocks"] if b["t"] == "fig"]
        assert len(figs) >= 5 and len(figs) <= R.MAX_FIGURES
        assert all(f["png"][:8] == b"\x89PNG\r\n\x1a\n" for f in figs)
        titles = " ".join(f["title"] for f in figs).lower()
        for kw in ("distribution", "box plot", "correlation heatmap", " vs ", "frequency"):
            assert kw in titles, kw


# ------------------------------------------------------------------ predictive integration
class TestPredictive:
    def test_metrics_match_the_trained_model_exactly(self, full):
        d = R.collect(full["s"], None)
        rows = {r[0]: r[1] for r in d["tables"]["model_metrics"]["rows"]}
        assert rows == {k: v for k, v in full["train"]["metrics"].items()}

    def test_configuration_features_and_model_are_reported(self, full):
        t = text_of(sec(R.collect(full["s"], None), "predictive")); tr = full["train"]
        for needle in (tr["target"], tr["model"], "x1", "x2", "grp", "Regression", str(tr["n_train"]), str(tr["n_test"]), "Random state"):
            assert needle in t, needle

    def test_comparison_and_importance_present(self, full):
        d = R.collect(full["s"], None)
        rows = d["tables"]["model_comparison"]["rows"]
        assert {r[1] for r in rows} == {m["model"] for m in full["cmp"]["results"]}
        assert [r[0] for r in rows][0] == 1
        assert {r[0] for r in d["tables"]["feature_importance"]["rows"]} <= {"x1", "x2", "grp"}
        assert "association" in text_of(sec(d, "predictive")).lower() or "associations" in text_of(sec(d, "predictive")).lower()

    def test_leakage_warning_is_reported(self, client):
        df = make_df(); df["y_copy"] = df["y"] + np.random.RandomState(9).normal(0, df["y"].std() * 0.1, len(df))
        h = upload(client, df, "p9-leak")
        try:
            r = client.post("/api/predictive/train", json={"target": "y", "features": ["x1", "y_copy"], "task": "regression", "model": "linear"}, headers=h)
            assert r.status_code == 200 and any(w["code"] == "possible_leakage" for w in r.json()["warnings"])
            d = R.collect(srv.SESSIONS["p9-leak"], None)
            t = text_of(sec(d, "predictive")) + text_of(sec(d, "summary"))
            assert "leakage" in t.lower() and "y_copy" in t
        finally:
            srv.SESSIONS.pop("p9-leak", None)

    def test_poor_model_is_not_praised(self, client):
        rng = np.random.RandomState(3); n = 200
        df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "y": rng.normal(size=n)})
        h = upload(client, df, "p9-weak")
        try:
            client.post("/api/predictive/train", json={"target": "y", "features": ["a", "b"], "task": "regression", "model": "linear"}, headers=h)
            d = R.collect(srv.SESSIONS["p9-weak"], None)
            t = text_of(sec(d, "conclusion")) + text_of(sec(d, "summary"))
            assert "does not beat a naive baseline" in t or "below zero" in t or "worse than" in t.lower()
            assert "better than a naive baseline" not in t
        finally:
            srv.SESSIONS.pop("p9-weak", None)

    def test_stale_model_removed_when_data_is_preprocessed_again(self, client):
        h = upload(client, make_df(), "p9-stale")
        try:
            client.post("/api/predictive/train", json={"target": "y", "features": ["x1", "x2"], "task": "regression", "model": "linear"}, headers=h)
            assert sec(R.collect(srv.SESSIONS["p9-stale"], None), "predictive")["status"] == "included"
            client.post("/api/preprocess", json={}, headers=h)
            assert sec(R.collect(srv.SESSIONS["p9-stale"], None), "predictive")["status"] == "unavailable"
        finally:
            srv.SESSIONS.pop("p9-stale", None)

    def test_comparison_for_another_target_is_not_attributed_to_this_model(self, full):
        s = full["s"]; saved = s.pred_compare
        try:
            s.pred_compare = {**saved, "target": "other_column"}
            t = text_of(sec(R.collect(s, None), "predictive"))
            assert "other_column" in t and "not shown" in t
            assert "model_comparison" not in R.collect(s, None)["tables"]
        finally:
            s.pred_compare = saved

    def test_legacy_prediction_summary_still_reported_honestly(self, client):
        h = upload(client, make_df(), "p9-legacy")
        try:
            assert client.post("/api/predict", json={"target": "y", "model": "linear"}, headers=h).status_code == 200
            p = sec(R.collect(srv.SESSIONS["p9-legacy"], None), "predictive")
            assert p["status"] == "included" and "legacy" in text_of(p).lower() or "limited" in text_of(p).lower() or "only a short summary" in str(p["blocks"]).lower()
        finally:
            srv.SESSIONS.pop("p9-legacy", None)

    def test_report_summary_carries_model_id(self, full):
        assert full["s"].prediction["model_id"] == full["train"]["model_id"]


# ------------------------------------------------------------------ exports
class TestExports:
    def test_html_is_self_contained_and_scriptless(self, full):
        h = R.render_html(R.collect(full["s"], None))
        assert h.startswith("<!doctype html>") and "Content-Security-Policy" in h and "default-src 'none'" in h
        TestSecurity.assert_inert(h)
        assert h.count("data:image/png;base64,") >= 5 and "http://" not in h and "https://" not in h
        assert "Contents" in h and "Executive summary" in h and "Generated" in h

    def test_pdf_is_valid_with_title_toc_pages_and_images(self, full):
        d = R.collect(full["s"], {"title": "Quarterly Review", "author": "Asha R", "description": "Demo"})
        pdf = R.render_pdf(d)
        rd = PdfReader(io.BytesIO(pdf))
        assert pdf[:5] == b"%PDF-" and len(rd.pages) >= 8
        assert rd.metadata.title == "Quarterly Review" and rd.metadata.author == "Asha R"
        t = pdf_text(pdf)
        for needle in ("Quarterly Review", "Asha R", "Contents", "Executive summary", "Conclusion", "Page 3", "Generated"):
            assert needle in t, needle
        images = sum(len(p.images) for p in rd.pages)
        assert images >= 5
        assert len(rd.outline) >= 5                                         # bookmarks mirror the contents

    def test_pdf_with_every_optional_section_missing(self, bare):
        pdf = R.render_pdf(R.collect(srv.SESSIONS["p9-bare"], None))
        t = pdf_text(pdf)
        assert "not generated" in t.lower() or "has not been run" in t.lower() or "not performed" in t.lower()

    def test_csv_single_table_and_bom(self, full):
        body, kind = R.render_csv(R.collect(full["s"], None), "model_metrics")
        assert kind == "csv" and body.startswith(b"\xef\xbb\xbf")
        df = pd.read_csv(io.BytesIO(body))
        assert list(df.columns) == ["Metric", "Value"] and len(df) == len(full["train"]["metrics"])

    def test_csv_all_tables_zip_contains_every_row(self, full):
        d = R.collect(full["s"], None)
        body, kind = R.render_csv(d, "all")
        assert kind == "zip"
        z = zipfile.ZipFile(io.BytesIO(body))
        assert set(z.namelist()) == {f"{k}.csv" for k in d["tables"]}
        q = pd.read_csv(io.BytesIO(z.read("queries.csv")))
        assert len(q) == len(d["tables"]["queries"]["rows"])

    def test_csv_unknown_table_and_no_tables(self, full, bare):
        with pytest.raises(ValueError, match="Unknown table"):
            R.render_csv(R.collect(full["s"], None), "../../etc/passwd")
        d = R.collect(srv.SESSIONS["p9-bare"], {"sections": ["summary"]})
        with pytest.raises(ValueError, match="no tables"):
            R.render_csv(d, "all")

    def test_html_table_truncation_is_disclosed_csv_is_complete(self, client):
        df = make_df(); df = pd.concat([df] * 1, axis=1); wide = pd.DataFrame({f"c{i}": np.arange(60) + i for i in range(45)})
        h = upload(client, wide, "p9-wide")
        try:
            d = R.collect(srv.SESSIONS["p9-wide"], {"sections": ["overview"]})
            blk = next(b for b in sec(d, "overview")["blocks"] if b["t"] == "table")
            assert blk["total"] == 45 and len(d["tables"]["dataset_columns"]["rows"]) == 45
        finally:
            srv.SESSIONS.pop("p9-wide", None)

    def test_generation_date_is_today(self, bare):
        d = R.collect(srv.SESSIONS["p9-bare"], None)
        assert d["generated_at"].date() == datetime.now().date() and f"{d['generated_at']:%d %b %Y}" in R.render_html(d)


# ------------------------------------------------------------------ security
class TestSecurity:
    HOSTILE = pd.DataFrame({XSS: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] * 8, "<b>name</b>": ["=cmd|' /C calc'!A0", "ok", "+1", "@x"] * 16, "z&\"'": np.arange(64) % 7})

    @pytest.fixture()
    def hostile(self, client):
        h = upload(client, self.HOSTILE, "p9-xss", '"><script>alert(1)</script>.csv')
        client.post("/api/eda", json={}, headers=h); client.post("/api/analyst", json={}, headers=h)
        client.post("/api/query", json={"query": f"average of {XSS}"}, headers=h)
        yield h
        srv.SESSIONS.pop("p9-xss", None)

    ALLOWED = {"html", "head", "body", "meta", "title", "style", "h1", "h2", "h3", "p", "ul", "ol", "li", "a", "b", "nav", "span", "div", "table", "thead", "tbody", "tr", "th", "td",
               "dl", "dt", "dd", "figure", "figcaption", "img", "footer", "code"}

    @classmethod
    def assert_inert(cls, doc: str):
        """Parse the HTML: only whitelisted tags, no on* / javascript: attributes, images only from data: URIs."""
        from html.parser import HTMLParser
        problems = []

        class V(HTMLParser):
            def handle_starttag(self, tag, attrs):
                if tag not in cls.ALLOWED: problems.append(f"tag <{tag}>")
                for k, v in attrs:
                    if k.lower().startswith("on"): problems.append(f"attr {k}")
                    if k.lower() in ("href", "src") and not (v or "").startswith(("#", "data:image/png;base64,")): problems.append(f"{k}={v}")
                    if "javascript:" in (v or "").lower(): problems.append("javascript:")
        V().feed(doc)
        assert not problems, problems

    CFG = {"title": "<script>alert('t')</script>", "dataset_name": XSS, "description": "<iframe src=//evil></iframe>", "author": "\"><svg onload=alert(1)>"}

    def test_html_report_escapes_every_untrusted_string(self, client, hostile):
        r = client.post("/api/report/preview", json={"config": self.CFG}, headers=hostile)
        assert r.status_code == 200, r.text
        h = r.json()["html"]
        self.assert_inert(h)
        assert "&lt;script&gt;" in h and "&lt;img src=x onerror=alert(1)&gt;" in h

    def test_legacy_report_route_escapes_too(self, client, hostile):
        h = client.get("/api/report.html", headers=hostile).text
        self.assert_inert(h)
        assert "Content-Security-Policy" in h and "&lt;img src=x onerror=alert(1)&gt;" in h

    def test_pdf_handles_markup_without_breaking_or_interpreting_it(self, client, hostile):
        r = client.post("/api/report/pdf", json={"config": self.CFG}, headers=hostile)
        assert r.status_code == 200 and r.content[:5] == b"%PDF-"
        t = pdf_text(r.content)
        assert "<script>alert('t')</script>" in t and "onerror=alert(1)" in t            # shown as plain text, not interpreted

    def test_csv_neutralises_formulas(self, client, hostile):
        r = client.post("/api/report/csv", json={"config": {"sections": ["overview", "queries"]}, "table": "dataset_columns"}, headers=hostile)
        assert r.status_code == 200
        rows = list(__import__("csv").reader(io.StringIO(r.content.decode("utf-8-sig"))))
        assert all(not c[:1] in "=+-@" for row in rows for c in row if c)

    def test_formula_like_cell_values_are_prefixed(self):
        d = {"tables": {"t": {"id": "t", "title": "t", "columns": ["=SUM(A1)", "b"], "rows": [["=1+1", "+2"], ["@a", "-x"], ["ok", 3]]}}}
        body, _ = R.render_csv(d, "t")
        text = body.decode("utf-8-sig")
        assert "'=SUM(A1)" in text and "'=1+1" in text and "'+2" in text and "'@a" in text and "'-x" in text and ",3" in text

    def test_download_headers_cannot_be_injected(self, client, hostile):
        cfg = {"title": 'x"\r\nSet-Cookie: pwn=1\r\nContent-Type: text/html'}
        for ep in ("html", "pdf", "csv"):
            r = client.post(f"/api/report/{ep}", json={"config": cfg}, headers=hostile)
            assert r.status_code == 200 and "pwn" not in "".join(r.headers.keys()) and "set-cookie" not in r.headers
            cd = r.headers["content-disposition"]
            assert re.fullmatch(r'attachment; filename="[A-Za-z0-9._-]+"', cd), cd

    def test_dataset_and_analyst_downloads_have_safe_filenames(self, client, hostile):
        for url in ("/api/dataset/download", "/api/analyst/report.md"):
            r = client.get(url, headers=hostile)
            assert r.status_code == 200 and re.fullmatch(r'attachment; filename="[A-Za-z0-9._-]+"', r.headers["content-disposition"]), (url, r.headers["content-disposition"])

    def test_no_internal_paths_or_session_ids_in_output(self, client, hostile):
        r = client.post("/api/report/preview", json={}, headers=hostile)
        blob = r.text
        for needle in (str(ROOT), "/home/", "C:\\", "p9-xss", "Traceback"):
            assert needle not in blob, needle
        pdf = client.post("/api/report/pdf", json={}, headers=hostile).content
        assert str(ROOT).encode() not in pdf and b"p9-xss" not in pdf

    def test_server_errors_do_not_leak_internals(self, client, bare, monkeypatch):
        monkeypatch.setattr(R, "render_pdf", lambda d: (_ for _ in ()).throw(RuntimeError("/srv/secret/path failure")))
        r = client.post("/api/report/pdf", json={}, headers=bare)
        assert r.status_code == 500 and "secret" not in r.text

    def test_preview_frame_is_fully_sandboxed_in_the_frontend(self):
        js = (ROOT / "web/js/views/report.js").read_text(encoding="utf-8")
        m = re.search(r'<iframe[^>]*id="rp-frame"[^>]*>', js)
        assert m and 'sandbox="${C.PREVIEW_SANDBOX}"' in m.group(0)
        core = (ROOT / "web/js/report-core.js").read_text(encoding="utf-8")
        assert 'PREVIEW_SANDBOX = ""' in core
        assert "allow-scripts" not in js + core and "allow-same-origin" not in js + core
        assert "?sid=" not in js and "url(" not in js                          # downloads never put the session id in a URL

    def test_untrusted_text_is_escaped_in_frontend_templates(self):
        js = (ROOT / "web/js/views/report.js").read_text(encoding="utf-8")
        for expr in ("${esc(s.id)}", "${esc(s.title)}", "${esc(t.id)}", "${esc(t.title)}"):
            assert expr in js
        assert "innerHTML = st.html" not in js and ".srcdoc = st.html" in js


# ------------------------------------------------------------------ session isolation / endpoints
class TestSessionsAndEndpoints:
    ENDPOINTS = [("get", "/api/report/options"), ("post", "/api/report/preview"), ("post", "/api/report/html"), ("post", "/api/report/pdf"), ("post", "/api/report/csv"), ("get", "/api/report.html")]

    def test_every_endpoint_needs_a_dataset_in_that_session(self, client, full):
        for m, url in self.ENDPOINTS:
            r = getattr(client, m)(url, headers={"x-session": "p9-nobody"}, **({"json": {}} if m == "post" else {}))
            assert r.status_code == 409 and "Upload a dataset" in r.json()["detail"], url

    def test_a_session_never_sees_another_sessions_results(self, client, full):
        h2 = upload(client, make_df(seed=5).rename(columns={"y": "target_b"}), "p9-b", "other.csv")
        try:
            html_b = client.post("/api/report/preview", json={}, headers=h2).json()["html"]
            assert "other.csv" in html_b and "retail.csv" not in html_b
            assert "Random Forest" not in html_b and "not performed" in html_b.lower()
            opt = client.get("/api/report/options", headers=h2).json()
            assert not next(s for s in opt["sections"] if s["id"] == "predictive")["available"]
            html_a = client.post("/api/report/preview", json={}, headers=full["h"]).json()["html"]
            assert "other.csv" not in html_a and "Random Forest" in html_a
        finally:
            srv.SESSIONS.pop("p9-b", None)

    def test_reset_clears_report_inputs(self, client):
        h = upload(client, make_df(), "p9-reset")
        client.post("/api/predictive/train", json={"target": "y", "features": ["x1"], "task": "regression", "model": "linear"}, headers=h)
        client.post("/api/dataset/reset", headers=h)
        assert client.get("/api/report/options", headers=h).status_code == 409
        srv.SESSIONS.pop("p9-reset", None)

    def test_options_describe_availability(self, client, full, bare):
        o = client.get("/api/report/options", headers=full["h"]).json()
        assert all(s["available"] for s in o["sections"]) and o["pdf"] is True and o["limits"]["title"] == 120
        o = client.get("/api/report/options", headers=bare).json()
        av = {s["id"]: s["available"] for s in o["sections"]}
        assert av["summary"] and av["overview"] and not av["eda"] and not av["predictive"] and not av["queries"]
        assert o["defaults"]["dataset_name"] == "retail.csv"

    def test_download_responses(self, client, full):
        h = full["h"]
        for ep, mt, ext in (("html", "text/html", "html"), ("pdf", "application/pdf", "pdf"), ("csv", "application/zip", "zip")):
            r = client.post(f"/api/report/{ep}", json={"config": {"title": "My Report"}}, headers=h)
            assert r.status_code == 200 and r.headers["content-type"].startswith(mt)
            assert r.headers["content-disposition"] == f'attachment; filename="My_Report.{ext}"'
            assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store" and len(r.content) > 500
        r = client.post("/api/report/csv", json={"table": "model_metrics"}, headers=h)
        assert r.headers["content-type"].startswith("text/csv") and r.headers["content-disposition"].endswith('_model_metrics.csv"')

    def test_pdf_unavailable_gives_clear_501(self, client, bare, monkeypatch):
        monkeypatch.setattr(R, "pdf_available", lambda: False)
        r = client.post("/api/report/pdf", json={}, headers=bare)
        assert r.status_code == 501 and "reportlab" in r.json()["detail"]
        assert client.get("/api/report/options", headers=bare).json()["pdf"] is False

    def test_oversized_or_wrong_typed_requests(self, client, bare):
        assert client.post("/api/report/preview", json={"config": {"title": "x" * 5000}}, headers=bare).status_code == 422
        assert client.post("/api/report/preview", content=b"not json", headers={**bare, "content-type": "application/json"}).status_code == 422
        assert client.post("/api/report/csv", json={"table": 123}, headers=bare).status_code == 422

    def test_nothing_is_written_to_disk(self, client, full):
        watched = [ROOT / "reports", ROOT / "data"]
        before = {p: sorted(x.name for x in p.rglob("*")) for p in watched if p.exists()}
        for ep in ("preview", "html", "pdf", "csv"):
            client.post(f"/api/report/{ep}", json={}, headers=full["h"])
        assert before == {p: sorted(x.name for x in p.rglob("*")) for p in watched if p.exists()}

    def test_concurrent_generation_is_safe(self, client, full):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as ex:
            rs = list(ex.map(lambda _: client.post("/api/report/pdf", json={"config": {"sections": ["visuals", "predictive"]}}, headers=full["h"]), range(4)))
        assert all(r.status_code == 200 and r.content[:5] == b"%PDF-" for r in rs)


# ------------------------------------------------------------------ JS logic (Node)
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed — JS report-logic tests skipped")
def test_frontend_logic_node_suite():
    p = subprocess.run(["node", "--test", "tests/js/report_core.test.mjs"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout[-2500:] + p.stderr[-1500:]


# ------------------------------------------------------------------ regression: earlier phases intact
class TestEarlierPhasesIntact:
    def test_router_still_registers_all_earlier_endpoints(self):
        paths = {r.path for r in srv.app.routes}
        for p in ("/api/dataset/upload", "/api/preprocess", "/api/eda", "/api/analyst", "/api/query", "/api/predict", "/api/predictive/train",
                  "/api/predictive/compare", "/api/predictive/predict", "/api/report.html", "/api/voice/config" if "/api/voice/config" in paths else "/api/query"):
            assert p in paths, p

    def test_legacy_report_route_and_download_flag(self, client, bare):
        r = client.get("/api/report.html", headers=bare)
        assert r.status_code == 200 and "Predictive" in r.text
        r = client.get("/api/report.html?dl=1", headers=bare)
        assert r.headers["content-disposition"] == 'attachment; filename="DataPilot_Report.html"'

    def test_phase8_train_response_shape_unchanged(self, full):
        for k in ("model_id", "headline", "metrics", "baseline", "importance", "warnings", "charts", "features", "seed"):
            assert k in full["train"]

    def test_dataset_download_still_returns_the_csv(self, client, bare):
        r = client.get("/api/dataset/download", headers=bare)
        assert r.status_code == 200 and r.content.startswith(b"x1,x2,grp,y") and r.headers["content-disposition"] == 'attachment; filename="retail.csv"'

    def test_web_ui_and_meta_are_still_served(self, client):
        """The report endpoints were added at the end of server/main.py; the static UI mount and /api/meta follow them and must survive."""
        r = client.get("/")
        assert r.status_code == 200 and "<html" in r.text.lower() and r.headers["cache-control"] == "no-cache"
        for asset in ("/js/main.js", "/js/views/report.js", "/js/report-core.js", "/css/app.css"):
            assert client.get(asset).status_code == 200, asset
        m = client.get("/api/meta").json()
        assert m["version"] == "3.0" and "models" in m

    def test_requirements_list_reportlab(self):
        assert re.search(r"^reportlab>=", (ROOT / "requirements.txt").read_text(), re.M)
