"""
DataPilot 3.0 — Phase 7 (Voice Interaction) tests.

What is tested here
  * Backend: POST /api/query with voice-originated text (validation, forwarding to the Phase 6 engine, history tagging).
  * Voice logic written in JavaScript (web/js/voice-core.js) — executed with Node via tests/js/voice_core.test.mjs.
  * Cross-check: every normalised voice phrase in tests/fixtures/voice_phrases.json is parsed by the real Phase 6 engine.
  * Privacy: the server exposes no audio endpoint and writes nothing to disk when answering a query.
  * Regression: Phase 0–6 public APIs and the text-query response contract are unchanged.

What is NOT tested here (needs a real browser, microphone and speech service): see
docs/implementation/phase_7/MANUAL_TEST_CHECKLIST.md
"""
import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import server.main as srv
from modules.nl_query import parse_nl_query
from server import voice

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = json.loads((ROOT / "tests" / "fixtures" / "voice_phrases.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ fixtures
def _dataset_csv() -> bytes:
    rng = np.random.RandomState(3)
    n = 80
    df = pd.DataFrame({
        "order_id": np.arange(1, n + 1),
        "region": rng.choice(["North", "South", "East", "West"], n),
        "category": rng.choice(["A", "B", "C"], n),
        "quantity": rng.randint(1, 12, n),
        "unit_price": np.round(rng.uniform(5, 400, n), 2),
        "discount_pct": np.round(rng.choice([0, .05, .1, .2], n), 2),
        "customer_age": rng.randint(18, 80, n).astype(float),
        "sales_amount": np.round(rng.uniform(20, 900, n), 2),
        "shipping_days": rng.randint(1, 10, n),
        "profit": np.round(rng.normal(100, 50, n), 2),
        "is_returned": rng.rand(n) < 0.1,
    })
    df.loc[3, "customer_age"] = np.nan
    return df.to_csv(index=False).encode()


@pytest.fixture()
def client():
    return TestClient(srv.app)


@pytest.fixture()
def hdr(client):
    sid = f"p7-{id(client)}"
    r = client.post("/api/dataset/upload", files={"file": ("voice_test.csv", io.BytesIO(_dataset_csv()))}, headers={"x-session": sid})
    assert r.status_code == 200, r.text
    yield {"x-session": sid}
    srv.SESSIONS.pop(sid, None)


def ask(client, hdr, query, **extra):
    return client.post("/api/query", json={"query": query, **extra}, headers=hdr)


# ------------------------------------------------------------------ empty / failed transcription
class TestEmptyAndFailedTranscription:
    @pytest.mark.parametrize("text", ["", "   ", "\n\t ", "\x00\x07"])
    def test_empty_transcription_is_rejected_with_clear_message(self, client, hdr, text):
        r = ask(client, hdr, text, input_mode="voice", lang="en-US")
        assert r.status_code == 422
        assert "question" in r.json()["detail"].lower()

    def test_missing_query_field_is_rejected(self, client, hdr):
        assert client.post("/api/query", json={"input_mode": "voice"}, headers=hdr).status_code == 422

    def test_overlong_transcription_is_rejected(self, client, hdr):
        r = ask(client, hdr, "average " * 100, input_mode="voice")
        assert r.status_code == 422 and "too long" in r.json()["detail"]

    @pytest.mark.parametrize("bad_lang", ["en_US", "english", "<script>", "en-US-" + "x" * 20, "e"])
    def test_malformed_language_tag_rejected(self, client, hdr, bad_lang):
        assert ask(client, hdr, "how many rows are there", input_mode="voice", lang=bad_lang).status_code == 422

    def test_invalid_input_mode_rejected(self, client, hdr):
        assert ask(client, hdr, "how many rows are there", input_mode="telepathy").status_code == 422

    def test_no_dataset_gives_409_not_500(self, client):
        r = ask(client, {"x-session": "p7-nodata"}, "how many rows are there", input_mode="voice")
        assert r.status_code == 409


# ------------------------------------------------------------------ valid transcription
class TestValidTranscription:
    def test_valid_voice_question_answered(self, client, hdr):
        r = ask(client, hdr, "What is the average sales_amount?", input_mode="voice", lang="en-US")
        assert r.status_code == 200
        j = r.json()
        assert j["status"] == "SUCCESS" and j["intent"] == "AGG_MEAN"
        assert "sales_amount" in j["answer"]
        assert j["input_mode"] == "voice" and j["lang"] == "en-US"

    def test_voice_and_text_give_identical_answers(self, client, hdr):
        q = "what is the total profit"
        a = ask(client, hdr, q).json()
        b = ask(client, hdr, q, input_mode="voice", lang="en-IN").json()
        for k in ("status", "intent", "answer", "operation", "records", "column"):
            assert a[k] == b[k], k

    def test_whitespace_and_control_characters_are_cleaned(self, client, hdr):
        j = ask(client, hdr, "  how   many\x00 rows\n are there  ", input_mode="voice").json()
        assert j["query"] == "how many rows are there" and j["status"] == "SUCCESS"

    def test_voice_questions_tagged_in_history(self, client, hdr):
        ask(client, hdr, "how many rows are there")
        ask(client, hdr, "what is the maximum unit_price", input_mode="voice", lang="en-GB")
        hist = client.get("/api/dataset", headers=hdr).json()["history"]
        assert [(h["input_mode"], h["lang"]) for h in hist] == [("voice", "en-GB"), ("text", None)]

    def test_table_results_survive_for_voice_queries(self, client, hdr):
        j = ask(client, hdr, "show top 3 records by profit", input_mode="voice", lang="en-US").json()
        assert j["status"] == "SUCCESS" and j["data"]["columns"] and len(j["data"]["rows"]) >= 3


# ------------------------------------------------------------------ invalid / unsupported queries
class TestUnsupportedQueries:
    def test_unsupported_question_is_rejected_gracefully(self, client, hdr):
        r = ask(client, hdr, "tell me a joke about pandas", input_mode="voice", lang="en-US")
        assert r.status_code == 200                       # a rejected *question* is not a server error
        j = r.json()
        assert j["status"] == "REJECTED" and j["answer"]
        assert not any("English questions only" in n for n in j["notes"])   # English speech gets no language hint

    def test_non_english_voice_question_gets_english_only_advisory(self, client, hdr):
        j = ask(client, hdr, "சராசரி விற்பனை என்ன", input_mode="voice", lang="ta-IN").json()
        assert j["status"] == "REJECTED"
        assert voice.ENGLISH_ONLY_NOTE in j["notes"]

    def test_non_english_text_question_has_no_voice_advisory(self, client, hdr):
        j = ask(client, hdr, "சராசரி விற்பனை என்ன").json()
        assert voice.ENGLISH_ONLY_NOTE not in j["notes"]

    def test_non_english_language_with_answerable_english_text_still_works(self, client, hdr):
        j = ask(client, hdr, "how many rows are there", input_mode="voice", lang="ta-IN").json()
        assert j["status"] == "SUCCESS" and voice.ENGLISH_ONLY_NOTE not in j["notes"]


# ------------------------------------------------------------------ forwarding to Phase 6
class TestForwardingToPhase6:
    def test_server_uses_the_existing_phase6_engine_objects(self):
        import modules.nl_query as nl
        assert srv.parse_nl_query is nl.parse_nl_query
        assert srv.execute_analytical_query is nl.execute_analytical_query
        assert not hasattr(voice, "parse_nl_query"), "Phase 7 must not contain a second NL engine"

    def test_confirmed_text_is_forwarded_unchanged_with_dataset_columns(self, client, hdr, monkeypatch):
        calls = {}
        real_parse, real_exec = srv.parse_nl_query, srv.execute_analytical_query

        def spy_parse(q, cols):
            calls["parse"] = (q, list(cols))
            return real_parse(q, cols)

        def spy_exec(**kw):
            calls["exec"] = kw
            return real_exec(**kw)

        monkeypatch.setattr(srv, "parse_nl_query", spy_parse)
        monkeypatch.setattr(srv, "execute_analytical_query", spy_exec)
        r = ask(client, hdr, "how many rows where quantity is greater than 5", input_mode="voice", lang="en-US")
        assert r.status_code == 200
        text, cols = calls["parse"]
        assert text == "how many rows where quantity is greater than 5"
        assert "quantity" in cols and "profit" in cols
        assert calls["exec"]["intent"].intent_id == "FILTER_COUNT"
        assert calls["exec"]["df"] is not None and len(calls["exec"]["df"]) == 80
        assert r.json()["answer"].startswith("Found")

    def test_input_mode_and_language_do_not_reach_phase6(self, client, hdr, monkeypatch):
        seen = []
        real = srv.parse_nl_query
        monkeypatch.setattr(srv, "parse_nl_query", lambda *a, **k: (seen.append((a, k)), real(*a, **k))[1])
        ask(client, hdr, "how many rows are there", input_mode="voice", lang="ta-IN")
        assert len(seen) == 1 and len(seen[0][0]) == 2 and not seen[0][1]

    @pytest.mark.parametrize("case", FIXTURES["phrases"], ids=lambda c: c["spoken"][:40])
    def test_normalised_voice_phrases_are_understood_by_the_real_phase6_parser(self, case):
        intent = parse_nl_query(case["normalised"], FIXTURES["columns"])
        assert intent.intent_id == case["intent"], case["normalised"]
        if case["target"]:
            assert intent.target_column == case["target"]

    def test_numeric_filter_from_spoken_number_end_to_end(self, client, hdr):
        # "greater than five" is normalised to "greater than 5" in the browser; Phase 6 then filters numerically.
        df = pd.read_csv(io.BytesIO(_dataset_csv()))
        expected = int((df["quantity"] > 5).sum())
        j = ask(client, hdr, "how many rows where quantity is greater than 5", input_mode="voice", lang="en-US").json()
        assert f"Found {expected} rows" in j["answer"]


# ------------------------------------------------------------------ privacy & safety
class TestPrivacy:
    def test_server_exposes_no_audio_or_speech_endpoint(self):
        paths = [getattr(r, "path", "") for r in srv.app.routes]
        assert not [p for p in paths if any(w in p.lower() for w in ("audio", "speech", "voice", "record", "transcri"))], paths
        assert "multipart" not in " ".join(str(r) for r in srv.app.routes if getattr(r, "path", "") == "/api/query")

    def test_query_endpoint_rejects_audio_payloads(self, client, hdr):
        r = client.post("/api/query", files={"file": ("a.webm", b"\x1a\x45\xdf\xa3", "audio/webm")}, headers=hdr)
        assert r.status_code == 422

    def test_answering_a_voice_query_writes_nothing_to_disk(self, client, hdr):
        watched = [ROOT / "data", ROOT / "reports", ROOT]
        before = {p: sorted(x.name for x in p.iterdir()) for p in watched}
        ask(client, hdr, "what is the average profit", input_mode="voice", lang="en-US")
        after = {p: sorted(x.name for x in p.iterdir()) for p in watched}
        assert before == after

    def test_frontend_never_uses_raw_audio_capture_apis(self):
        import re
        for f in (ROOT / "web" / "js").rglob("*.js"):
            if "vendor" in f.parts:
                continue
            # judge code, not comments (comments legitimately say "we never use getUserMedia")
            src = re.sub(r"/\*.*?\*/", "", f.read_text(encoding="utf-8"), flags=re.S)
            src = re.sub(r"(?m)^\s*//.*$|(?<=\s)//\s.*$", "", src)
            for banned in ("getUserMedia", "MediaRecorder", "AudioContext", "createMediaStreamSource"):
                assert banned not in src, f"{f.name} uses {banned}"

    def test_no_automatic_submission_in_voice_code(self):
        src = (ROOT / "web" / "js" / "views" / "ask.js").read_text(encoding="utf-8")
        # the only path from a transcript to /api/query is the confirm button / Enter inside the review panel
        assert src.count('mode: "voice"') == 1
        assert "setTimeout(() => ask" not in src

    def test_no_external_speech_service_urls_in_frontend(self):
        for f in [*(ROOT / "web" / "js").glob("*.js"), *(ROOT / "web" / "js" / "views").glob("*.js")]:
            assert "http://" not in f.read_text(encoding="utf-8").replace("http://localhost", ""), f.name


# ------------------------------------------------------------------ server-side helpers
class TestVoiceHelpers:
    def test_clean_query_text(self):
        assert voice.clean_query_text("  a \n b  ") == "a b"
        with pytest.raises(ValueError):
            voice.clean_query_text(None)
        with pytest.raises(ValueError):
            voice.clean_query_text("x" * (voice.MAX_QUERY_CHARS + 1))
        assert len(voice.clean_query_text("x" * voice.MAX_QUERY_CHARS)) == voice.MAX_QUERY_CHARS

    def test_clean_lang(self):
        assert voice.clean_lang(None) is None and voice.clean_lang("") is None
        assert voice.clean_lang("ta-IN") == "ta-IN" and voice.clean_lang("en") == "en"
        with pytest.raises(ValueError):
            voice.clean_lang("not a tag")

    def test_advisory_only_for_unanswered_non_english_voice(self):
        assert voice.advisory("voice", "ta-IN", "REJECTED") == voice.ENGLISH_ONLY_NOTE
        assert voice.advisory("voice", "ta-IN", "SUCCESS") is None
        assert voice.advisory("voice", "en-US", "REJECTED") is None
        assert voice.advisory("text", "ta-IN", "REJECTED") is None
        assert voice.is_english("en-IN") and not voice.is_english("hi-IN") and not voice.is_english(None)

    def test_python_and_javascript_limits_agree(self):
        src = (ROOT / "web" / "js" / "voice-core.js").read_text(encoding="utf-8")
        assert f"MAX_QUERY_CHARS = {voice.MAX_QUERY_CHARS}" in src


# ------------------------------------------------------------------ JavaScript voice logic (Node)
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed — JS voice-logic tests skipped")
def test_javascript_voice_core_unit_tests_pass():
    """Runs tests/js/voice_core.test.mjs: empty/valid/failed transcription, unsupported browsers, languages, speech text."""
    p = subprocess.run(["node", "--test", "tests/js/voice_core.test.mjs"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-1500:]
    assert "# fail 0" in p.stdout


# ------------------------------------------------------------------ regression: phases 0–6 and text queries
class TestRegression:
    def test_phase_modules_still_expose_their_public_api(self):
        from modules import ai_analyst, dataset_loader, eda, nl_query, preprocessor, visualizer
        for mod, names in {
            dataset_loader: ["validate_uploaded_file", "load_dataset", "profile_dataset", "load_large_dataset_in_chunks"],
            preprocessor: ["preprocess_dataset", "detect_outliers"],
            eda: ["calculate_descriptive_statistics", "generate_eda_summary"],
            visualizer: ["create_histogram", "create_correlation_heatmap"],
            ai_analyst: ["generate_ai_analyst_report"],
            nl_query: ["parse_nl_query", "execute_analytical_query", "QueryIntent", "QueryResult"],
        }.items():
            for n in names:
                assert hasattr(mod, n), f"{mod.__name__}.{n} missing"

    def test_text_query_response_contract_is_backwards_compatible(self, client, hdr):
        j = ask(client, hdr, "how many rows are there").json()
        for key in ("query", "intent", "status", "answer", "operation", "confidence", "column", "records", "missing_excluded", "notes", "data"):
            assert key in j, key
        assert j["input_mode"] == "text" and j["lang"] is None

    def test_phase6_parse_results_unchanged_for_plain_english(self):
        cols = FIXTURES["columns"]
        assert parse_nl_query("what is the average sales_amount", cols).intent_id == "AGG_MEAN"
        assert parse_nl_query("show top 5 records by profit", cols).top_n_count == 5

    def test_chunk_mode_queries_still_work(self, client):
        sid = {"x-session": "p7-chunk"}
        r = client.post("/api/dataset/upload", files={"file": ("c.csv", io.BytesIO(_dataset_csv()))}, data={"threshold_mb": "0.001", "chunk_size": "20"}, headers=sid)
        assert r.json()["processing_mode"] == "Chunk-Based"
        j = ask(client, sid, "how many rows are there", input_mode="voice", lang="en-US").json()
        assert j["status"] == "SUCCESS" and "80" in j["answer"]
        srv.SESSIONS.pop("p7-chunk", None)
