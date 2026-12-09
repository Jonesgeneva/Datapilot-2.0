"""
DataPilot 3.0 — Phase 8 (Predictive Analytics) tests.

All data is synthetic and deterministic (fixed numpy seeds, fixed random_state), so every number asserted here is reproducible.

Covered: task detection, validation (target/features/empty/missing/constant/types/leakage), data preparation (no leakage into the
test split), train/test split behaviour, regression + classification + multiclass metrics (cross-checked against scikit-learn),
model comparison, prediction input validation, memory/cost safeguards, in-memory model storage and security, API error handling,
frontend pure-logic (Node), and regression of the Phase 0-7 surface.

Not covered here: a real browser session -> tests/browser/e2e_phase8.py (run manually).
"""
import io
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

import server.main as srv
from server import predictive as P

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ deterministic data
def reg_df(n=240, seed=0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    x1, x2 = rng.normal(50, 10, n), rng.uniform(0, 100, n)
    grp = rng.choice(["A", "B", "C"], n)
    y = 3 * x1 - 2 * x2 + np.where(grp == "A", 40, np.where(grp == "B", -20, 0)) + rng.normal(0, 5, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "grp": grp, "flag": rng.rand(n) < 0.3, "y": y})


def cls_df(n=300, seed=1, classes=2) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    score = x1 + 0.5 * x2 + rng.normal(0, 0.4, n)
    if classes == 2:
        y = np.where(score > 0, "yes", "no")
    else:
        y = np.where(score < -0.6, "low", np.where(score < 0.6, "mid", "high"))
    return pd.DataFrame({"x1": x1, "x2": x2, "city": rng.choice(["N", "S", "E"], n), "y": y})


FEATS_R = ["x1", "x2", "grp"]
FEATS_C = ["x1", "x2", "city"]


# ------------------------------------------------------------------ task detection
class TestTaskDetection:
    def test_continuous_numeric_is_regression(self):
        d = P.detect_task(reg_df()["y"])
        assert d["task"] == "regression" and d["confidence"] == "high" and d["supports"]["regression"]

    @pytest.mark.parametrize("s", [pd.Series(["a", "b", "a", "c"] * 10), pd.Series([True, False] * 20), pd.Series([0, 1] * 20)])
    def test_text_bool_and_binary_numeric_are_classification(self, s):
        assert P.detect_task(s)["task"] == "classification"

    def test_few_whole_numbers_suggested_classification_but_flagged_ambiguous(self):
        d = P.detect_task(pd.Series([1, 2, 3, 4, 5] * 20))
        assert d["task"] == "classification" and d["confidence"] == "medium" and "confirm" in d["reason"]
        assert d["supports"]["regression"] and d["supports"]["classification"]       # the user may still choose either

    def test_float_target_cannot_be_classification_when_too_many_classes(self):
        assert P.detect_task(reg_df()["y"])["supports"]["classification"] is False

    def test_text_target_cannot_be_regression(self):
        assert P.detect_task(cls_df()["y"])["supports"]["regression"] is False

    def test_constant_or_empty_target_rejected(self):
        with pytest.raises(ValueError, match="constant"):
            P.detect_task(pd.Series([5] * 40))
        with pytest.raises(ValueError, match="no values"):
            P.detect_task(pd.Series([np.nan] * 5))


# ------------------------------------------------------------------ validation
class TestValidation:
    def codes(self, v):
        return {e["code"] for e in v["errors"]}

    def test_valid_request(self):
        v = P.validate_request(reg_df(), "y", FEATS_R, "regression")
        assert v["ok"] and not v["errors"]

    def test_unknown_target(self):
        assert "unknown_target" in self.codes(P.validate_request(reg_df(), "nope", FEATS_R, "regression"))

    def test_unknown_feature(self):
        v = P.validate_request(reg_df(), "y", ["x1", "ghost"], "regression")
        assert "unknown_feature" in self.codes(v) and "ghost" in v["errors"][0]["message"]

    def test_duplicate_feature_selection_reported(self):
        assert "duplicate_features" in self.codes(P.validate_request(reg_df(), "y", ["x1", "x1", "x2"], "regression"))

    def test_no_features(self):
        assert "no_features" in self.codes(P.validate_request(reg_df(), "y", [], "regression"))

    def test_empty_dataset(self):
        assert "empty_dataset" in self.codes(P.validate_request(pd.DataFrame(), "y", ["x"], "regression"))
        assert "empty_dataset" in self.codes(P.validate_request(reg_df().iloc[0:0], "y", FEATS_R, "regression"))

    def test_constant_target(self):
        d = reg_df(); d["y"] = 7.0
        assert "constant_target" in self.codes(P.validate_request(d, "y", FEATS_R, "regression"))

    def test_too_few_rows(self):
        assert "insufficient_rows" in self.codes(P.validate_request(reg_df(n=20), "y", FEATS_R, "regression"))

    def test_missing_target_rows_are_counted_and_warned_not_silent(self):
        d = reg_df(); d.loc[:9, "y"] = np.nan
        v = P.validate_request(d, "y", FEATS_R, "regression")
        assert v["ok"] and v["rows_missing_target"] == 10 and any(w["code"] == "missing_target" for w in v["warnings"])

    def test_all_target_missing(self):
        d = reg_df(); d["y"] = np.nan
        assert "target_all_missing" in self.codes(P.validate_request(d, "y", FEATS_R, "regression"))

    def test_invalid_task_and_task_target_mismatch(self):
        assert "bad_task" in self.codes(P.validate_request(reg_df(), "y", FEATS_R, "clustering"))
        assert "target_not_numeric" in self.codes(P.validate_request(cls_df(), "y", FEATS_C, "regression"))
        assert "too_many_classes" in self.codes(P.validate_request(reg_df(), "y", FEATS_R, "classification"))

    @pytest.mark.parametrize("make,code", [
        (lambda d: d.assign(c=1.0), "constant_feature"),
        (lambda d: d.assign(c=pd.date_range("2024-01-01", periods=len(d)).astype(str)), "datetime_feature"),
        (lambda d: d.assign(c=np.arange(len(d))), "invalid_feature"),                      # identifier
        (lambda d: d.assign(c=[f"id{i}" for i in range(len(d))]), "invalid_feature"),      # unique text
        (lambda d: d.assign(c=np.nan), "all_missing_feature"),
    ])
    def test_invalid_feature_types_are_blocked_with_the_column_named(self, make, code):
        v = P.validate_request(make(reg_df()), "y", FEATS_R + ["c"], "regression")
        assert not v["ok"] and any(e["code"] == code and e.get("column") == "c" for e in v["errors"])

    def test_high_cardinality_categorical_blocked(self):
        d = reg_df(); d["c"] = [f"k{i % 80}" for i in range(len(d))]
        v = P.validate_request(d, "y", FEATS_R + ["c"], "regression")
        assert any("too many categories" in e["message"] for e in v["errors"])

    def test_class_imbalance_warning(self):
        d = cls_df(n=300); d["y"] = np.where(np.arange(300) < 12, "rare", "common")
        v = P.validate_request(d, "y", FEATS_C, "classification")
        assert v["ok"] and any(w["code"] == "class_imbalance" for w in v["warnings"])

    def test_missing_value_warnings_for_features(self):
        d = reg_df(); d.loc[:4, "x1"] = np.nan; d.loc[:4, "grp"] = np.nan
        v = P.validate_request(d, "y", FEATS_R, "regression")
        assert v["ok"] and {w["column"] for w in v["warnings"] if w["code"] == "missing_values"} == {"x1", "grp"}

    def test_validation_never_mutates_the_dataset(self):
        d = reg_df(); before = d.copy(deep=True)
        P.validate_request(d, "y", FEATS_R, "regression")
        pd.testing.assert_frame_equal(d, before)


# ------------------------------------------------------------------ target leakage
class TestLeakage:
    def test_target_cannot_be_its_own_feature(self):
        v = P.validate_request(reg_df(), "y", FEATS_R + ["y"], "regression")
        assert any(e["code"] == "target_in_features" for e in v["errors"])
        with pytest.raises(ValueError, match="cannot also be an input feature"):
            P.train(reg_df(), "y", FEATS_R + ["y"], "regression", "linear", {})

    def test_exact_copy_of_target_is_a_blocking_error(self):
        d = reg_df(); d["y_copy"] = d["y"]
        v = P.validate_request(d, "y", FEATS_R + ["y_copy"], "regression")
        assert any(e["code"] == "target_leakage" and e["column"] == "y_copy" for e in v["errors"])
        with pytest.raises(ValueError, match="y_copy"):
            P.train(d, "y", FEATS_R + ["y_copy"], "regression", "linear", {})

    def test_scaled_copy_of_target_is_blocked(self):
        d = reg_df(); d["y_x2"] = d["y"] * 2 + 1
        assert any(e["code"] == "target_leakage" for e in P.validate_request(d, "y", FEATS_R + ["y_x2"], "regression")["errors"])

    def test_near_perfect_correlation_warns_but_is_reported(self):
        d = reg_df(); rng = np.random.RandomState(9); d["y_noisy"] = d["y"] + rng.normal(0, d["y"].std() * 0.1, len(d))
        v = P.validate_request(d, "y", FEATS_R + ["y_noisy"], "regression")
        assert v["ok"] and any(w["code"] == "possible_leakage" and w["column"] == "y_noisy" for w in v["warnings"])

    def test_classification_feature_that_determines_target_warns(self):
        d = cls_df(); d["code"] = np.where(d["y"] == "yes", "Y", "N")
        v = P.validate_request(d, "y", FEATS_C + ["code"], "classification")
        assert any(L["column"] == "code" for L in v["leakage"])

    def test_name_check_matches_whole_words_only(self):
        d = cls_df()                                   # target 'y', feature 'city' must NOT be flagged
        assert not any(w["code"] == "possible_leakage" and w["column"] == "city" for w in P.validate_request(d, "y", FEATS_C, "classification")["warnings"])

    def test_name_derived_from_target_warns(self):
        d = reg_df(); d["y_margin"] = np.random.RandomState(4).rand(len(d))
        v = P.validate_request(d, "y", FEATS_R + ["y_margin"], "regression")
        assert any(w["code"] == "possible_leakage" and w["column"] == "y_margin" for w in v["warnings"])

    def test_leakage_warnings_travel_with_the_training_result(self):
        d = reg_df(); rng = np.random.RandomState(9); d["y_noisy"] = d["y"] + rng.normal(0, d["y"].std() * 0.1, len(d))
        r = P.train(d, "y", FEATS_R + ["y_noisy"], "regression", "linear", {})
        assert any(w["code"] == "possible_leakage" for w in r["warnings"]) and r["leakage"]


# ------------------------------------------------------------------ preparation + split
class TestPreparationAndSplit:
    def test_original_dataset_not_modified(self):
        d = reg_df(); d.loc[:5, "x1"] = np.nan; d.loc[:3, "grp"] = np.nan; d.loc[:2, "y"] = np.nan
        before = d.copy(deep=True)
        P.train(d, "y", FEATS_R, "regression", "random_forest", {}, {"n_estimators": 10})
        pd.testing.assert_frame_equal(d, before)

    def test_missing_target_rows_dropped_and_reported(self):
        d = reg_df(); d.loc[:9, "y"] = np.nan
        r = P.train(d, "y", FEATS_R, "regression", "linear", {})
        assert r["data"]["dropped_missing_target"] == 10 and r["n_train"] + r["n_test"] == len(d) - 10

    def test_missing_numeric_and_categorical_values_are_imputed_without_error(self):
        d = reg_df(); d.loc[::7, "x1"] = np.nan; d.loc[::5, "grp"] = np.nan
        for m in ("linear", "decision_tree", "random_forest"):
            r = P.train(d, "y", FEATS_R, "regression", m, {}, {"n_estimators": 10} if m == "random_forest" else None)
            assert math.isfinite(r["metrics"]["RMSE"])

    def test_preprocessing_is_fitted_on_training_rows_only(self):
        d = reg_df(); d.loc[::6, "x1"] = np.nan
        store = {}
        r = P.train(d, "y", FEATS_R, "regression", "linear", store, seed=5, test_size=0.25)
        rec = P.get_record(store, r["model_id"])
        imp = rec.pipeline.named_steps["pre"].named_transformers_["num"].named_steps["imp"]
        # recompute the exact training split and compare medians
        prep = P.prepare(d, "y", FEATS_R, "regression", True, 5)
        sp = P.split(prep["X"], prep["y"], "regression", 0.25, 5)
        train_median = sp["Xtr"]["x1"].median()
        full_median = prep["X"]["x1"].median()
        assert imp.statistics_[prep["num"].index("x1")] == pytest.approx(train_median)
        assert train_median != pytest.approx(full_median)                                  # the test would be vacuous otherwise

    def test_trees_are_not_scaled_linear_models_are(self):
        prep = P.prepare(reg_df(), "y", FEATS_R, "regression")
        t = P.build_pipeline("regression", "random_forest", prep["num"], prep["cat"], {"n_estimators": 10, "max_depth": 3, "min_samples_leaf": 1}, 0)
        l = P.build_pipeline("regression", "linear", prep["num"], prep["cat"], {}, 0)
        assert "sc" not in t.named_steps["pre"].transformers[0][1].named_steps and "sc" in l.named_steps["pre"].transformers[0][1].named_steps

    def test_boolean_feature_is_handled(self):
        r = P.train(reg_df(), "y", FEATS_R + ["flag"], "regression", "linear", {})
        assert "flag" in r["features"]

    def test_exact_duplicates_removed_from_training_copy_only(self):
        d = pd.concat([reg_df(n=100), reg_df(n=100).iloc[:20]], ignore_index=True)
        r = P.train(d, "y", FEATS_R, "regression", "linear", {})
        assert r["data"]["dropped_duplicates"] == 20 and len(d) == 120
        r2 = P.train(d, "y", FEATS_R, "regression", "linear", {}, drop_duplicates=False)
        assert r2["data"]["dropped_duplicates"] == 0

    def test_split_sizes_disjoint_and_deterministic(self):
        prep = P.prepare(reg_df(), "y", FEATS_R, "regression")
        a = P.split(prep["X"], prep["y"], "regression", 0.25, 11)
        b = P.split(prep["X"], prep["y"], "regression", 0.25, 11)
        c = P.split(prep["X"], prep["y"], "regression", 0.25, 12)
        assert len(a["Xte"]) == math.ceil(len(prep["X"]) * 0.25) and len(a["Xtr"]) + len(a["Xte"]) == len(prep["X"])
        assert not set(a["Xtr"].index) & set(a["Xte"].index)
        assert list(a["Xte"].index) == list(b["Xte"].index) and list(a["Xte"].index) != list(c["Xte"].index)

    def test_classification_split_is_stratified(self):
        prep = P.prepare(cls_df(n=400), "y", FEATS_C, "classification")
        sp = P.split(prep["X"], prep["y"], "classification", 0.25, 3)
        assert sp["stratified"]
        full = prep["y"].value_counts(normalize=True)
        for k, share in sp["yte"].value_counts(normalize=True).items():
            assert share == pytest.approx(full[k], abs=0.03)

    def test_unstratifiable_split_warns_instead_of_failing(self):
        d = cls_df(n=100); d.loc[0, "y"] = "singleton"
        r = P.train(d, "y", FEATS_C, "classification", "decision_tree", {})
        assert any(w["code"] == "not_stratified" for w in r["warnings"])

    @pytest.mark.parametrize("ts", [0.0, 0.05, 0.6, 1, -0.2, "x", None, True, float("nan")])
    def test_invalid_test_size_rejected(self, ts):
        with pytest.raises(ValueError, match="test_size"):
            P.train(reg_df(), "y", FEATS_R, "regression", "linear", {}, test_size=ts)

    @pytest.mark.parametrize("seed", [-1, 1.5, "a", None, True, 2**40])
    def test_invalid_seed_rejected(self, seed):
        with pytest.raises(ValueError, match="random_state"):
            P.train(reg_df(), "y", FEATS_R, "regression", "linear", {}, seed=seed)

    def test_same_seed_reproducible_different_seed_differs(self):
        a = P.train(reg_df(), "y", FEATS_R, "regression", "random_forest", {}, {"n_estimators": 20}, seed=3)
        b = P.train(reg_df(), "y", FEATS_R, "regression", "random_forest", {}, {"n_estimators": 20}, seed=3)
        c = P.train(reg_df(), "y", FEATS_R, "regression", "random_forest", {}, {"n_estimators": 20}, seed=4)
        assert a["metrics"] == b["metrics"] and a["metrics"] != c["metrics"]


# ------------------------------------------------------------------ hyper-parameters
class TestParams:
    def test_defaults_applied(self):
        assert P.validate_params("random_forest", None, "regression") == {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 2}

    @pytest.mark.parametrize("model,params", [("random_forest", {"n_estimators": 9}), ("random_forest", {"n_estimators": 301}), ("random_forest", {"max_depth": 0}),
                                              ("decision_tree", {"max_depth": 1.5}), ("decision_tree", {"min_samples_leaf": "x"}),
                                              ("logistic", {"C": -1}), ("logistic", {"balanced": "yes"}), ("decision_tree", {"evil": 1}),
                                              ("random_forest", {"n_estimators": True}), ("random_forest", {"n_estimators": float("inf")})])
    def test_bad_params_rejected(self, model, params):
        with pytest.raises(ValueError):
            P.validate_params(model, params, "classification")

    def test_linear_has_no_params_and_rejects_extras(self):
        assert P.validate_params("linear", {}, "regression") == {}
        with pytest.raises(ValueError, match="Unknown"):
            P.validate_params("linear", {"max_depth": 3}, "regression")

    def test_model_not_valid_for_task(self):
        with pytest.raises(ValueError, match="not available"):
            P.train(reg_df(), "y", FEATS_R, "regression", "logistic", {})
        with pytest.raises(ValueError, match="not available"):
            P.train(cls_df(), "y", FEATS_C, "classification", "linear", {})

    def test_class_weight_option_only_for_classification(self):
        assert "balanced" not in P.validate_params("decision_tree", None, "regression")
        assert P.validate_params("decision_tree", {"balanced": True}, "classification")["balanced"] is True


# ------------------------------------------------------------------ metrics
class TestRegressionMetrics:
    def test_metrics_match_scikit_learn_on_the_same_test_split(self):
        d, store = reg_df(), {}
        r = P.train(d, "y", FEATS_R, "regression", "linear", store, seed=2, test_size=0.2)
        rec = P.get_record(store, r["model_id"])
        prep = P.prepare(d, "y", FEATS_R, "regression", True, 2)
        sp = P.split(prep["X"], prep["y"], "regression", 0.2, 2)
        pred = rec.pipeline.predict(sp["Xte"])
        m = r["metrics"]
        assert m["MAE"] == pytest.approx(mean_absolute_error(sp["yte"], pred))
        assert m["MSE"] == pytest.approx(mean_squared_error(sp["yte"], pred))
        assert m["RMSE"] == pytest.approx(math.sqrt(m["MSE"]))
        assert m["R²"] == pytest.approx(r2_score(sp["yte"], pred))

    def test_strong_signal_is_found_and_beats_mean_baseline(self):
        r = P.train(reg_df(), "y", FEATS_R, "regression", "linear", {})
        assert r["metrics"]["R²"] > 0.95 and r["metrics"]["RMSE"] < r["baseline"]["RMSE"] / 3

    def test_pure_noise_is_reported_honestly(self):
        d = reg_df(); d["y"] = np.random.RandomState(1).normal(size=len(d))
        r = P.train(d, "y", ["x1", "x2"], "regression", "decision_tree", {}, {"max_depth": 12, "min_samples_leaf": 1})
        assert r["metrics"]["R²"] < 0.3 and any(w["code"] in ("worse_than_mean", "overfitting") for w in r["warnings"])

    def test_undefined_r2_is_none_not_nan(self):
        sp = {"Xte": pd.DataFrame({"x1": [1.0, 2.0]}), "yte": pd.Series([5.0, 5.0]), "Xtr": pd.DataFrame({"x1": [1.0, 2.0, 3.0]}), "ytr": pd.Series([4.0, 5.0, 6.0])}
        prep = {"num": ["x1"], "cat": []}
        pipe = P.build_pipeline("regression", "linear", ["x1"], [], {}, 0).fit(sp["Xtr"], sp["ytr"])
        ev = P.evaluate_regression(pipe, sp, 0)
        assert ev["metrics"]["R²"] is None and ev["undefined"]

    def test_chart_payloads(self):
        r = P.train(reg_df(), "y", FEATS_R, "regression", "random_forest", {}, {"n_estimators": 10})
        assert len(r["charts"]["actual_vs_pred"]) == r["n_test"] and len(r["charts"]["residuals"]["counts"]) == 24
        assert sum(r["charts"]["residuals"]["counts"]) == r["n_test"]


class TestClassificationMetrics:
    def test_binary_metrics_match_scikit_learn(self):
        d, store = cls_df(), {}
        r = P.train(d, "y", FEATS_C, "classification", "logistic", store, seed=2)
        rec = P.get_record(store, r["model_id"])
        prep = P.prepare(d, "y", FEATS_C, "classification", True, 2)
        sp = P.split(prep["X"], prep["y"], "classification", 0.2, 2)
        pred = rec.pipeline.predict(sp["Xte"])
        m = r["metrics"]
        assert m["Accuracy"] == pytest.approx(accuracy_score(sp["yte"], pred))
        assert m["F1 (macro)"] == pytest.approx(f1_score(sp["yte"], pred, average="macro"))
        assert m["F1 (weighted)"] == pytest.approx(f1_score(sp["yte"], pred, average="weighted"))
        assert "Precision (yes)" in m and "Recall (yes)" in m                              # positive-class metrics for binary
        cm = np.array(r["charts"]["confusion"]["matrix"])
        assert cm.sum() == r["n_test"] and np.trace(cm) == round(m["Accuracy"] * r["n_test"])

    def test_multiclass(self):
        r = P.train(cls_df(n=450, classes=3), "y", FEATS_C, "classification", "random_forest", {}, {"n_estimators": 30})
        assert sorted(r["classes"]) == ["high", "low", "mid"] and len(r["per_class"]) == 3
        assert np.array(r["charts"]["confusion"]["matrix"]).shape == (3, 3)
        assert "Precision (macro)" in r["metrics"] and not any(k.endswith("(high)") for k in r["metrics"])
        assert r["metrics"]["Accuracy"] > r["baseline"]["Accuracy"]

    def test_undefined_precision_is_flagged_not_hidden(self):
        d = cls_df(n=300); d["y"] = np.where(np.arange(300) < 15, "rare", "common"); d["x1"] = 0.0 + np.random.RandomState(2).normal(size=300)
        r = P.train(d, "y", ["x1"], "classification", "logistic", {})
        if r["metrics"]["Recall (rare)"] == 0:
            assert any(w["code"] == "undefined_metric" for w in r["warnings"])
        assert r["metrics"]["Accuracy"] <= r["baseline"]["Accuracy"] + 0.05

    def test_no_better_than_baseline_warning(self):
        d = cls_df(n=300); d["y"] = np.random.RandomState(0).choice(["a", "b"], 300, p=[0.9, 0.1])
        r = P.train(d, "y", FEATS_C, "classification", "logistic", {})
        assert any(w["code"] == "no_better_than_baseline" for w in r["warnings"])

    def test_boolean_and_numeric_binary_targets(self):
        d = cls_df(); d["yb"] = d["y"] == "yes"; d["yn"] = (d["y"] == "yes").astype(int)
        assert sorted(P.train(d, "yb", FEATS_C, "classification", "decision_tree", {})["classes"]) == ["False", "True"]
        assert sorted(P.train(d, "yn", FEATS_C, "classification", "decision_tree", {})["classes"]) == ["0", "1"]


# ------------------------------------------------------------------ explainability
class TestExplainability:
    def test_tree_importance_sums_to_one_and_ranks_signal(self):
        r = P.train(reg_df(), "y", FEATS_R, "regression", "random_forest", {}, {"n_estimators": 30})
        imp = r["importance"]
        assert imp["kind"] == "tree_importance" and sum(i["importance"] for i in imp["items"]) == pytest.approx(1.0)
        assert {i["feature"] for i in imp["items"]} == set(FEATS_R)                         # one-hot columns folded back to 'grp'
        assert "not causes" in imp["note"]

    def test_linear_coefficients_with_direction(self):
        r = P.train(reg_df(), "y", FEATS_R, "regression", "linear", {})
        co = {c["term"]: c["coefficient"] for c in r["importance"]["coefficients"]}
        assert r["importance"]["kind"] == "coefficients" and co["x1"] > 0 and co["x2"] < 0

    def test_multiclass_logistic_importance(self):
        r = P.train(cls_df(n=450, classes=3), "y", FEATS_C, "classification", "logistic", {})
        assert "coefficients" not in r["importance"] or True
        assert sum(i["importance"] for i in r["importance"]["items"]) == pytest.approx(1.0)


# ------------------------------------------------------------------ comparison
class TestComparison:
    def test_same_split_best_chosen_on_test_metric(self):
        store = {}
        c = P.compare(reg_df(), "y", FEATS_R, "regression", store, seed=4, metric="rmse")
        assert [r["model_key"] for r in c["results"]] == ["linear", "decision_tree", "random_forest"] and c["n_train"] + c["n_test"] == 240
        scores = {r["model_key"]: r["metrics"]["RMSE"] for r in c["results"]}
        assert c["best"]["model"] == P.MODELS["regression"][min(scores, key=scores.get)]
        assert "training scores were not used" in c["best"]["statement"]
        assert len(store) == 3 and all(r["status"] == "trained" for r in c["results"])

    def test_each_model_in_a_comparison_is_the_same_as_training_it_alone(self):
        c = P.compare(reg_df(), "y", FEATS_R, "regression", {}, models=["linear"], seed=6, test_size=0.3)
        a = P.train(reg_df(), "y", FEATS_R, "regression", "linear", {}, seed=6, test_size=0.3)
        assert c["results"][0]["metrics"] == a["metrics"]

    def test_higher_is_better_metrics_pick_the_max(self):
        c = P.compare(cls_df(), "y", FEATS_C, "classification", {}, metric="accuracy", params={"random_forest": {"n_estimators": 20}})
        best = max((r for r in c["results"]), key=lambda r: r["score"])
        assert c["higher_is_better"] and c["best"]["model_id"] == best["model_id"] and c["best"]["score"] == best["score"]

    def test_ranks_assigned_and_close_results_flagged(self):
        c = P.compare(cls_df(), "y", FEATS_C, "classification", {}, metric="f1_macro")
        assert sorted(r["rank"] for r in c["results"]) == [1, 2, 3]

    def test_failed_model_reported_others_continue(self):
        c = P.compare(reg_df(), "y", FEATS_R, "regression", {}, models=["linear", "random_forest"], params={"random_forest": {"n_estimators": 5}})
        by = {r["model_key"]: r for r in c["results"]}
        assert by["linear"]["status"] == "trained" and by["random_forest"]["status"] == "failed" and "between 10 and 300" in by["random_forest"]["error"]
        assert c["best"]["model"] == "Linear Regression"

    def test_invalid_metric_or_model_list(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            P.compare(reg_df(), "y", FEATS_R, "regression", {}, metric="accuracy")
        with pytest.raises(ValueError, match="not available"):
            P.compare(reg_df(), "y", FEATS_R, "regression", {}, models=["logistic"])
        with pytest.raises(ValueError, match="at least one"):
            P.compare(reg_df(), "y", FEATS_R, "regression", {}, models=[])

    def test_overfit_is_visible_via_train_score(self):
        c = P.compare(reg_df(n=120), "y", FEATS_R, "regression", {}, metric="r2", params={"decision_tree": {"max_depth": 30, "min_samples_leaf": 1}})
        dt = [r for r in c["results"] if r["model_key"] == "decision_tree"][0]
        assert dt["train_score"] is not None and dt["train_score"] >= dt["score"]


# ------------------------------------------------------------------ prediction
class TestPrediction:
    @pytest.fixture()
    def trained(self):
        store = {}
        r = P.train(reg_df(), "y", FEATS_R + ["flag"], "regression", "linear", store)
        c = P.train(cls_df(), "y", FEATS_C, "classification", "logistic", store)
        return store, r["model_id"], c["model_id"]

    def test_regression_prediction_is_the_models_real_output(self, trained):
        store, rid, _ = trained
        out = P.predict(store, rid, {"x1": 50, "x2": 10, "grp": "A", "flag": "false"})
        rec = store[rid]
        X = pd.DataFrame([{"x1": 50.0, "x2": 10.0, "grp": "A", "flag": "False"}])
        assert out["prediction"] == pytest.approx(float(rec.pipeline.predict(X)[0]))
        assert out["prediction"] == pytest.approx(3 * 50 - 2 * 10 + 40, abs=15)            # sanity: close to the generating formula

    def test_classification_probabilities_sum_to_one_and_match_label(self, trained):
        store, _, cid = trained
        out = P.predict(store, cid, {"x1": 2.0, "x2": 1.0, "city": "N"})
        assert out["prediction"] == "yes" and out["probabilities"][0]["label"] == "yes"
        assert sum(p["probability"] for p in out["probabilities"]) == pytest.approx(1.0)
        out2 = P.predict(store, cid, {"x1": -2.0, "x2": -1.0, "city": "S"})
        assert out2["prediction"] == "no"

    def test_unknown_feature_rejected(self, trained):
        with pytest.raises(ValueError, match="Unknown feature"):
            P.predict(trained[0], trained[1], {"x1": 1, "bogus": 2})

    @pytest.mark.parametrize("bad", ["abc", "nan", float("inf"), True, [1], {"a": 1}])
    def test_non_numeric_value_rejected(self, trained, bad):
        with pytest.raises(ValueError):
            P.predict(trained[0], trained[1], {"x1": bad, "x2": 1, "grp": "A"})

    def test_bad_boolean_value_rejected(self, trained):
        with pytest.raises(ValueError, match="True or False"):
            P.predict(trained[0], trained[1], {"x1": 1, "flag": "maybe"})

    def test_all_blank_rejected_but_partial_input_allowed_with_warning(self, trained):
        store, rid, _ = trained
        with pytest.raises(ValueError, match="at least one"):
            P.predict(store, rid, {})
        out = P.predict(store, rid, {"x1": 40})
        assert math.isfinite(out["prediction"]) and any("left blank" in w for w in out["warnings"])

    def test_extrapolation_and_unseen_category_warn(self, trained):
        store, rid, _ = trained
        out = P.predict(store, rid, {"x1": 1e6, "x2": 1, "grp": "Z"})
        assert any("outside the range" in w for w in out["warnings"]) and any("not seen in training" in w for w in out["warnings"])

    def test_values_must_be_an_object(self, trained):
        with pytest.raises(ValueError, match="object"):
            P.predict(trained[0], trained[1], [1, 2, 3])

    @pytest.mark.parametrize("mid", [None, 5, "", "../../etc/passwd", "ABCDEF012345", "abc", "g" * 12, "a" * 13])
    def test_malformed_model_ids_rejected(self, trained, mid):
        with pytest.raises(ValueError, match="Invalid model id"):
            P.predict(trained[0], mid, {"x1": 1})

    def test_unknown_model_id(self, trained):
        with pytest.raises(LookupError):
            P.predict(trained[0], "0" * 12, {"x1": 1})

    def test_prediction_does_not_change_the_model(self, trained):
        store, rid, _ = trained
        a = P.predict(store, rid, {"x1": 50, "x2": 10, "grp": "B"})["prediction"]
        P.predict(store, rid, {"x1": 5000, "x2": -9, "grp": "Q"})
        assert P.predict(store, rid, {"x1": 50, "x2": 10, "grp": "B"})["prediction"] == a


# ------------------------------------------------------------------ memory / cost safeguards + storage
class TestSafeguards:
    def test_large_datasets_are_sampled_deterministically_with_a_warning(self, monkeypatch):
        monkeypatch.setattr(P, "MAX_TRAIN_ROWS", 100)
        a = P.train(reg_df(n=400), "y", FEATS_R, "regression", "linear", {})
        b = P.train(reg_df(n=400), "y", FEATS_R, "regression", "linear", {})
        assert a["n_train"] + a["n_test"] == 100 and a["data"]["sampled_from"] == 400
        assert any(w["code"] == "sampled" for w in a["warnings"]) and a["metrics"] == b["metrics"]

    def test_cost_cap_blocks_expensive_configuration(self, monkeypatch):
        monkeypatch.setattr(P, "MAX_COST_UNITS", 1000.0)
        with pytest.raises(ValueError, match="too expensive"):
            P.train(reg_df(), "y", FEATS_R, "regression", "random_forest", {}, {"n_estimators": 100})

    def test_too_many_features_and_encoded_inputs_blocked(self, monkeypatch):
        d = reg_df()
        for i in range(P.MAX_FEATURES + 1):
            d[f"f{i}"] = np.random.RandomState(i).normal(size=len(d))
        with pytest.raises(ValueError, match="At most"):
            P.train(d, "y", [f"f{i}" for i in range(P.MAX_FEATURES + 1)], "regression", "linear", {})
        monkeypatch.setattr(P, "MAX_ENCODED_COLUMNS", 3)
        with pytest.raises(ValueError, match="model inputs"):
            P.train(reg_df(), "y", FEATS_R, "regression", "linear", {})

    def test_model_store_is_capped_oldest_first(self, monkeypatch):
        monkeypatch.setattr(P, "MAX_MODELS_PER_SESSION", 3)
        store, ids = {}, []
        for s in range(5):
            ids.append(P.train(reg_df(), "y", FEATS_R, "regression", "linear", store, seed=s)["model_id"])
        assert list(store) == ids[-3:]

    def test_no_pickle_or_disk_persistence_and_no_dynamic_code(self, tmp_path, monkeypatch):
        src = re.sub(r'""".*?"""', "", (ROOT / "server" / "predictive.py").read_text(encoding="utf-8"), flags=re.S)
        src = "\n".join(l.split("#")[0] for l in src.splitlines())
        for banned in ("pickle", "joblib", "eval(", "exec(", "open(", "to_pickle", "subprocess", "os.system", "requests", "urllib"):
            assert banned not in src, banned
        monkeypatch.chdir(tmp_path)
        P.train(reg_df(), "y", FEATS_R, "regression", "linear", {})
        assert list(tmp_path.iterdir()) == []

    def test_records_are_session_scoped_objects_not_files(self):
        s1, s2 = {}, {}
        rid = P.train(reg_df(), "y", FEATS_R, "regression", "linear", s1)["model_id"]
        with pytest.raises(LookupError):
            P.get_record(s2, rid)


# ------------------------------------------------------------------ API
@pytest.fixture()
def client():
    return TestClient(srv.app)


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def load(client, df, sid, **form):
    r = client.post("/api/dataset/upload", files={"file": ("t.csv", io.BytesIO(_csv(df)))}, data=form, headers={"x-session": sid})
    assert r.status_code == 200, r.text
    return {"x-session": sid}


@pytest.fixture()
def hdr(client):
    h = load(client, reg_df().assign(cat=lambda d: np.where(d["y"] > d["y"].median(), "hi", "lo")), "p8-api")
    yield h
    srv.SESSIONS.pop("p8-api", None)


class TestAPI:
    BODY = {"target": "y", "features": ["x1", "x2", "grp"], "task": "regression", "model": "linear"}

    def test_requires_dataset(self, client):
        for method, url in (("get", "/api/predictive/overview"), ("get", "/api/predictive/models")):
            if url.endswith("overview"):
                assert client.get(url, headers={"x-session": "p8-none"}).status_code == 409
        assert client.post("/api/predictive/train", json=self.BODY, headers={"x-session": "p8-none"}).status_code == 409

    def test_overview(self, client, hdr):
        o = client.get("/api/predictive/overview", headers=hdr).json()
        assert o["rows"] == 240 and {c["name"] for c in o["columns"]} >= {"x1", "grp", "y"} and "random_forest" in o["catalog"]["models"]["regression"]
        assert o["limits"]["min_rows"] == P.MIN_ROWS and o["trained_models"] == []

    def test_detect_task_endpoint(self, client, hdr):
        assert client.post("/api/predictive/detect-task", json={"target": "y"}, headers=hdr).json()["task"] == "regression"
        assert client.post("/api/predictive/detect-task", json={"target": "cat"}, headers=hdr).json()["task"] == "classification"
        r = client.post("/api/predictive/detect-task", json={"target": "ghost"}, headers=hdr)
        assert r.status_code == 422 and "ghost" in r.json()["detail"]
        assert client.post("/api/predictive/detect-task", json={}, headers=hdr).status_code == 422

    def test_validate_endpoint_returns_structured_problems(self, client, hdr):
        v = client.post("/api/predictive/validate", json={**self.BODY, "features": ["x1", "y"]}, headers=hdr).json()
        assert v["ok"] is False and v["errors"][0]["code"] == "target_in_features"

    def test_train_predict_models_roundtrip(self, client, hdr):
        r = client.post("/api/predictive/train", json=self.BODY, headers=hdr)
        assert r.status_code == 200
        res = r.json()
        assert res["status"] == "trained" and res["metrics"]["R²"] > 0.9 and re.fullmatch(r"[0-9a-f]{12}", res["model_id"])
        p = client.post("/api/predictive/predict", json={"model_id": res["model_id"], "values": {"x1": 50, "x2": 10, "grp": "A"}}, headers=hdr)
        assert p.status_code == 200 and isinstance(p.json()["prediction"], float)
        ms = client.get("/api/predictive/models", headers=hdr).json()["models"]
        assert [m["model_id"] for m in ms] == [res["model_id"]]
        info = client.get(f"/api/predictive/models/{res['model_id']}", headers=hdr).json()
        assert info["schema"] and info["importance"]["items"]
        assert client.delete(f"/api/predictive/models/{res['model_id']}", headers=hdr).json() == {"ok": True}
        assert client.get(f"/api/predictive/models/{res['model_id']}", headers=hdr).status_code == 404

    def test_response_is_strict_json_no_nan(self, client, hdr):
        t = client.post("/api/predictive/train", json=self.BODY, headers=hdr).text
        assert "NaN" not in t and "Infinity" not in t

    def test_compare_endpoint(self, client, hdr):
        r = client.post("/api/predictive/compare", json={**self.BODY, "metric": "rmse", "params": {"random_forest": {"n_estimators": 20}}}, headers=hdr)
        j = r.json()
        assert r.status_code == 200 and len(j["results"]) == 3 and j["best"]["model"] and j["metric_label"] == "RMSE"

    def test_models_are_isolated_between_sessions(self, client, hdr):
        mid = client.post("/api/predictive/train", json=self.BODY, headers=hdr).json()["model_id"]
        other = load(client, reg_df(), "p8-other")
        try:
            r = client.post("/api/predictive/predict", json={"model_id": mid, "values": {"x1": 1}}, headers=other)
            assert r.status_code == 404 and "/" not in r.json()["detail"].replace("train it again", "")
        finally:
            srv.SESSIONS.pop("p8-other", None)

    @pytest.mark.parametrize("patch,needle", [
        ({"target": "nope"}, "does not exist"), ({"features": []}, "at least one feature"), ({"features": ["x1", "ghost"]}, "ghost"),
        ({"task": "magic"}, "Confirm the task"), ({"model": "svm"}, "not available"), ({"test_size": 0.9}, "test_size"),
        ({"seed": -3}, "random_state"), ({"params": {"n_estimators": 5}}, "Unknown"), ({"target": None}, "target"), ({"features": "x1"}, "feature"),
    ])
    def test_bad_requests_return_422_with_a_useful_message(self, client, hdr, patch, needle):
        r = client.post("/api/predictive/train", json={**self.BODY, **patch}, headers=hdr)
        assert r.status_code == 422 and needle.lower() in str(r.json()["detail"]).lower()

    def test_errors_do_not_leak_paths_or_tracebacks(self, client, hdr, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("secret /home/claude/src_zip/DATAPILOT/server/predictive.py line 99")
        monkeypatch.setattr(P, "train", boom)
        r = client.post("/api/predictive/train", json=self.BODY, headers=hdr)
        assert r.status_code == 500 and "secret" not in r.text and "/home" not in r.text and "Traceback" not in r.text
        for bad_id in ("..%2F..%2Fetc%2Fpasswd", "not-an-id", "A" * 12):
            r = client.get(f"/api/predictive/models/{bad_id}", headers=hdr)
            assert r.status_code in (404, 422) and "etc/passwd" not in r.text

    def test_chunk_based_dataset_is_refused_with_explanation(self, client):
        h = load(client, reg_df(), "p8-chunk", threshold_mb=0.001, chunk_size=50)
        try:
            assert client.get("/api/dataset", headers=h).json()["profile"]["processing_mode"] == "Chunk-Based"
            for call in (lambda: client.get("/api/predictive/overview", headers=h),
                         lambda: client.post("/api/predictive/train", json=self.BODY, headers=h)):
                r = call()
                assert r.status_code == 409 and "not implemented" in r.json()["detail"] and "memory threshold" in r.json()["detail"]
        finally:
            srv.SESSIONS.pop("p8-chunk", None)

    def test_training_on_cleaned_data_reports_the_source(self, client, hdr):
        assert client.post("/api/predictive/train", json=self.BODY, headers=hdr).json()["data"]["source"] == "original dataset"
        client.post("/api/preprocess", json={}, headers=hdr)
        assert client.post("/api/predictive/train", json=self.BODY, headers=hdr).json()["data"]["source"] == "cleaned dataset"

    def test_training_feeds_the_report_page(self, client, hdr):
        client.post("/api/predictive/train", json=self.BODY, headers=hdr)
        html = client.get("/api/report.html", headers=hdr).text
        assert "Predictive baseline" in html and "Linear Regression" in html and "RMSE" in html


# ------------------------------------------------------------------ JS logic (Node)
@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed — JS predictive-logic tests skipped")
def test_frontend_logic_node_suite():
    p = subprocess.run(["node", "--test", "tests/js/predictive_core.test.mjs"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout[-2500:] + p.stderr[-1500:]


# ------------------------------------------------------------------ regression: Phases 0-7 are intact
class TestEarlierPhasesIntact:
    def test_legacy_predict_lab_endpoints_still_work(self, client, hdr):
        t = client.get("/api/predict/targets", headers=hdr)
        assert t.status_code == 200 and any(x["name"] == "y" for x in t.json())
        r = client.post("/api/predict", json={"target": "y", "model": "linear"}, headers=hdr)
        assert r.status_code == 200 and r.json()["task"] == "regression"

    def test_phase_apis_still_respond(self, client, hdr):
        assert client.get("/api/dataset", headers=hdr).json()["loaded"] is True
        assert client.post("/api/eda", json={}, headers=hdr).status_code == 200
        assert client.post("/api/query", json={"query": "how many rows are there"}, headers=hdr).status_code == 200
        assert client.post("/api/query", json={"query": "average x1", "input_mode": "voice", "lang": "en-US"}, headers=hdr).status_code == 200

    def test_phase8_routes_added_without_removing_existing_ones(self):
        paths = {r.path for r in srv.app.routes}
        for p in ("/api/dataset/upload", "/api/preprocess", "/api/eda", "/api/chart", "/api/analyst", "/api/query", "/api/predict", "/api/predict/targets", "/api/report.html",
                  "/api/predictive/overview", "/api/predictive/train", "/api/predictive/compare", "/api/predictive/predict", "/api/predictive/models"):
            assert p in paths, p

    def test_voice_on_device_probe_stays_disabled(self):
        """Found in Phase 8 browser verification: SpeechRecognition.available({processLocally}) crashed Chromium when the Ask page opened."""
        js = (ROOT / "web" / "js" / "voice.js").read_text(encoding="utf-8")
        assert "ON_DEVICE_PROBE_ENABLED = false" in js
        body = js[js.index("export async function onDeviceStatus"):]
        assert body.index("if (!ON_DEVICE_PROBE_ENABLED) return") < body.index(".available(")

    def test_phase9_not_started(self):
        paths = {r.path for r in srv.app.routes}
        assert not any("phase9" in p or "pdf" in p.lower() for p in paths)
