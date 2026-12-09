# DataPilot 3.0 — Phase 8 Implementation Report: Predictive Analytics

**Status:** Implemented and verified (unit, API, Node and real-browser tests). Limitations are listed in §10.

## 1. Pre-edit audit (summary)
- A lean "Predict Lab" baseline already existed (`server/predict.py`, `web/js/views/predict.js`, `GET /api/predict/targets`, `POST /api/predict`) with no tests. It could not choose features, confirm the task, set seed/hyper-parameters, compare models, predict from new values, or screen for leakage, and it fed the date column `order_date` into the model as a categorical feature.
- There is **no database** in the project (sessions are in memory), so none was added. Trained models are kept in the in-memory session only.
- Backups before editing: `docs/implementation/phase_8_pre_edit_backup_20261101_072304/` (never overwritten).

## 2. Architecture
| Layer | File | Role |
|---|---|---|
| Engine | `server/predictive.py` (new) | task detection, column profiling, validation, leakage screening, preparation, split, pipeline build, training, evaluation, comparison, prediction, explainability, model records |
| API | `server/main.py` (edited) | `/api/predictive/*` endpoints, `Session.models`, chunk-mode refusal, safe error handling |
| UI logic | `web/js/predictive-core.js` (new) | formatting, client pre-flight validation, form parsing, verdict wording (Node-tested) |
| UI | `web/js/views/predict.js` (rewritten), `web/css/app.css` (appended), `web/js/main.js` (label) | Predictive Analytics page |
| Legacy | `server/predict.py`, `/api/predict*` | unchanged; kept so earlier clients keep working. Training in the new page also fills `session.prediction` so the Report page still lists a predictive baseline |

### API
`GET /api/predictive/overview` · `POST detect-task` · `POST validate` · `POST train` · `POST compare` · `POST predict` · `GET models` · `GET|DELETE models/{id}`. Errors: 422 with a readable message (validation), 404 unknown/expired model, 409 no dataset or chunk-based dataset, 500 generic (details only in the server log; no paths or tracebacks are returned).

## 3. Machine-learning workflow
1. **Detect task** from dtype and cardinality (bool/text → classification; 2 values → classification; few whole numbers → classification *medium confidence, confirm*; many numeric values → regression). The UI shows the suggestion and reason; the user confirms or changes it, and training requires an explicit task.
2. **Validate** target, features, task, test size, seed and hyper-parameters (see §5).
3. **Prepare** a *copy* of the needed columns: drop rows with no target, optionally drop exact duplicates, deterministic sample if above 50,000 rows. The uploaded dataset is never modified.
4. **Split** with `train_test_split(random_state=seed)`; stratified for classification when every class is large enough, otherwise a warning is shown.
5. **Fit** a scikit-learn `Pipeline(ColumnTransformer → estimator)`: numeric = median imputation (+ standard scaling for linear/logistic only); categorical = most-frequent imputation + one-hot (unknown categories ignored). **All statistics are fitted on the training rows only** (tested by comparing the fitted imputer's median with the training-split median).
6. **Evaluate** on the held-out test rows and report a naive baseline, train-vs-test gap and warnings.
7. **Predict** from user values with the *same fitted pipeline* (the pipeline object is the model).

Phase 2's `preprocessor.py` is deliberately **not** used inside training: it fits imputers/encoders/scalers on the whole frame, which would leak test statistics. The sklearn pipeline is used instead.

## 4. Algorithms
Regression: Linear Regression, Decision Tree Regressor, Random Forest Regressor. Classification: Logistic Regression, Decision Tree Classifier, Random Forest Classifier. (The earlier Gradient Boosting option remains only in the legacy route.) Tunable settings: trees (10–300), max depth (1–30), min samples per leaf (1–200), logistic C (0.001–1000), balanced class weights (classification). Seed 0–2,147,483,647; test split 10–50%. Anything else is rejected.

## 5. Safeguards (each is covered by a test)
- Target must exist; cannot be a feature; constant target rejected; too few usable rows (<30) rejected; missing-target rows counted and reported.
- Features must exist, be unique, ≤60 columns; constant, all-missing, date/time, identifier-like and high-cardinality (>50 categories) columns are blocked with the column named.
- **Leakage screening:** exact or linear copies of the target (|r| ≥ 0.9999) are *blocking errors*; |r| ≥ 0.95, features that alone almost perfectly determine the target, and features whose name contains the target's name (whole words) are *warnings* attached to the result and the verdict. Screening is a heuristic and cannot detect every leak.
- **Cost limits:** 50,000 training rows (sampled with a warning), 600 encoded inputs, 300 trees, a cost cap of rows × inputs × trees ≤ 2×10⁹, 12 models per session (oldest evicted).
- **Chunk-based datasets are refused** (HTTP 409) with an explanation; chunk-based training is not implemented and is not claimed.
- Model ids must match `^[0-9a-f]{12}$` and exist in the caller's own session; models are never written to disk and no file is ever deserialised (no pickle/joblib, `eval`, `exec` or file access in `predictive.py` — enforced by a test).
- Prediction inputs: unknown features rejected; numbers must be finite; booleans/categories validated; out-of-range numbers and unseen categories produce visible warnings; blanks are imputed and reported.

## 6. Evaluation
Regression: MAE, MSE, RMSE, R² (undefined R² is shown as "undefined", never 0) plus mean-prediction baseline, actual-vs-predicted sample, residual histogram. Classification: accuracy, balanced accuracy, precision/recall/F1 (macro and weighted; positive-class values for binary), per-class table, confusion matrix, majority-class baseline; undefined precision (class never predicted) is flagged. Comparison ranks models by a user-selected **test-set** metric on one shared split and shows train scores only as overfitting context; close results are flagged as not reliable. Importance: tree impurity importance or standardised coefficients, folded back to original columns, labelled as associations, not causes.

## 7. Actual results on `data/sample_retail_orders.csv` (seed 42, 20% test)
Regression, target `profit` (features: 10 usable columns, 8 duplicate rows removed):
| Model | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 0.698 | 69.55 | 41.73 |
| Decision Tree Regressor | 0.814 | 54.51 | 31.22 |
| **Random Forest Regressor** (best by test RMSE) | 0.923 | 35.04 | 20.32 |

Classification, target `is_returned` (binary, 5.5% positive): accuracy 0.945 / 0.914 / 0.938 (logistic / tree / forest) vs a **0.945 majority baseline**; macro F1 0.49 / 0.48 / 0.48. None beats the baseline, so the page says so. Target `category` (multiclass): accuracy 0.17 / 0.23 / 0.14 vs 0.219 baseline — no useful signal. These are properties of the synthetic demo data (returns and category are random), not defects.

## 8. Test results (actual runs)
| Suite | Command | Result |
|---|---|---|
| Phase 8 Python | `python -m pytest tests/test_phase8.py` | 153 passed |
| Full regression (Phases 0–8) | `python -m pytest tests` | **283 passed** (130 earlier + 153 new) |
| Node | `node --test tests/js/voice_core.test.mjs tests/js/predictive_core.test.mjs` | 30 / 30 passed (15 + 15) |
| Browser, Phase 8 (real Chromium, real backend) | `python tests/browser/e2e_phase8.py` | **52 / 52 checks** |
| Browser, Phase 7 re-run (mocked speech) | `python tests/browser/e2e_phase7.py` | 94 / 94 checks |

Run `pytest tests`, not bare `pytest` (bare runs also collect archived copies under `docs/`). Server start-up verified with `python -m uvicorn server.main:app --port 8767` (HTTP 200).

## 9. Defects found during Phase 8 and fixed
- Empty model list in compare silently fell back to all models → now rejected.
- Leakage screen ran for invalid target/task combinations → skipped; name check matched letters inside words (target `y` flagged `city`) → whole-word matching.
- Coefficient extraction crashed for 1-D linear coefficients → fixed.
- Mobile layout: single-column grid could not shrink (horizontal overflow) and chart pairs did not stack → fixed (Phase 8 CSS only).
- **Phase 7 defect found by the real-browser run:** the Ask page crashed the Chromium tab because Phase 7 called the experimental `SpeechRecognition.available({processLocally:true})` on every page open. The mocked Phase 7 tests could not reveal it. The probe is now disabled (`ON_DEVICE_PROBE_ENABLED = false` in `web/js/voice.js`; regression test added). See `ADDENDUM_PHASE7_FIX.md`; the archived Phase 7 folder was left untouched.

## 10. Known limitations
1. Training is a single synchronous request: there is no step-by-step progress bar, only a status panel while it runs.
2. Trained models live in memory for the browser session only and are lost when the server restarts or the dataset is replaced. No database was introduced.
3. Chunk-based (large) datasets are refused; training is capped at 50,000 rows with sampling above that.
4. One random split per run; no cross-validation or hyper-parameter search. Results can vary with the seed.
5. Leakage screening is heuristic (correlation, purity, names) and may miss indirect leaks (for example `sales_amount` when predicting `profit` is related by construction but was not flagged).
6. Date columns are not supported as features (derive numeric parts first); no time-series forecasting.
7. Probabilities are model scores and are not calibrated.
8. Pre-existing and unchanged: the global top bar is ~80 px wider than a 390 px phone screen on every page.
9. Phase 9 (reports) was not started; known Phase 9 issues from the earlier audit remain.
