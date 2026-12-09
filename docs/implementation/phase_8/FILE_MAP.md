# DataPilot 3.0 — Phase 8 File Map (snapshots in `snapshots/`)
| File | Status | Purpose |
|---|---|---|
| `server/predictive.py` | new | predictive engine (detect, validate, leakage, prepare, split, train, evaluate, compare, predict, explain) |
| `server/main.py` | edited | `Session.models`, `/api/predictive/*`, `_frame`/`_guard` helpers |
| `web/js/predictive-core.js` | new | pure UI logic (Node-tested) |
| `web/js/views/predict.js` | rewritten | Predictive Analytics page (original backed up) |
| `web/js/main.js` | edited | nav label "Predictive Analytics" |
| `web/js/voice.js` | edited | on-device probe disabled (Phase 7 defect fix, see addendum) |
| `web/css/app.css` | appended | `.pa-*` styles, grid shrink/stack rules |
| `tests/test_phase8.py` | new | 153 tests |
| `tests/js/predictive_core.test.mjs` | new | 15 Node tests |
| `tests/browser/e2e_phase8.py` | new | 52-check real-browser run (+ `screenshots8/`) |
| `README.md`, `requirements.txt`(unchanged), `IMPLEMENTATION_INDEX.md` | edited | status |
Unchanged: `modules/`, `utils/`, `server/predict.py`, Phase 0–7 behaviour.
