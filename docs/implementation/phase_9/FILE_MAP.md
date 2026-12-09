# DataPilot 3.0 — Phase 9 File Map (snapshots in `snapshots/`)
| File | Status | Purpose |
|---|---|---|
| `server/reportgen.py` | new | report service: config, collection, summary, HTML/PDF/CSV renderers, charts, safe filenames |
| `server/report.py` | edited | delegates to reportgen (original backed up) |
| `server/main.py` | edited | `Session.pred_full/pred_compare`, `/api/report/*`, filename sanitising, reset of report inputs on preprocess |
| `server/predictive.py` | edited (1 line) | `report_summary` includes `model_id` |
| `web/js/report-core.js` | new | pure UI logic (Node-tested) |
| `web/js/views/report.js` | rewritten | Report page (original backed up) |
| `web/css/app.css` | appended | `.rp-*` styles |
| `requirements.txt` | edited | `reportlab>=4.0` |
| `tests/test_phase9.py` | new | 85 tests |
| `tests/js/report_core.test.mjs` | new | 10 Node tests |
| `tests/browser/e2e_phase9.py` | new | 74-check real-browser run (+ `screenshots9/`) |
| `README.md`, `docs/implementation/IMPLEMENTATION_INDEX.md` | edited | status |
| `DataPilot_Phase_9_Documentation.docx` | new | Word report |
Unchanged: `modules/`, `utils/`, `web/js/main.js`, `web/js/store.js`, Phase 0–8 behaviour and tests. Backup of every edited original: `docs/implementation/phase_9_pre_edit_backup_20261102_042141/`.
