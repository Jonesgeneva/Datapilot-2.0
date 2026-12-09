# DataPilot 3.0 — Phase 7 File Map
Snapshots of the exact working files are in `snapshots/`.

| File | Status | Purpose | Key contents | Consumers |
|---|---|---|---|---|
| `web/js/voice-core.js` | new | pure logic, DOM-free | `LANGUAGES`, `detectSupport`, `classifyRecognitionError`, `evaluateTranscript`, `normalizeTranscript`, `speakableText`, `chooseVoice`, `clampRate` | `voice.js`, `ask.js`, Node tests |
| `web/js/package.json` | new | `{"type":"module"}` so Node can import the ESM for tests | | tests |
| `web/js/voice.js` | new | browser controllers | `Recognizer`, `speaker`, `prefs`, `support`, `micPermission`, `onDeviceStatus` | `ask.js` |
| `web/js/views/ask.js` | rewritten | Ask Data UI with voice | mic, language, consent, status, review, errors, settings, Listen/Stop | router |
| `web/js/main.js` | edited | dispatches `dp:leave` before view disposal | | `ask.js` |
| `web/js/icons.js` | edited | +10 icons | | UI |
| `web/css/app.css` | appended | Phase 7 styles | | UI |
| `server/voice.py` | new | `clean_query_text`, `clean_lang`, `advisory`, `MAX_QUERY_CHARS=500` | | `server/main.py` |
| `server/main.py` | edited | `QueryReq` + `input_mode`, `lang`; cleaned query; advisory notes | still calls Phase 6 unchanged | clients |
| `tests/test_phase7.py` | new | 51 tests | | pytest |
| `tests/js/voice_core.test.mjs` | new | 15 Node tests | | node |
| `tests/fixtures/voice_phrases.json` | new | shared spoken→normalised→Phase 6 intent fixture | | both test suites |
| `tests/browser/e2e_phase7.py`, `mock_speech.js` | new | Playwright run with mocked Web Speech API (94 checks) | | manual/CI |
| `README.md`, `IMPLEMENTATION_INDEX.md` | edited | status/roadmap | | |

Unchanged: `modules/`, `utils/`, Phase 0–6 behaviour.
