# DataPilot 3.0 — Phase 7 Implementation Report: Advanced Voice-Based Interaction

**Status:** Implemented and verified in a mocked-API browser run. **Not verified with a real microphone, real speech service or real system voices** (see §8).

## 1. Objective
Let users ask data questions by voice and optionally hear the answer, without creating a second NL engine, without sending dataset contents to speech services, and without ever running a query the user has not confirmed.

## 2. Pre-edit audit (summary)
- Ask Data (`web/js/views/ask.js`) had typed input only; `POST /api/query` already wrapped Phase 6 (`parse_nl_query` → `execute_analytical_query`).
- No voice code, no language handling, no speech-output code existed.
- Backups taken before editing: `docs/implementation/phase_7_pre_edit_backup_20261031_064058/` (never overwritten).

## 3. Architecture
```
 mic click ─► consent (first use) ─► permission check ─► Recognizer (voice.js, Web Speech API)
                                                            │ live interim text
                                                            ▼
                         Review panel (editable text, confidence, warnings, "adjusted" note)
                                                            │ user presses Run query / Enter
                                                            ▼
        POST /api/query {query, input_mode:"voice", lang}  ──►  server/voice.py (clean/validate)
                                                            ──►  parse_nl_query → execute_analytical_query   (Phase 6, unchanged)
                                                            ▼
                         Existing answer card (+ voice badge) ─► optional speech (speechSynthesis)
```
| Layer | File | Role |
|---|---|---|
| Pure logic (no DOM) | `web/js/voice-core.js` | language list, browser/support detection, error classification, transcript evaluation, number-word normalisation, speakable-text builder, voice choice |
| Browser controllers | `web/js/voice.js` | `Recognizer` state machine, `speaker`, preferences (localStorage, try/catch) |
| UI | `web/js/views/ask.js`, `web/css/app.css` | mic, language select, status, review, settings, consent, Listen/Stop |
| Backend hardening | `server/voice.py`, `server/main.py` | text cleaning/length limit, language tag validation, `input_mode`/`lang` echo, English-only advisory |

## 4. Browser APIs
- `SpeechRecognition` / `webkitSpeechRecognition` (continuous=false, interim results, 3 alternatives, `lang`).
- `speechSynthesis` / `SpeechSynthesisUtterance` for output; `navigator.permissions` (best effort) to read microphone state.
- Optional Chrome on-device recognition (`SpeechRecognition.available`, `processLocally`) is **feature-detected only and unverified**; it is off unless the user enables it in Voice settings.
- DataPilot does **not** use `getUserMedia` or `MediaRecorder`; it never holds raw audio (enforced by a test).

## 5. Language support
Selector offers English (US/UK/India) and Tamil, Hindi, Telugu, Kannada, Malayalam, Marathi, Bengali, Gujarati. Support depends on the browser and its speech service; the UI says so and reports `language-not-supported` clearly. **The Phase 6 query engine understands English only**, so non-English transcripts are shown and sent, but the answer carries an "English questions only" advisory. No translation layer was added (it would need an external service).

| Browser | Recognition | Notes |
|---|---|---|
| Chrome / Edge (desktop, Android) | Yes | audio goes to the vendor's online speech service; internet required |
| Safari | Partial/varies | Apple service; not tested |
| Firefox | No | mic disabled with an explanation; typing still works |

## 6. Privacy and safety (as implemented)
- Recording starts **only** on a mic click, after a one-time consent dialog explaining that the browser sends audio to an online speech service (Google/Microsoft/Apple) and needs internet.
- Never auto-submits: every voice query goes through the review panel; low-confidence or empty results are flagged and nothing is sent until the user presses Run query / Enter. Exactly one call site sends `mode:"voice"` (tested).
- Dataset contents are never passed to speech APIs; only the spoken question text reaches `/api/query`. Spoken answers contain only the headline sentence (no intent, confidence or operation metadata).
- No audio is stored, uploaded or logged; no audio endpoint exists (tested; audio payloads rejected with 422). Preferences (language, voice, speed, consent) live in localStorage only; consent can be withdrawn in Voice settings.
- Recording stops on Esc, Cancel, navigation, page unload, and after 20 s.

## 7. Phase 6 integration
Voice reuses `POST /api/query` and the Phase 6 functions unchanged (a test asserts the server calls the same `parse_nl_query` object and checks arguments via spies). `input_mode` and `lang` are optional, so Phase 0–6 clients remain compatible.

## 8. Test results (actual)
| Suite | Command | Result |
|---|---|---|
| Phase 7 Python | `python -m pytest tests/test_phase7.py` | 51 passed |
| Full regression | `python -m pytest tests` | **130 passed** (79 Phase 0–6 + 51 Phase 7) |
| JS logic | `node --test tests/js/voice_core.test.mjs` | 15 / 15 passed |
| Browser (Playwright Chromium, **mocked** SpeechRecognition/speechSynthesis) | `python tests/browser/e2e_phase7.py` | **94 / 94 checks passed**, no console or page errors |

Note: run `pytest tests`, not bare `pytest`; bare `pytest` also collects archived snapshot copies under `docs/` and fails on duplicate module names (pre-existing archive layout).

Browser checks cover: consent, denied/blocked permission, no-speech, network, audio-capture and unsupported-language errors, live interim text, editable review, number-word normalisation, low confidence not auto-submitted, Discard/Esc/Cancel/Done, leaving the page, Tamil flow, forwarding of edited text with `input_mode`/`lang`, speech on/off, per-answer Listen/Stop, settings panel, keyboard access, Firefox-like and no-API browsers, no `speechSynthesis`, light theme, 390 px layout of the voice controls. Screenshots: `verification/screenshots/`.

## 9. Known limitations (honest)
1. **Not tested with a real microphone, real Google/Microsoft speech service or real voices.** The browser run uses a scripted mock of the Web Speech API; recognition accuracy, real permission prompts and voice quality are unverified. Use `MANUAL_TEST_CHECKLIST.md`.
2. Chrome on-device recognition: detected but unverified.
3. Phase 6 is English-only and was not modified. It does not parse number words (the browser normalises "five" → 5 and shows the change), and does not treat "over" as an operator: "unit price is over 1250" silently becomes a plain row count. Use "above"/"greater than".
4. `TOP_N` uses `keep="all"`, so ties can return more rows than N.
5. Pre-existing, not changed: the global top bar is wider than 390 px (page scrolls horizontally ~80 px on phones, on every page including Overview). The Phase 7 controls themselves fit.
6. Sessions are in-memory only (no database), as before.
7. Phase 8/9 issues from the earlier audit (leakage/persistence, report-iframe XSS) are out of scope and untouched.

## 10. Defects found and fixed during verification
- Voice review buttons were partly hidden behind the sticky composer; the panel now scrolls into view (regression check added).
- Earlier in the phase: `sales_amount` spoken as "salesamount"; decimal number-word noise; fragile status hack replaced by state-driven painting; privacy test now ignores comments.
