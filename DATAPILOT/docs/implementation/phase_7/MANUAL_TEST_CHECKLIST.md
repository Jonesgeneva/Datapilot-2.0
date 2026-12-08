# Phase 7 — Manual Browser Test Checklist (real hardware)
Use Chrome or Edge on a machine with a microphone and internet. Start with `python run.py`, load the demo dataset, open **Ask Data**. Tick each box and note the browser/version.

## A. Setup and support
- [ ] Mic button enabled; language selector and privacy note visible; **nothing records on page load** (no browser mic indicator).
- [ ] Voice settings shows browser, service (Google/Microsoft) and "needs internet".
- [ ] In Firefox: mic disabled with a clear explanation; typing still works.

## B. Microphone permission
- [ ] First mic click shows the DataPilot consent dialog; **Cancel** starts nothing.
- [ ] Accept → browser permission prompt appears; **Allow** → recording starts.
- [ ] Block the mic in site settings → clear "Microphone blocked" message, no crash; unblock → works again.
- [ ] Unplug/disable the mic → "No microphone found" message.

## C. Recording
- [ ] Status shows Listening, timer, animated bars, live interim text.
- [ ] Say "show top five records by profit" → stop (Done or silence) → review panel appears.
- [ ] Text is editable; "five → 5" note shown with "Use my exact words" toggle.
- [ ] Nothing is sent until **Run query** (or Enter). Check DevTools Network: no `/api/query` yet.
- [ ] Stay silent → "I didn't hear anything" with retry. Esc/Cancel/Discard all close without querying.
- [ ] Turn off Wi-Fi mid-use → "Speech service unreachable… needs internet" message.
- [ ] Mumble/noisy speech → low-confidence warning, still not auto-submitted.
- [ ] Navigate to another page while recording → mic indicator in the browser tab disappears.

## D. Languages
- [ ] Switch to Tamil (ta-IN) and speak a Tamil sentence: text appears (if the browser supports it) with the "English questions only" warning; the answer shows the advisory.
- [ ] Unsupported language → "Language not supported" message.

## E. Query
- [ ] Edit the text, press Run query → Network shows one `POST /api/query` with `input_mode:"voice"`, `lang`; answer card shows a voice badge and table/chart as for typed queries.
- [ ] Typed question still works.

## F. Speech output
- [ ] Per-answer **Listen** reads one headline sentence (no intent/confidence jargon; says the table is on screen).
- [ ] **Stop speaking** (header and per-answer) stops immediately.
- [ ] **Speak answers** on → new answers auto-read; off → silent. Preference survives reload.
- [ ] Voice settings: choose a voice, change speed, **Test voice**.
- [ ] Browser/OS with no English voice → graceful message, no error.
- [ ] Navigating away or starting a recording stops speech.

## G. Privacy
- [ ] DevTools Network during a voice query shows no request containing dataset rows and no audio upload to the DataPilot server.
- [ ] Withdraw consent in Voice settings → next mic click asks again.
