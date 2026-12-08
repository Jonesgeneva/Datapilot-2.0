"""Phase 8 browser verification (Playwright/Chromium) against a running DataPilot server.
Usage: DP_URL=http://localhost:8767/ python tests/browser/e2e_phase8.py
Uses the real UI and the real backend (no mocks): speech is not involved in this phase."""
import asyncio, json, os
from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
SHOT = os.path.join(HERE, "screenshots8")
URL = os.environ.get("DP_URL", "http://localhost:8767/")
os.makedirs(SHOT, exist_ok=True)
results = []


def has(text, *keys):
    low = text.lower()
    return all(k.lower() in low for k in keys)


def chk(name, cond, detail=""):
    results.append((bool(cond), name, detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""), flush=True)


LEAK_CSV = "\n".join(["a,b,grp,y,y_copy,y_scaled"] + [f"{i%17},{(i*7)%23},{'ABC'[i%3]},{i*1.5+(i%5)},{i*1.5+(i%5)},{(i*1.5+(i%5))*2}" for i in range(120)])
UPLOAD_JS = """async ([csv, extra])=>{const sid=localStorage.getItem('dp_sid');const fd=new FormData();fd.append('file',new Blob([csv],{type:'text/csv'}),'leak.csv');
  for(const [k,v] of Object.entries(extra)) fd.append(k,v);
  const r=await fetch('/api/dataset/upload',{method:'POST',body:fd,headers:{'X-Session':sid}});if(!r.ok) throw new Error(await r.text());}"""


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(viewport={"width": 1440, "height": 900}, color_scheme="dark")
        pg = await ctx.new_page()
        errs, reqs = [], []
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errs.append("PAGEERROR " + str(e)))
        pg.on("request", lambda r: reqs.append((r.method, r.url.split("/api")[-1], r.post_data)) if "/api/predictive" in r.url else None)
        ntrain = lambda: sum(1 for r in reqs if r[1] == "/predictive/train")

        await pg.goto(URL); await pg.wait_for_timeout(500); await pg.click("#try"); await pg.wait_for_timeout(1200)
        chk("sidebar shows Predictive Analytics", "Predictive Analytics" in await pg.inner_text("#side"))
        await pg.goto(URL + "#/predict"); await pg.wait_for_selector("#pa-target", timeout=8000); await pg.wait_for_timeout(900)
        await pg.screenshot(path=f"{SHOT}/01_initial.png", full_page=True)
        chk("dataset info KPIs shown", "648" in await pg.inner_text(".pa-sum") and "original dataset" in await pg.inner_text(".pa-sum"))
        chk("empty state before training", "Train your first model" in await pg.inner_text("#pa-res"))
        chk("task suggestion with reason shown", "Suggested:" in await pg.inner_text("#pa-detect"))
        chk("exactly one task radio selected (user can change)", await pg.evaluate("[...document.querySelectorAll('input[name=pa-task]')].filter(r=>r.checked).length") == 1)
        chk("target not offered as its own feature", await pg.evaluate("![...document.querySelectorAll('#pa-feats .pa-fn')].some(e=>e.textContent===document.getElementById('pa-target').value)"))
        ft = await pg.inner_text("#pa-feats")
        chk("identifier/date columns shown disabled with a reason", "order_id" in ft and "row identifier" in ft and "order_date" in ft and "date/time" in ft)
        chk("form controls have labels", await pg.evaluate("[...document.querySelectorAll('#pa-form input:not([type=checkbox]):not([type=radio]), #pa-form select')].every(e=>e.labels&&e.labels.length>0)"))

        # ---- regression
        await pg.select_option("#pa-target", "profit"); await pg.wait_for_timeout(900)
        chk("target change -> regression suggested", "Regression" in await pg.inner_text("#pa-detect"))
        chk("regression radio selected", await pg.evaluate("document.querySelector('input[name=pa-task][value=regression]').checked"))
        mh = await pg.inner_html("#pa-model")
        chk("model list switches to regression models", "Linear Regression" in mh and "Logistic" not in mh)
        chk("profit excluded from features after switching", not await pg.evaluate("[...document.querySelectorAll('#pa-feats .pa-fn')].some(e=>e.textContent==='profit')"))
        await pg.select_option("#pa-model", "random_forest"); await pg.fill("#pa-p0", "40"); await pg.fill("#pa-seed", "7")
        await pg.click("#pa-train"); await pg.wait_for_selector("#pa-avp canvas, #pa-avp svg", timeout=60000); await pg.wait_for_timeout(600)
        t = (await pg.inner_text("#pa-res"))
        chk("regression metrics shown (R², RMSE, MAE)", all(k in t for k in ("R²", "RMSE", "MAE")))
        chk("baseline shown", has(t, "Baseline RMSE"))
        chk("verdict callout shown", any(k in t for k in ("fit on this test split", "Weak signal", "Worse than")))
        chk("actual-vs-predicted, residual and importance charts rendered", all([await pg.locator(f"{s} canvas, {s} svg").count() for s in ("#pa-avp", "#pa-resid", "#pa-imp")]))
        chk("explainability note says associations, not causes", "not causes" in t)
        chk("train request carried explicit task, seed, params", any(r[1] == "/predictive/train" and json.loads(r[2])["task"] == "regression" and json.loads(r[2])["seed"] == 7 and json.loads(r[2])["params"]["n_estimators"] == 40 for r in reqs))
        await pg.screenshot(path=f"{SHOT}/02_regression.png", full_page=True)
        chk("trained-models counter updated", (await pg.inner_text("#pa-nmodels")).strip() == "1")

        # ---- predict (regression)
        await pg.click(".tabs button:has-text('Predict')"); await pg.wait_for_selector("#pa-fields input, #pa-fields select", timeout=8000)
        await pg.click("#pa-go"); await pg.wait_for_timeout(300)
        chk("predict with no values -> clear message, no request", "at least one feature" in await pg.inner_text("#pa-out") and not any(r[1] == "/predictive/predict" for r in reqs))
        num_idx = await pg.evaluate("[...document.querySelectorAll('#pa-fields input')][0].id")
        await pg.fill("#" + num_idx, "abc"); await pg.click("#pa-go"); await pg.wait_for_timeout(300)
        chk("non-numeric input rejected client-side", "enter a number" in await pg.inner_text("#pa-out"))
        await pg.click("#pa-fill"); await pg.click("#pa-go"); await pg.wait_for_selector(".pa-big", timeout=8000)
        v = await pg.inner_text(".pa-big")
        chk("regression prediction displayed (a real number)", v.replace(",", "").replace("-", "").replace(".", "").isdigit(), v)
        chk("prediction request reached the server", any(r[1] == "/predictive/predict" for r in reqs))
        await pg.screenshot(path=f"{SHOT}/03_predict_regression.png", full_page=True)
        await pg.fill("#" + num_idx, "99999999"); await pg.click("#pa-go"); await pg.wait_for_timeout(900)
        chk("out-of-range value yields extrapolation warning", "outside the range" in await pg.inner_text("#pa-out"))

        # ---- compare
        await pg.click("#pa-compare"); await pg.wait_for_selector("#pa-cmpchart canvas, #pa-cmpchart svg", timeout=90000); await pg.wait_for_timeout(500)
        t = (await pg.inner_text("#pa-res"))
        chk("comparison lists all three models on the same split", all(k in t for k in ("Linear Regression", "Decision Tree Regressor", "Random Forest Regressor")) and "Same split for every model" in t)
        chk("best model chosen on test set statement", "Best on the test set" in t and "training scores were not used" in t)
        chk("train-score column present for overfit context", has(t, "(train)"))
        await pg.screenshot(path=f"{SHOT}/04_compare.png", full_page=True)
        await pg.click("[data-use]"); await pg.wait_for_selector("#pa-fields", timeout=6000)
        chk("'Use' switches to Predict tab with that model", await pg.locator("#pa-active").count() == 1)

        # ---- classification with imbalance
        await pg.select_option("#pa-target", "is_returned"); await pg.wait_for_timeout(1300)
        chk("bool target -> classification suggested", "Classification" in await pg.inner_text("#pa-detect"))
        chk("imbalance warning surfaced before training", "imbalanced" in (await pg.inner_text("#pa-issues")).lower())
        await pg.select_option("#pa-model", "logistic")
        await pg.click("#pa-train"); await pg.wait_for_selector("#pa-cm canvas, #pa-cm svg", timeout=60000); await pg.wait_for_timeout(500)
        t = (await pg.inner_text("#pa-res"))
        chk("classification metrics (accuracy, F1, precision, recall)", has(t, "Accuracy", "F1 (macro)", "Precision (macro)", "Recall (macro)"))
        chk("naive-baseline comparison shown honestly", has(t, "Baseline accuracy") and ("no better than the naive baseline" in t.lower() or "beats the naive baseline" in t.lower()))
        chk("confusion matrix + per-class table", "Per-class results" in t and await pg.locator("#pa-res table").count() >= 1)
        await pg.screenshot(path=f"{SHOT}/05_classification.png", full_page=True)
        await pg.click(".tabs button:has-text('Predict')"); await pg.wait_for_selector("#pa-fields", timeout=6000)
        await pg.click("#pa-fill"); await pg.click("#pa-go"); await pg.wait_for_selector(".pa-prob", timeout=8000)
        probs = await pg.eval_on_selector_all(".pa-prob b", "els=>els.map(e=>parseFloat(e.textContent))")
        chk("class probabilities displayed and sum to ~100%", abs(sum(probs) - 100) < 0.6, str(probs))
        await pg.screenshot(path=f"{SHOT}/06_predict_classification.png", full_page=True)

        # ---- invalid configuration
        await pg.click(".tabs button:has-text('Evaluation')")
        n0 = ntrain()
        await pg.fill("#pa-seed", "-5"); await pg.click("#pa-train"); await pg.wait_for_timeout(500)
        chk("invalid random state blocked with message, nothing sent", "Random state" in await pg.inner_text("#pa-issues") and ntrain() == n0)
        await pg.fill("#pa-seed", "42")
        await pg.click("#pa-none"); await pg.wait_for_timeout(800)
        chk("no features -> validation message", "at least one feature" in (await pg.inner_text("#pa-issues")).lower())
        await pg.click("#pa-train"); await pg.wait_for_timeout(400)
        chk("train blocked without features (no request sent)", ntrain() == n0)
        await pg.click("#pa-all")

        # ---- leakage dataset
        await pg.evaluate(UPLOAD_JS, [LEAK_CSV, {}])
        await pg.goto(URL + "#/overview"); await pg.reload(); await pg.wait_for_timeout(1200)
        await pg.goto(URL + "#/predict"); await pg.wait_for_selector("#pa-target", timeout=8000)
        await pg.select_option("#pa-target", "y"); await pg.wait_for_timeout(1600)
        iss = await pg.inner_text("#pa-issues")
        chk("leaked copy of target flagged as a blocking error in the UI", "y_copy" in iss and "cannot be used to predict the target" in iss, iss[:200])
        await pg.click("#pa-train"); await pg.wait_for_timeout(1500)
        chk("server refuses to train with a leaked feature (nothing trained)", await pg.locator("#pa-res .kpi").count() == 0)
        await pg.screenshot(path=f"{SHOT}/07_leakage.png", full_page=True)
        await pg.evaluate("document.querySelectorAll('#pa-feats input').forEach(i=>{ if(['y_copy','y_scaled'].includes(i.closest('label').querySelector('.pa-fn').textContent) && i.checked) i.click(); })")
        await pg.wait_for_timeout(1300)
        await pg.click("#pa-train"); await pg.wait_for_selector("#pa-avp canvas, #pa-avp svg", timeout=60000)
        chk("training succeeds after removing leaked columns", "R²" in await pg.inner_text("#pa-res"))

        # ---- chunk-based dataset refused
        await pg.evaluate(UPLOAD_JS, [LEAK_CSV, {"threshold_mb": "0.00001", "chunk_size": "50"}])
        await pg.goto(URL + "#/overview"); await pg.reload(); await pg.wait_for_timeout(1200)
        await pg.goto(URL + "#/predict"); await pg.wait_for_timeout(1300)
        txt = await pg.inner_text("main")
        chk("chunk-based dataset: clear refusal, no training controls", "not implemented" in txt and await pg.locator("#pa-train").count() == 0, txt[:200])
        await pg.screenshot(path=f"{SHOT}/08_chunked.png")

        # ---- back on the demo data: mobile, theme, earlier phases
        await pg.evaluate("fetch('/api/dataset/reset',{method:'POST',headers:{'X-Session':localStorage.getItem('dp_sid')}})")
        await pg.goto(URL); await pg.reload(); await pg.wait_for_timeout(800)
        await pg.click("#try"); await pg.wait_for_timeout(1200)
        await pg.goto(URL + "#/predict"); await pg.wait_for_selector("#pa-target"); await pg.wait_for_timeout(700)
        await pg.select_option("#pa-target", "profit"); await pg.wait_for_timeout(900)
        await pg.click("#pa-train"); await pg.wait_for_selector("#pa-avp canvas, #pa-avp svg", timeout=60000)
        await pg.set_viewport_size({"width": 390, "height": 844}); await pg.wait_for_timeout(1600)
        over = await pg.evaluate("""[...document.querySelectorAll('#pa-form *, #pa-res *, .pa-sum *')].filter(e=>{const r=e.getBoundingClientRect();const tw=e.closest('.tw');return r.width>0&&r.right>window.innerWidth+1&&!tw}).map(e=>e.tagName+'#'+e.id+'.'+String(e.className).slice(0,30)).slice(0,6)""")
        chk("no horizontal overflow inside Phase 8 components at 390px", not over, str(over))
        await pg.screenshot(path=f"{SHOT}/09_mobile.png", full_page=True)
        await pg.set_viewport_size({"width": 1440, "height": 900}); await pg.click("#theme"); await pg.wait_for_timeout(900)
        await pg.screenshot(path=f"{SHOT}/10_light.png", full_page=True)
        chk("light theme renders results", "R²" in await pg.inner_text("#pa-res"))
        for route, sel in [("#/overview", "main"), ("#/studio", "main"), ("#/insights", "main"), ("#/visualize", "main"), ("#/analyst", "main"), ("#/ask", "#mic"), ("#/report", "main")]:
            await pg.goto(URL + route); await pg.wait_for_timeout(900)
            chk(f"earlier page still loads: {route}", await pg.locator(sel).count() >= 1 and len((await pg.inner_text("main")).strip()) > 20)
        await pg.goto(URL + "#/report"); await pg.wait_for_timeout(900)
        chk("report page still lists the predictive baseline", "Predictive baseline" in await pg.inner_text("main"))
        # the deliberate leakage test makes the server answer 422 and the page logs it; anything else is a real error
        unexpected = [e for e in errs if "422" not in e and "cannot be used to predict the target" not in e]
        chk("no unexpected console/page errors during the whole run", not unexpected, str(unexpected[:3]))
        await b.close()
    bad = [r for r in results if not r[0]]
    print(f"\nTOTAL {len(results)} checks, {len(results) - len(bad)} passed, {len(bad)} failed")
    for r in bad:
        print("  FAILED:", r[1], r[2][:240])


asyncio.run(main())
