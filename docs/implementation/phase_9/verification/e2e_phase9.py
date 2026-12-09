"""Phase 9 browser verification (Playwright/Chromium) against a running DataPilot server — real UI, real backend, no mocks.
Usage: DP_URL=http://localhost:8770/ python tests/browser/e2e_phase9.py
Outputs: screenshots in tests/browser/screenshots9/, downloaded exports in tests/browser/screenshots9/downloads/."""
import asyncio, io, json, os, re, subprocess, zipfile
from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
SHOT = os.path.join(HERE, "screenshots9"); DL = os.path.join(SHOT, "downloads")
URL = os.environ.get("DP_URL", "http://localhost:8770/")
os.makedirs(DL, exist_ok=True)
results = []


def chk(name, cond, detail=""):
    results.append((bool(cond), name, detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""), flush=True)


API = """async ([path, body])=>{const sid=localStorage.getItem('dp_sid');const r=await fetch('/api'+path,{method:'POST',headers:{'X-Session':sid,'Content-Type':'application/json'},body:JSON.stringify(body)});return [r.status,(await r.text()).slice(0,200)];}"""
UPLOAD = """async ([csv,name])=>{const sid=localStorage.getItem('dp_sid');const fd=new FormData();fd.append('file',new Blob([csv],{type:'text/csv'}),name);
  const r=await fetch('/api/dataset/upload',{method:'POST',body:fd,headers:{'X-Session':sid}});return r.status;}"""
HOSTILE = "\n".join(["<img src=x onerror=window.__pwned=1>,note,v"] + [f"{i%9},=cmd|'/C calc'!A0,{(i*3)%11}" for i in range(80)])


async def save(dl, name):
    path = os.path.join(DL, name); await dl.save_as(path); return path


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(viewport={"width": 1440, "height": 900}, color_scheme="dark", accept_downloads=True)
        pg = await ctx.new_page()
        errs = []
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errs.append("PAGEERROR " + str(e)))
        pg.on("dialog", lambda d: (errs.append("DIALOG " + d.message), asyncio.ensure_future(d.dismiss())))

        # ---------- startup, sample dataset, empty report page
        await pg.goto(URL); await pg.wait_for_timeout(500); await pg.click("#try"); await pg.wait_for_timeout(1500)
        chk("app serves UI and sample dataset loads", "648" in await pg.inner_text("body"))
        nav = await pg.inner_text("#side")
        chk("sidebar has Report entry", "Report" in nav)
        await pg.goto(URL + "#/report"); await pg.wait_for_selector("#rp-form", timeout=8000); await pg.wait_for_timeout(600)
        await pg.screenshot(path=f"{SHOT}/01_report_initial.png", full_page=True)
        chk("title/dataset defaults filled", "sample_retail_orders" in await pg.input_value("#rp-title") and await pg.input_value("#rp-ds") == "sample_retail_orders.csv")
        chk("nine section checkboxes, all checked by default", await pg.evaluate("[...document.querySelectorAll('input[name=rp-sec]')].filter(x=>x.checked).length") == 9)
        body = await pg.inner_text(".rp-cfg")
        chk("sections without results are tagged 'not run yet'", body.lower().count("not run yet") == 5, str(body.lower().count("not run yet")))
        chk("selection note explains what will be marked not generated", "marked" in await pg.inner_text("#rp-selnote") and "Predictive analytics" in await pg.inner_text("#rp-selnote"))
        chk("form controls are labelled", await pg.evaluate("[...document.querySelectorAll('#rp-form input:not([type=checkbox]), #rp-form textarea, #rp-tbl')].every(e=>(e.labels&&e.labels.length>0)||e.getAttribute('aria-label'))"))
        chk("PDF button enabled, CSV disabled before generation", not await pg.is_disabled("#rp-pdf") and await pg.is_disabled("#rp-csv"))
        chk("preview frame hidden and empty state shown", await pg.is_hidden("#rp-frame") and "Generate report" in await pg.inner_text("#rp-empty"))
        fa = await pg.evaluate("(()=>{const f=document.getElementById('rp-frame');return [f.getAttribute('sandbox'), f.sandbox.length, f.getAttribute('referrerpolicy')]})()")
        chk("preview iframe is fully sandboxed (empty sandbox attribute)", fa[0] == "" and fa[1] == 0 and fa[2] == "no-referrer", str(fa))

        # ---------- client-side validation, no request sent
        reqs = []
        pg.on("request", lambda r: reqs.append(r.url) if "/api/report/" in r.url else None)
        await pg.fill("#rp-title", "   "); await pg.click("#rp-gen"); await pg.wait_for_timeout(300)
        chk("blank title -> clear message, no request", "Enter a report title" in await pg.inner_text("#rp-err") and not [u for u in reqs if "preview" in u])
        await pg.fill("#rp-title", "DataPilot Demo Report")
        await pg.click("#rp-none"); await pg.click("#rp-gen"); await pg.wait_for_timeout(300)
        chk("no sections -> clear message", "at least one report section" in await pg.inner_text("#rp-err"))
        await pg.click("#rp-pdf"); await pg.wait_for_timeout(300)
        chk("download buttons validate too (no request)", not [u for u in reqs if "/report/pdf" in u])
        await pg.click("#rp-all")

        # ---------- first report with only the dataset profile (honest "not generated" sections)
        await pg.fill("#rp-author", "Priya Sharma"); await pg.fill("#rp-desc", "Quarterly retail order analysis.")
        await pg.click("#rp-gen"); await pg.wait_for_selector("#rp-frame:not([hidden])", timeout=60000); await pg.wait_for_timeout(1000)
        fr = pg.frame_locator("#rp-frame")
        chk("status line shows generation time", "Generated" in await pg.inner_text("#rp-status"))
        txt = await fr.locator("body").inner_text()
        chk("preview shows title, author, description", all(k in txt for k in ("DataPilot Demo Report", "Priya Sharma", "Quarterly retail order analysis.")))
        chk("preview has contents and 9 sections", "Contents" in txt and all(f"{i}." in txt for i in range(1, 10)))
        chk("missing sections say 'not generated' / were not run (nothing invented)", "Predictive analytics was not performed" in txt and "Preprocessing was NOT performed" in txt and "Run Insights (EDA)" in txt)
        chk("charts present in preview", await fr.locator("img.fig").count() >= 5)
        chk("charts actually decoded (naturalWidth > 0)", all(w > 100 for w in await fr.locator("img.fig").evaluate_all("els=>els.map(e=>e.naturalWidth)")))
        chk("summary callout lists unrun sections", "not generated" in (await pg.inner_text("#rp-sum")).lower())
        await pg.screenshot(path=f"{SHOT}/02_report_generated_minimal.png", full_page=False)

        # ---------- run every earlier analysis through the real backend, then regenerate
        for path, body_ in [("/preprocess", {}), ("/eda", {}), ("/analyst", {}), ("/query", {"query": "average of sales_amount"}), ("/query", {"query": "what is the maximum profit", "input_mode": "voice"}),
                            ("/predictive/train", {"target": "profit", "features": ["quantity", "unit_price", "discount_pct", "region", "category", "segment"], "task": "regression", "model": "random_forest"}),
                            ("/predictive/compare", {"target": "profit", "features": ["quantity", "unit_price", "discount_pct", "region", "category", "segment"], "task": "regression"})]:
            st, tx = await pg.evaluate(API, [path, body_]); chk(f"setup {path}", st == 200, tx)
        await pg.goto(URL + "#/overview"); await pg.wait_for_timeout(500); await pg.goto(URL + "#/report"); await pg.wait_for_selector("#rp-form"); await pg.wait_for_timeout(600)
        chk("all sections now available (no 'not run yet' tags)", (await pg.inner_text(".rp-cfg")).lower().count("not run yet") == 0)
        await pg.fill("#rp-title", "DataPilot Demo Report"); await pg.fill("#rp-author", "Priya Sharma")
        await pg.click("#rp-gen"); await pg.wait_for_function("document.querySelector('#rp-status').textContent.startsWith('Generated')", timeout=90000); await pg.wait_for_timeout(1200)
        fr = pg.frame_locator("#rp-frame"); txt = await fr.locator("body").inner_text()
        for k, lab in (("Executive summary", "exec summary"), ("Data preprocessing", "preprocessing"), ("Exploratory data analysis", "EDA"), ("AI Data Analyst insights", "analyst"),
                       ("Natural-language analytics", "queries"), ("Predictive analytics", "predictive"), ("Conclusion", "conclusion")):
            chk(f"preview includes {lab}", k in txt)
        chk("real results appear (model, metric, hypothesis disclaimer)", "Random Forest Regressor" in txt and "NOT been tested" in txt and "Model comparison" in txt and "Feature importance" in txt)
        kv = await pg.evaluate("[...document.querySelectorAll('#rp-sum .kpi')].map(k=>k.innerText.replace(/\\s+/g,' ').trim())")
        chk("every section generated with real results (no 'not generated' callout, KPI is 0)", "Sections without results" not in await pg.inner_text("#rp-sum") and any(x.startswith("0 ") or " 0 " in x for x in kv if "Not generated" in x or "NOT GENERATED" in x.upper()), str(kv))
        chk("CSV table list populated", await pg.evaluate("document.querySelectorAll('#rp-tbl option').length") > 8 and not await pg.is_disabled("#rp-csv"))
        await pg.screenshot(path=f"{SHOT}/03_report_full_preview.png", full_page=False)
        await pg.evaluate("document.querySelector('#rp-frame').scrollIntoView()"); await pg.screenshot(path=f"{SHOT}/04_report_full_page.png", full_page=True)

        # ---------- downloads
        async with pg.expect_download(timeout=90000) as d:
            await pg.click("#rp-pdf")
        dl = await d.value; pdf = await save(dl, dl.suggested_filename)
        chk("PDF filename safe and sensible", re.fullmatch(r"[A-Za-z0-9._-]+\.pdf", dl.suggested_filename) and dl.suggested_filename == "DataPilot_Demo_Report.pdf", dl.suggested_filename)
        raw = open(pdf, "rb").read()
        chk("PDF is a real PDF", raw[:5] == b"%PDF-" and len(raw) > 100000, str(len(raw)))
        info = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        chk("PDF has many pages and title/author metadata", pages >= 10 and "DataPilot Demo Report" in info and "Priya Sharma" in info, info[:200])
        ptxt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout
        chk("PDF title page, contents, page numbers, footer date", all(k in ptxt for k in ("Contents", "Priya Sharma", "Generated:", "Page 2", "Page 3")))
        chk("PDF sections with real content", all(k in ptxt for k in ("Executive summary", "Dataset overview", "Random Forest Regressor", "Model comparison", "Conclusion")))
        imgs = subprocess.run(["pdfimages", "-list", pdf], capture_output=True, text=True).stdout.strip().splitlines()
        chk("PDF embeds charts as images", len(imgs) - 2 >= 8, str(len(imgs) - 2))
        subprocess.run(["pdftoppm", "-r", "70", "-png", "-f", "1", "-l", "1", pdf, f"{SHOT}/pdf_title"]); subprocess.run(["pdftoppm", "-r", "70", "-png", "-f", "3", "-l", "3", pdf, f"{SHOT}/pdf_summary"])
        subprocess.run(["pdftoppm", "-r", "70", "-png", "-f", "7", "-l", "7", pdf, f"{SHOT}/pdf_charts"]); subprocess.run(["pdftoppm", "-r", "70", "-png", "-f", str(pages - 4), "-l", str(pages - 4), pdf, f"{SHOT}/pdf_predictive"])
        chk("status line reports the download", "Downloaded DataPilot_Demo_Report.pdf" in await pg.inner_text("#rp-status"))

        async with pg.expect_download() as d:
            await pg.click("#rp-html")
        dl = await d.value; hp = await save(dl, dl.suggested_filename); h = open(hp, encoding="utf-8").read()
        chk("HTML download safe filename, CSP, no script, charts embedded", dl.suggested_filename == "DataPilot_Demo_Report.html" and "Content-Security-Policy" in h and "<script" not in h.lower() and h.count("data:image/png;base64,") >= 8)
        pg2 = await ctx.new_page(); await pg2.goto("file://" + hp); await pg2.wait_for_timeout(700)
        chk("downloaded HTML opens standalone with charts", await pg2.locator("img.fig").count() >= 8 and all(w > 100 for w in await pg2.locator("img.fig").evaluate_all("els=>els.map(e=>e.naturalWidth)")))
        await pg2.screenshot(path=f"{SHOT}/05_exported_html.png", full_page=False); await pg2.close()

        async with pg.expect_download() as d:
            await pg.click("#rp-csv")
        dl = await d.value; zp = await save(dl, dl.suggested_filename); z = zipfile.ZipFile(zp)
        chk("CSV 'all' downloads a ZIP of tables", dl.suggested_filename.endswith(".zip") and len(z.namelist()) >= 10 and "model_metrics.csv" in z.namelist(), str(z.namelist()))
        await pg.select_option("#rp-tbl", "model_metrics")
        async with pg.expect_download() as d:
            await pg.click("#rp-csv")
        dl = await d.value; cp = await save(dl, dl.suggested_filename); c = open(cp, encoding="utf-8-sig").read()
        chk("single-table CSV has header and metric rows", dl.suggested_filename.endswith("model_metrics.csv") and c.startswith("Metric,Value") and "RMSE" in c, c[:80])

        # ---------- section selection changes the report
        await pg.click("#rp-none"); await pg.check('input[name=rp-sec][value=overview]'); await pg.check('input[name=rp-sec][value=predictive]')
        await pg.click("#rp-gen"); await pg.wait_for_timeout(5000); await pg.wait_for_function("document.querySelector('#rp-status').textContent.startsWith('Generated')")
        t2 = await pg.frame_locator("#rp-frame").locator("body").inner_text()
        chk("only the selected sections appear", "Dataset overview" in t2 and "Predictive analytics" in t2 and "Exploratory data analysis" not in t2 and "Conclusion" not in t2)
        await pg.click("#rp-all")

        # ---------- server errors are shown plainly (no internals)
        await pg.route("**/api/report/preview", lambda r: r.fulfill(status=500, content_type="application/json", body=json.dumps({"detail": "Traceback /srv/x.py"})))
        await pg.click("#rp-gen"); await pg.wait_for_timeout(700)
        e = await pg.inner_text("#rp-err")
        chk("500 shows a friendly message without internals", "could not build the report" in e and "Traceback" not in e and "/srv" not in e, e)
        await pg.unroute("**/api/report/preview")
        await pg.route("**/api/report/pdf", lambda r: r.fulfill(status=501, content_type="application/json", body=json.dumps({"detail": "PDF export needs the 'reportlab' package. Run: pip install reportlab"})))
        await pg.click("#rp-pdf"); await pg.wait_for_timeout(700)
        chk("501 explains how to enable PDF", "reportlab" in await pg.inner_text("#rp-err"))
        await pg.unroute("**/api/report/pdf")

        # ---------- injection: hostile dataset + hostile report text, in the real UI
        await pg.evaluate("localStorage.setItem('dp_sid_backup', localStorage.getItem('dp_sid'))")
        st = await pg.evaluate(UPLOAD, [HOSTILE, '"><script>window.__pwned=1</script>.csv']); chk("hostile dataset uploads", st == 200, str(st))
        await pg.goto(URL + "#/overview"); await pg.reload(); await pg.wait_for_timeout(1200)
        await pg.goto(URL + "#/report"); await pg.wait_for_selector("#rp-form"); await pg.wait_for_timeout(500)
        await pg.fill("#rp-title", "<img src=x onerror=window.__pwned=1> Report"); await pg.fill("#rp-desc", "<script>window.__pwned=1</script>"); await pg.fill("#rp-author", '"><svg onload=window.__pwned=1>')
        await pg.click("#rp-gen"); await pg.wait_for_function("document.querySelector('#rp-status').textContent.startsWith('Generated')", timeout=60000); await pg.wait_for_timeout(1000)
        chk("no script ran in page or preview", await pg.evaluate("window.__pwned") is None and not any("DIALOG" in x for x in errs))
        frame_el = await pg.query_selector("#rp-frame"); fobj = await frame_el.content_frame()
        chk("preview document has no injected elements", await fobj.evaluate("document.querySelectorAll('script, svg, iframe, img[src=x], [onerror], [onload]').length") == 0)
        chk("hostile text shown as visible plain text", "<img src=x onerror=window.__pwned=1>" in await fobj.evaluate("document.body.innerText"))
        chk("page chrome itself does not render the hostile name as HTML", await pg.evaluate("document.querySelectorAll('img[src=x], #app script').length") == 0)
        async with pg.expect_download() as d:
            await pg.click("#rp-pdf")
        dl = await d.value; hp_ = await save(dl, dl.suggested_filename)
        chk("hostile title -> safe PDF filename and valid PDF", re.fullmatch(r"[A-Za-z0-9._-]+\.pdf", dl.suggested_filename) and open(hp_, "rb").read(5) == b"%PDF-", dl.suggested_filename)
        async with pg.expect_download() as d:
            await pg.click("#rp-html")
        dl = await d.value; hh = open(await save(dl, dl.suggested_filename), encoding="utf-8").read()
        chk("hostile HTML export is inert", "<script" not in hh.lower() and "<svg" not in hh.lower() and "onerror=window" not in re.sub(r"&lt;[^&]*&gt;", "", hh) and re.fullmatch(r"[A-Za-z0-9._-]+\.html", dl.suggested_filename), dl.suggested_filename)
        await pg.screenshot(path=f"{SHOT}/06_hostile_preview.png", full_page=False)
        await pg.evaluate("localStorage.removeItem('dp_sid')")           # fresh session (dataset isolation)
        await pg.goto(URL); await pg.wait_for_timeout(1200)
        st = await pg.evaluate("fetch('/api/report/options',{headers:{'X-Session':localStorage.getItem('dp_sid')}}).then(r=>r.status)")
        chk("a different browser session cannot reach the previous session's report", st == 409, str(st))
        await pg.evaluate("localStorage.setItem('dp_sid', localStorage.getItem('dp_sid_backup'))")

        # ---------- responsive
        await pg.evaluate("fetch('/api/dataset/reset',{method:'POST',headers:{'X-Session':localStorage.getItem('dp_sid')}})"); await pg.goto(URL); await pg.reload(); await pg.wait_for_timeout(1000)
        await pg.click("#try"); await pg.wait_for_timeout(1800)
        chk("demo dataset reloaded for the responsive and regression checks", "648" in await pg.inner_text("body"))
        for w, h_, tag in ((820, 1100, "tablet"), (390, 844, "mobile")):
            await pg.set_viewport_size({"width": w, "height": h_}); await pg.goto(URL + "#/report"); await pg.wait_for_selector("#rp-form", timeout=8000); await pg.wait_for_timeout(700)
            await pg.click("#rp-gen"); await pg.wait_for_selector("#rp-frame:not([hidden])", timeout=60000); await pg.wait_for_timeout(900)
            over = await pg.evaluate("(()=>{const w=document.documentElement.clientWidth;const bad=[...document.querySelectorAll('.rp-cfg, .rp-cfg *, #rp-sum, #rp-sum *, .rp-exp, .rp-exp *, #rp-frame')].filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&(r.right>w+1||r.left<-1)});return [bad.length, bad.slice(0,3).map(e=>e.tagName+'.'+e.className), document.documentElement.scrollWidth-w]})()")
            await pg.goto(URL + "#/overview"); await pg.wait_for_timeout(600)
            base = await pg.evaluate("document.documentElement.scrollWidth-document.documentElement.clientWidth")
            chk(f"{tag}: no report element overflows the viewport", over[0] == 0, str(over))
            chk(f"{tag}: report page adds no horizontal scroll beyond the existing baseline", over[2] <= base, f"report {over[2]} vs overview {base}")
            await pg.goto(URL + "#/report"); await pg.wait_for_selector("#rp-form"); await pg.wait_for_timeout(700)
            await pg.screenshot(path=f"{SHOT}/07_{tag}.png", full_page=True)
        await pg.set_viewport_size({"width": 1440, "height": 900})
        await pg.emulate_media(color_scheme="light"); await pg.goto(URL + "#/report"); await pg.wait_for_selector("#rp-form"); await pg.wait_for_timeout(600)
        await pg.screenshot(path=f"{SHOT}/08_light_theme.png", full_page=False); await pg.emulate_media(color_scheme="dark")

        # ---------- earlier phases still work in the browser
        routes = await pg.evaluate("[...document.querySelectorAll('#side a[href^=\"#/\"]')].map(a=>a.getAttribute('href'))")
        before = len(errs)
        for r_ in routes:
            if r_.endswith("/report"): continue
            await pg.goto(URL + r_); await pg.wait_for_timeout(1100)
            txt_ = await pg.inner_text("#view") if await pg.query_selector("#view") else await pg.inner_text("body")
            chk(f"earlier page {r_} renders", len(txt_) > 80 and "Cannot reach" not in txt_, txt_[:80])
        chk("no console errors across all pages", len(errs) == before and not [x for x in errs if "PAGEERROR" in x or "DIALOG" in x], str(errs[:3]))
        await pg.goto(URL + "#/predict"); await pg.wait_for_selector("#pa-target", timeout=8000)
        chk("Predictive Analytics page still loads its form", await pg.is_visible("#pa-form"))
        await b.close()
    ok = sum(1 for r in results if r[0])
    print(f"\n{ok}/{len(results)} browser checks passed"); print("console errors:", errs[:5])
    json.dump([{"ok": r[0], "name": r[1], "detail": r[2]} for r in results], open(f"{SHOT}/results.json", "w"), indent=1)
    raise SystemExit(0 if ok == len(results) else 1)

asyncio.run(main())
