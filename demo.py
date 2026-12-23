"""Test the static dashboard against Python results and capture the public walkthrough."""
import csv
import json
import os
import subprocess
import tempfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pandas as pd
from playwright.sync_api import sync_playwright, expect
from engine import metrics

site = Path("site")
report = json.loads((site / "report.json").read_bytes())
traces = pd.DataFrame(report["traces"])
server = ThreadingHTTPServer(("127.0.0.1",0),partial(SimpleHTTPRequestHandler,directory=str(site)))
Thread(target=server.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=os.getenv("CHROME"))
    page = browser.new_page(viewport={"width":1360,"height":940})
    errors = []
    page.on("pageerror",lambda e: errors.append(str(e)))
    page.goto(f"http://127.0.0.1:{server.server_port}/")
    captions = []

    def capture(caption):
        page.screenshot(path=Path(tmp)/f"scene{len(captions)}.png")
        captions.append(caption)

    expect(page.locator("#insight")).to_contain_text("Same total")
    page.screenshot(path=site/"overview.png")
    capture("At 20 reviews per month, the simple rule and logistic regression each find 74 failures.")
    for k in [5,10,50,30]:
        page.locator("#k").fill(str(k))
        for i,model in enumerate(["rule","logistic","xgboost"]):
            result=metrics(traces,model,k)
            expect(page.locator(".bar b").nth(i)).to_contain_text(str(result["hits"])+" ·")
    capture("At 30 reviews, the rule finds three more failures than the logistic model.")
    page.click("#reset")
    page.locator("#examples").evaluate("e=>e.scrollIntoView({block:'center'})")
    expect(page.locator("#examples tbody tr")).to_have_count(10)
    capture("Ten failures were caught only by the model. The rule found ten others the model missed.")
    page.select_option("#subset",label="Rule only")
    expect(page.locator("#examples tbody tr")).to_have_count(10)
    page.select_option("#subset",label="Missed by both")
    expect(page.locator("#examples tbody tr")).to_have_count(58)
    page.select_option("#subset",label="Model false alarms")
    expect(page.locator("#examples tbody tr")).to_have_count(166)
    page.click("#queue")
    page.evaluate("window.scrollTo(0,0)")
    expect(page.locator(".entry")).to_have_count(20)
    expect(page.locator("#why")).to_contain_text(report["queue"][0]["control"])
    page.screenshot(path=site/"explanation.png")
    capture("The next review queue uses December records. January outcomes are unknown.")
    page.locator(".entry").nth(1).click()
    expect(page.locator("#why")).to_contain_text(report["queue"][1]["control"])
    page.locator("#basis").evaluate("e=>e.scrollIntoView()")
    capture("Inspect which factors increased or decreased a score. The chart shows associations only.")
    with page.expect_download() as event:
        page.click("#export")
    with event.value.path().open() as f:
        rows=list(csv.DictReader(f))
    assert [r["control"] for r in rows]==[r["control"] for r in report["queue"][:20]]
    page.click("#monitor")
    page.evaluate("window.scrollTo(0,0)")
    expect(page.locator("#drift")).to_contain_text("Check")
    capture("Recent changes and test coverage shifted. Investigate before relying on the queue.")
    page.set_viewport_size({"width":375,"height":812})
    for section in ["monitor","queue","test"]:
        page.click("#"+section)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    player=browser.new_page(viewport={"width":1360,"height":1040})
    for i,caption in enumerate(captions):
        html=Path(tmp)/"frame.html"
        html.write_text(f"""<!doctype html><meta charset="utf-8"><style>
        body{{margin:0;background:#112941;color:white;font:600 25px/1.25 Arial,sans-serif}}
        img{{display:block}}div{{height:100px;display:flex;align-items:center;padding:0 36px;gap:28px}}
        b{{color:#9ee6e2;white-space:nowrap}}</style><img src="scene{i}.png">
        <div><b>0{i+1} / 06</b>{caption}</div>""",encoding="utf8")
        player.goto(html.as_uri())
        player.screenshot(path=Path(tmp)/f"frame{i}.png")
    browser.close()
    subprocess.run([os.environ.get("FFMPEG","ffmpeg"),"-loglevel","error","-y","-framerate","1/6",
                    "-i",str(Path(tmp)/"frame%d.png"),"-vf","fps=24","-c:v","libx264",
                    "-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",
                    str(site/"walkthrough.mp4")],check=True)
server.shutdown()
