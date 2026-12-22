"""Screenshots of the admin's Jaeger view (and optionally Langfuse) for the trace that carries a key alias, in a
private headless browser. Usage: shoot4.py <out png stem> <jaeger service> <key alias> [span to open] [--langfuse]"""

import os
import sys

import httpx
from playwright.sync_api import sync_playwright

SEC = "$SCRATCH/qa4r/sec"
EXE = "$HOME/Library/Caches/ms-playwright/chromium-1260/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
LF = dict(line.strip().split("=", 1) for line in open(f"{SEC}/lf.env") if "=" in line)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
stem, service, alias = args[0], args[1], args[2]
span = args[3] if len(args) > 3 else None
langfuse = "--langfuse" in sys.argv

data = httpx.get("http://127.0.0.1:25204/api/traces", params={"service": service, "lookback": "2h", "limit": 3000},
                 timeout=60).json()["data"]
mine = [t for t in data if any(tag.get("value") == alias for s in t["spans"] for tag in s.get("tags", []))]
fewest = os.environ.get("QA_PICK") == "fewest"  # the shadow's own trace, which holds only its LLM span
mine.sort(key=lambda t: (not (span and any(s["operationName"] == span for s in t["spans"])),
                         len(t["spans"]) if fewest else -len(t["spans"])))
if not mine:
    print(f"no trace for {alias} in {service}")
    sys.exit(2)
trace_id = mine[0]["traceID"]
print("trace", trace_id, "spans", sorted({s["operationName"] for s in mine[0]["spans"]}))

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=EXE, headless=True)
    page = browser.new_page(viewport={"width": 1500, "height": 1000})
    page.goto(f"http://localhost:25204/trace/{trace_id}")
    page.wait_for_selector("text=Trace Start", timeout=30000)
    page.wait_for_timeout(1500)
    if span:
        hits = page.get_by_text(span, exact=True)
        # A single-span trace also shows the span name in the trace title, so take the span row, the last match.
        (hits.last if os.environ.get("QA_SPAN_LAST") == "1" else hits.first).click()
        page.wait_for_timeout(1000)
        page.get_by_text("Tags", exact=False).first.click()
        page.wait_for_timeout(800)
    page.screenshot(path=f"{stem}-jaeger.png", full_page=True)
    if langfuse:
        page.goto("http://localhost:25205/auth/sign-in")
        page.fill("input[name=email]", "qa4x58679@example.com")
        page.fill("input[name=password]", LF["LF_USER_PW"])
        page.get_by_role("button", name="Sign in").click()
        page.wait_for_url("**/", timeout=30000)
        page.wait_for_timeout(2000)
        obs = httpx.get("http://127.0.0.1:25205/api/public/observations", params={"limit": 100, "name": f"litellm:{alias}"},
                        auth=(LF["LF_PK"], LF["LF_SK"]), timeout=60).json()["data"]
        lf_trace = obs[0]["traceId"]
        print("langfuse trace", lf_trace, "observations", len(obs))
        page.goto(f"http://localhost:25205/project/qa4x58679/traces/{lf_trace}")
        page.wait_for_timeout(8000)
        page.screenshot(path=f"{stem}-langfuse.png", full_page=True)
    browser.close()
print("ok", os.path.basename(stem))
