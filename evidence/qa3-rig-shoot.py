"""Screenshots of the admin's Jaeger and Langfuse views for one trace, in a private headless browser.
Usage: shoot.py <tag> <trace id> [span to open]"""

import sys

from playwright.sync_api import sync_playwright

SEC = "$SCRATCH/qa3r/sec"
OUT = "$HOME/rigs/lit11195/stamp/qa3"
EXE = "$HOME/Library/Caches/ms-playwright/chromium-1260/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
LF = dict(line.strip().split("=", 1) for line in open(f"{SEC}/lf.env") if "=" in line)

tag, trace_id = sys.argv[1], sys.argv[2]
span = sys.argv[3] if len(sys.argv) > 3 else None

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=EXE, headless=True)
    page = browser.new_page(viewport={"width": 1500, "height": 1000})
    page.goto(f"http://localhost:29404/trace/{trace_id}")
    page.wait_for_selector("text=POST", timeout=30000)
    page.wait_for_timeout(1500)
    if span:
        page.get_by_text(span, exact=True).first.click()
        page.wait_for_timeout(1000)
        tags = page.get_by_text("Tags", exact=False).first
        tags.click()
        page.wait_for_timeout(800)
    page.screenshot(path=f"{OUT}/{tag}-jaeger.png", full_page=True)
    page.goto("http://localhost:29405/auth/sign-in")
    page.fill("input[name=email]", "qa3x58679@example.com")
    page.fill("input[name=password]", LF["LF_USER_PW"])
    page.get_by_role("button", name="Sign in").click()
    page.wait_for_url("**/", timeout=30000)
    page.wait_for_timeout(2000)
    page.goto(f"http://localhost:29405/project/qa3x58679/traces/{trace_id}")
    page.wait_for_timeout(8000)
    page.screenshot(path=f"{OUT}/{tag}-langfuse.png", full_page=True)
    browser.close()
print("ok")
