"""Screenshot an MLflow trace (through the tunnel) with the server span's attributes shown."""
import sys

from playwright.sync_api import sync_playwright

base, trace_id, out = sys.argv[1:4]
exe = "/Users/yucheng/Library/Caches/ms-playwright/chromium-1248/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=exe, headless=True)
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    page.goto(f"{base}/#/experiments/0/traces?selectedEvaluationId={trace_id}")
    page.wait_for_timeout(6000)
    texts = page.locator("text=POST /v1/chat/completions").all()
    print("server span labels found:", len(texts))
    if texts:
        texts[-1].click()
        page.wait_for_timeout(1500)
    tab = page.get_by_role("tab", name="Attributes")
    if not tab.count():
        tab = page.get_by_text("Attributes", exact=True)
    tab.first.click()
    page.wait_for_timeout(1500)
    page.evaluate("""() => { const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        let n; while ((n = w.nextNode())) { if (/^[0-9a-f]{64}$/.test(n.textContent.trim())) n.textContent = '(hash of a throwaway rig key, hidden)'; } }""")
    anchor = page.get_by_text("litellm.call_id", exact=True)
    if anchor.count():
        anchor.first.evaluate("e => e.scrollIntoView({block: 'start'})")
        page.wait_for_timeout(800)
    page.screenshot(path=out)
    print(page.url)
    browser.close()
