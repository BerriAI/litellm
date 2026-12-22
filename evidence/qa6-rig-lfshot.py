"""Headless screenshots of the local Langfuse UI (its own browser instance, not the shared Playwright window).
Usage: lfshot.py <out dir> <search text> <png name> [<search text> <png name> ...]
Signs in with the round's throwaway local Langfuse user, opens the project's Observations table, searches the text,
and saves a screenshot per search."""

import sys

from playwright.sync_api import sync_playwright

S = "/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa6r"
env = dict(line.strip().split("=", 1) for line in open(f"{S}/sec/lf.env") if "=" in line)
out_dir = sys.argv[1]
pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
BASE = "http://localhost:26705"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1600, "height": 900})
    page.goto(f"{BASE}/auth/sign-in")
    page.fill("input[name=email]", "qa6x58679@example.com")
    page.fill("input[type=password]", env["LF_USER_PW"])
    page.click("button[type=submit]")
    page.wait_for_url(lambda u: "sign-in" not in u, timeout=60000)
    for text, name in pairs:
        page.goto(f"{BASE}/project/qa6x58679/observations")
        page.wait_for_timeout(4000)
        box = page.get_by_placeholder("Search", exact=False).first
        box.fill(text)
        box.press("Enter")
        page.wait_for_timeout(5000)
        page.screenshot(path=f"{out_dir}/{name}", full_page=False)
        print("saved", name)
    browser.close()
