"""usage: fx_browser.py <login .out file>  Drives the gateway Connect page for the local fixture in headless Chrome:
reads the authorize URL Claude Code printed, signs in to the gateway UI if asked (UI_USERNAME/UI_PASSWORD from env),
clicks Connect and Finish connecting. Prints page text and hop list (paths only), no secrets."""
import asyncio, json, os, re, sys
from urllib.parse import urlsplit
from playwright.async_api import async_playwright
t = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07", "", open(sys.argv[1], errors="replace").read())
s = t.index("http://127.0.0.1:44"); url = re.sub(r"[^\x21-\x7e]", "", t[s:t.index("Waiting for authorization", s)])
async def main():
    hops = []
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="<home>/.local/bin/google-chrome", headless=True)
        ctx = await b.new_context(); pg = await ctx.new_page()
        keep = lambda u: not any(x in u for x in ("_next", "asset-prefix", ".png", ".ico", ".js", ".css", "sentry", "get_image", "ui_settings", "theme", "release", "blog", "readiness"))
        pg.on("response", lambda r: hops.append(f"{r.status} {r.request.method} {urlsplit(r.url).netloc}{urlsplit(r.url).path}") if keep(r.url) else None)
        try: await pg.goto(url, timeout=60000)
        except Exception as e: hops.append("goto: " + type(e).__name__)
        await pg.wait_for_timeout(6000)
        if await pg.locator('input[type="password"]').count():
            await pg.locator('input[name="username"], input[type="text"]').first.fill(os.environ["UI_USERNAME"])
            await pg.locator('input[type="password"]').first.fill(os.environ["UI_PASSWORD"])
            await pg.locator('input[type="submit"], button[type="submit"]').first.click(); hops.append("ui-login-submitted")
            await pg.wait_for_timeout(10000)
        texts = []
        for name in ("Connect", "Finish connecting"):
            texts.append((await pg.inner_text("body"))[:260].replace("\n", " | "))
            try:
                await pg.get_by_role("button", name=name, exact=True).click(timeout=8000); hops.append(f"clicked: {name}"); await pg.wait_for_timeout(7000)
            except Exception as e: hops.append(f"no button: {name}")
        print(json.dumps({"page_text_before_each_click": texts, "final_url_path": urlsplit(pg.url).netloc + urlsplit(pg.url).path, "hops": hops[-40:]}, indent=1))
        await b.close()
asyncio.run(main())
