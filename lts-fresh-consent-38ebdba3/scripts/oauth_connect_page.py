"""usage: oauth_connect_page.py <browser-state-file>  Opens the rig /_start link in headless Chrome like the user would, clicks Connect and/or
Finish connecting if shown, aborts (and records, names only) any request to the identity provider. Prints page text and hops, no secrets."""
import asyncio, sys, json, time
from urllib.parse import urlsplit, parse_qs
from playwright.async_api import async_playwright
HOST="<public-gateway-host>"
async def main():
    hops=[]; cap={}
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path="$HOME/.local/bin/google-chrome", headless=True, args=[f"--host-resolver-rules=MAP {HOST}:443 127.0.0.1:4443","--ignore-certificate-errors","--no-sandbox"])
        import os; st=sys.argv[1]; ctx=await b.new_context(ignore_https_errors=True, storage_state=st if os.path.exists(st) else None); pg=await ctx.new_page()
        async def route(r):
            u=urlsplit(r.request.url); q=parse_qs(u.query); sc=(q.get("scope") or [""])[0].split()
            cap.update(host=u.netloc, path=u.path, scope_tokens=len(sc), has_offline_access="offline_access" in sc, param_names=sorted(q))
            await r.abort()
        await ctx.route("**://*.atlassian.com/**", route)
        pg.on("response", lambda r: hops.append(f"{r.status} {r.request.method} {urlsplit(r.url).netloc.replace(HOST,'<gateway>')}{urlsplit(r.url).path}") if "_next" not in r.url and "asset-prefix" not in r.url else None)
        try: await pg.goto(f"https://{HOST}/_start", timeout=60000)
        except Exception as e: hops.append("goto: "+type(e).__name__)
        await pg.wait_for_timeout(15000)
        txt=(await pg.inner_text("body"))[:300].replace("\n"," | ")
        for name in ("Connect", "Finish connecting"):
            try:
                await pg.get_by_role("button", name=name, exact=True).click(timeout=6000); hops.append("clicked: "+name); await pg.wait_for_timeout(8000)
            except Exception as e: hops.append("no button: "+name)
        print(json.dumps({"page_text":txt,"atlassian_request":cap,"hops":hops[-25:]},indent=1))
        await ctx.storage_state(path=st); print("cookie_names", sorted(c["name"].split("_flow_")[0] for c in await ctx.cookies()))
        await b.close()
asyncio.run(main())
