"""Main source checkout has no dashboard build, so /ui/connect is 404. This drives, over HTTP against the gateway, the same
requests the dashboard Connect button and Finish form send (read from litellm/ui/litellm-dashboard/src: hooks/useUserMcpOAuthFlow.tsx,
components/networking.tsx, components/chat/ConnectFlowBanner.tsx). NOT a UI end-to-end run: PKCE/state are generated here, not by the page.
usage: main_fx_connect.py <claude login transcript>   env UI_USERNAME UI_PASSWORD. Prints paths, statuses, scope lists; no token values."""
import asyncio, base64, hashlib, json, os, re, secrets, sys
from urllib.parse import urlsplit, parse_qs, urlencode
from playwright.async_api import async_playwright
G = "http://127.0.0.1:4422"
t = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07", "", open(sys.argv[1], errors="replace").read())
s = t.index("http://127.0.0.1:44"); url = re.sub(r"[^\x21-\x7e]", "", t[s:t.index("Waiting for authorization", s)])
out = {"steps": []}
def step(name, **kw): out["steps"].append({"step": name, **kw})
def path(u): p = urlsplit(u); return p.netloc + p.path
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="~/.local/bin/google-chrome", headless=True); ctx = await b.new_context(); pg = await ctx.new_page()
        nav = []; pg.on("response", lambda r: nav.append(f"{r.status} {r.request.method} {path(r.url)}") if r.request.is_navigation_request() else None)
        lr = await ctx.request.post(G + "/v2/login", data={"username": os.environ["UI_USERNAME"], "password": os.environ["UI_PASSWORD"]})
        lj = await lr.json() if lr.ok else {}
        tok = next((c["value"] for c in await ctx.cookies() if c["name"] == "token"), None) or lj.get("token") or lj.get("key")
        if tok and tok.count(".") == 2:
            pl = tok.split(".")[1]; claims = json.loads(base64.urlsafe_b64decode(pl + "=" * (-len(pl) % 4))); out["session_claim_names"] = sorted(claims); out["session_user_id"] = claims.get("user_id"); tok = claims.get("key") or tok
        step("POST /v2/login", status=lr.status, session_token_present=bool(tok), response_keys=sorted(lj) if isinstance(lj, dict) else None)
        H = {"Authorization": f"Bearer {tok}"}
        await pg.goto(url); handle = parse_qs(urlsplit(pg.url).query)["connect_flow"][0]
        step("client authorize url -> connect page", navigations=list(nav)); nav.clear()
        fr = await ctx.request.get(G + "/authorize/flow?flow=" + handle); flow = await fr.json()
        step("GET /authorize/flow", status=fr.status, state=flow.get("state"), connected=flow.get("connected"), server_name=flow.get("server_name"), requested_scopes=flow.get("requested_scopes"))
        sid = flow["server_id"]; scopes = flow.get("requested_scopes") or []
        rr = await ctx.request.post(f"{G}/v1/mcp/server/oauth/{sid}/register", headers={**H, "Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
            data=json.dumps({"client_name": flow.get("server_name") or sid, "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"], "token_endpoint_auth_method": "none"}))
        rj = await rr.json() if rr.ok else {}; cid = rj.get("client_id"); csec = rj.get("client_secret")
        step("POST /v1/mcp/server/oauth/{id}/register", status=rr.status, client_id_present=bool(cid))
        ver = secrets.token_urlsafe(48); chal = base64.urlsafe_b64encode(hashlib.sha256(ver.encode()).digest()).rstrip(b"=").decode(); st = secrets.token_hex(16)
        redir = G + "/ui/mcp/oauth/callback"
        q = {"redirect_uri": redir, "state": st, "response_type": "code", "code_challenge": chal, "code_challenge_method": "S256"}
        if cid: q["client_id"] = cid
        if scopes: q["scope"] = " ".join(scopes)
        provider = []
        pg.on("request", lambda r: provider.append({"host_path": path(r.url), "scope": (parse_qs(urlsplit(r.url).query).get("scope") or [None])[0]}) if r.is_navigation_request() and ":4430/authorize" in r.url else None)
        await pg.goto(f"{G}/v1/mcp/server/oauth/{sid}/authorize?" + urlencode(q))
        cb = parse_qs(urlsplit(pg.url).query)
        step("GET /v1/mcp/server/oauth/{id}/authorize -> provider -> callback", navigations=list(nav), provider_authorize_requests=provider,
             callback_path=path(pg.url), callback_params=sorted(cb), state_matches=(cb.get("state") or [None])[0] == st)
        body = {"grant_type": "authorization_code", "code": (cb.get("code") or [""])[0], "code_verifier": ver, "redirect_uri": redir}
        if cid: body["client_id"] = cid
        if csec: body["client_secret"] = csec
        tr = await ctx.request.post(f"{G}/v1/mcp/server/oauth/{sid}/token", headers={**H, "Content-Type": "application/x-www-form-urlencoded"}, data=urlencode(body))
        tj = await tr.json() if tr.ok else {}
        granted = tj["scope"].split() if isinstance(tj.get("scope"), str) else scopes
        step("POST /v1/mcp/server/oauth/{id}/token", status=tr.status, response_keys=sorted(tj), scope=tj.get("scope"), error=None if tr.ok else (await tr.text())[:300])
        if tr.ok:
            sr = await ctx.request.post(f"{G}/v1/mcp/server/{sid}/oauth-user-credential", headers={**H, "Content-Type": "application/json"},
                data=json.dumps({"access_token": tj["access_token"], "refresh_token": tj.get("refresh_token"), "expires_in": tj.get("expires_in"), "scopes": granted}))
            step("POST /v1/mcp/server/{id}/oauth-user-credential", status=sr.status, error=None if sr.ok else (await sr.text())[:300])
            fr2 = await ctx.request.get(G + "/authorize/flow?flow=" + handle); f2 = await fr2.json()
            step("GET /authorize/flow (after connect)", status=fr2.status, state=f2.get("state"), connected=f2.get("connected"))
            cr = await ctx.request.post(G + "/authorize/complete", form={"flow": handle}, max_redirects=0)
            loc = cr.headers.get("location", "")
            step("POST /authorize/complete", status=cr.status, location_host_path=path(loc) if loc else None, location_params=sorted(parse_qs(urlsplit(loc).query)) if loc else None)
            if loc:
                try: dr = await ctx.request.get(loc); step("deliver code to CLI loopback", status=dr.status)
                except Exception as e: step("deliver code to CLI loopback", error=type(e).__name__)
        await b.close()
    print(json.dumps(out, indent=1))
asyncio.run(main())
