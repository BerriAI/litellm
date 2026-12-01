"""Verifier-only edge: reverse-proxies to the gateway on 4412, records /_verifier_cb, and offers a
CONNECT proxy (4444) that sends the preview hostname to the local TLS listener (4443)."""
import asyncio, pathlib, ssl, sys
from aiohttp import web, ClientSession, ClientTimeout
HOST = "<public-gateway-host>"
UP = "http://127.0.0.1:4412"
import json, re, time
from urllib.parse import urlsplit, parse_qs
CB = pathlib.Path(__file__).with_name("callback.txt")
ENV = pathlib.Path(__file__).with_name("gw.env")
START = pathlib.Path(__file__).with_name("start_url.txt")
LOCS = pathlib.Path(__file__).with_name("upstream_redirects.jsonl")
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "upgrade", "content-length", "content-encoding", "host"}

FRESH = __import__("os").path.expanduser("~/evidence/mcp-backports/scripts/oauth_fresh_login.sh")

async def handle(req: web.Request):
    if req.path == "/_verifier_cb":
        CB.write_text(req.path_qs)
        return web.Response(text="Callback received by the verifier. You can close this tab.")
    if req.path == "/_start":
        # every visit starts a new CLI login so the state, PKCE and the CLI's wait window are fresh
        proc = await asyncio.create_subprocess_exec(FRESH, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        if await proc.wait() != 0:
            return web.Response(status=503, text="Could not start a new Claude Code login. Tell the verifier; nothing to do on your side.")
        out = web.Response(status=302, headers={"Location": START.read_text().strip()})
        # expire only the task gateway's own cookies: an earlier build on this hostname leaves a UI session whose key
        # is absent from the current build's database
        for name in req.cookies:
            if name in ("token", "litellm_return_url") or name.startswith(("mcp_connect_flow_", "mcp_oauth_state_")):
                out.headers.add("Set-Cookie", f"{name}=; Max-Age=0; Path=/; Secure; HttpOnly; SameSite=Lax")
                out.headers.add("Set-Cookie", f"{name}=; Max-Age=0; Path=/")
        return out
    if req.path == "/_login":
        env = dict(l.strip().split("=", 1) for l in ENV.read_text().splitlines() if "=" in l)
        async with req.app["s"].post(UP + "/v2/login", json={"username": env["UI_USERNAME"], "password": env["UI_PASSWORD"]},
                                     headers={"Host": HOST, "Cookie": req.headers.get("Cookie", "")}) as r:
            out = web.Response(status=302 if r.status == 200 else 502, headers={"Location": "/login/resume"})
            for v in r.headers.getall("Set-Cookie", []):
                out.headers.add("Set-Cookie", v)
            return out
    if req.path == "/sso/key/generate" and req.method == "GET":
        # release-line gateways render a username/password form here; the edge signs in with the task UI user
        # so the consenting user never handles a gateway password
        env = dict(l.strip().split("=", 1) for l in ENV.read_text().splitlines() if "=" in l)
        s0 = req.app["s"]
        base_headers = {"Host": HOST, "X-Forwarded-Proto": "https"}
        jar = dict(req.cookies)
        async with s0.get(UP + req.path_qs, headers={**base_headers, "Cookie": "; ".join(f"{k}={v}" for k, v in jar.items())}, allow_redirects=False) as r1:
            first = r1.headers.getall("Set-Cookie", [])
        for v in first:
            k, _, rest = v.partition("="); jar[k.strip()] = rest.split(";", 1)[0]
        async with s0.post(UP + "/login", data={"username": env["UI_USERNAME"], "password": env["UI_PASSWORD"]},
                           headers={**base_headers, "Cookie": "; ".join(f"{k}={v}" for k, v in jar.items())}, allow_redirects=False) as r2:
            out = web.Response(status=r2.status if r2.status in (302, 303) else 502, headers={"Location": r2.headers.get("Location", "/")})
            for v in first + r2.headers.getall("Set-Cookie", []):
                out.headers.add("Set-Cookie", v)
            return out
    body = await req.read()
    headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
    headers["Host"] = HOST
    headers["Accept-Encoding"] = "identity"
    s: ClientSession = req.app["s"]
    async with s.request(req.method, UP + req.path_qs, headers=headers, data=body or None, allow_redirects=False) as r:
        loc = r.headers.get("Location", "")
        if "atlassian.com" in loc:
            q = parse_qs(urlsplit(loc).query); sc = (q.get("scope") or [""])[0].split()
            with LOCS.open("a") as f:
                f.write(json.dumps({"t": time.time(), "from": req.path, "host": urlsplit(loc).netloc, "path": urlsplit(loc).path,
                    "params": sorted(q), "scope_tokens": len(sc), "has_offline_access": "offline_access" in sc,
                    "scope": sc, "redirect_uri": (q.get("redirect_uri") or [None])[0], "resource": (q.get("resource") or [None])[0],
                    "prompt": (q.get("prompt") or [None])[0]}) + "\n")
        if re.match(r"http://(localhost|127\.0\.0\.1):\d+/callback\?", loc):
            q = parse_qs(urlsplit(loc).query)
            async with s.get(loc.replace("localhost", "127.0.0.1", 1)) as cr:
                st = cr.status
            with LOCS.open("a") as f:
                f.write(json.dumps({"t": time.time(), "from": req.path, "cli_callback": urlsplit(loc).netloc, "params": sorted(q),
                    "error": q.get("error"), "error_description": q.get("error_description"), "cli_status": st}) + "\n")
            return web.Response(text=f"Callback delivered to the remote Claude Code CLI (status {st}, params {sorted(q)}). You can close this tab.")
        out = web.StreamResponse(status=r.status)
        for k, v in r.headers.items():
            if k.lower() == "location" and v.rstrip("/").endswith("/ui/login"):
                v = "/_login"
            if k.lower() not in HOP:
                out.headers.add(k, v)
        await out.prepare(req)
        async for chunk in r.content.iter_any():
            await out.write(chunk)
        await out.write_eof()
        return out

async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data); await w.drain()
    except Exception:
        pass
    finally:
        w.close()

async def connect_proxy(r, w):
    line = (await r.readline()).decode()
    while (await r.readline()) not in (b"\r\n", b""):
        pass
    parts = line.split()
    if len(parts) < 2 or parts[0] != "CONNECT":
        w.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n"); w.close(); return
    host, _, port = parts[1].rpartition(":")
    target = ("127.0.0.1", 4443) if host == HOST else (host, int(port))
    try:
        ur, uw = await asyncio.open_connection(*target)
    except Exception:
        w.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n"); w.close(); return
    w.write(b"HTTP/1.1 200 Connection established\r\n\r\n"); await w.drain()
    await asyncio.gather(pipe(r, uw), pipe(ur, w))

async def main():
    app = web.Application(client_max_size=64 * 2**20, handler_args={"max_field_size": 262144, "max_line_size": 262144})
    app.router.add_route("*", "/{tail:.*}", handle)
    app["s"] = ClientSession(timeout=ClientTimeout(total=None), auto_decompress=False, max_field_size=262144, max_line_size=262144)
    runner = web.AppRunner(app); await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 4410).start()
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH); ctx.load_cert_chain("tls.crt", "tls.key")
    await web.TCPSite(runner, "127.0.0.1", 4443, ssl_context=ctx).start()
    await asyncio.start_server(connect_proxy, "127.0.0.1", 4444)
    await asyncio.Event().wait()
asyncio.run(main())
