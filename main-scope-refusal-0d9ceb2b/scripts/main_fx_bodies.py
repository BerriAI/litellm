"""usage: main_fx_bodies.py <keyfile> <label> <out.json>  Per MCP operation: allowed call, then the local fixture refuses it with
HTTP 403 insufficient_scope; record the caller's full response (status, WWW-Authenticate, content-type, parsed body) and the stored
grant's note via the persistent grant process. The virtual key is never printed; bodies hold fixture data only."""
import json, subprocess, sys, httpx
tok = open(sys.argv[1]).read().strip(); U = "http://127.0.0.1:4422/scope_fixture/mcp"
PARAMS = {"tools/list": {}, "tools/call": {"name": "scope_fixture-read_thing", "arguments": {}}, "prompts/list": {}, "prompts/get": {"name": "scope_fixture-greet"},
          "resources/list": {}, "resources/templates/list": {}, "resources/read": {"uri": "fx://doc"}}
def ctl(c, body): c.post("http://127.0.0.1:4430/_control", json=body)
def grantd(c, path): return c.get("http://127.0.0.1:4431/" + path, timeout=120).text.strip()
def call(c, method):
    H = {"Authorization": "Bearer " + tok, "Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": "2025-06-18"}
    def rpc(m, p=None, i=None):
        r = c.post(U, json={"jsonrpc": "2.0", "method": m, **({"params": p} if p is not None else {}), **({"id": i} if i is not None else {})}, headers=H)
        if r.headers.get("mcp-session-id"): H["Mcp-Session-Id"] = r.headers["mcp-session-id"]
        return r
    rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "mcp-backport-verifier", "version": "0"}}, 1); rpc("notifications/initialized")
    r = rpc(method, PARAMS[method], 2); t = r.text
    if "text/event-stream" in r.headers.get("content-type", ""):
        d = [l[5:].strip() for l in t.splitlines() if l.startswith("data:")]; t = d[-1] if d else ""
    try: body = json.loads(t)
    except Exception: body = {"_raw": t}
    return {"http_status": r.status_code, "www_authenticate": r.headers.get("www-authenticate"), "content_type": r.headers.get("content-type"), "body": body}
out = {"label": sys.argv[2], "cases": {}}
with httpx.Client(timeout=60) as c:
    for m in PARAMS:
        ctl(c, {"refuse": {}}); grantd(c, "clear"); ok = call(c, m); note_ok = grantd(c, "show")
        ctl(c, {"refuse": {m: "admin:x"}}); bad = call(c, m); note_bad = grantd(c, "show")
        out["cases"][m] = {"allowed": ok, "grant_after_allowed": note_ok, "refused_403_insufficient_scope": bad, "grant_after_refusal": note_bad}
        print(f"{m:26s} allowed http {ok['http_status']} | refused http {bad['http_status']} error {json.dumps(bad['body'].get('error'))[:60] if isinstance(bad['body'], dict) else None} | {note_bad}")
    ctl(c, {"refuse": {}}); grantd(c, "clear")
json.dump(out, open(sys.argv[3], "w"), indent=1, sort_keys=True)
