"""usage: fx_ops.py <keyfile> [method ...]  MCP operations through the gateway to the local fixture with a virtual key (never printed).
Prints HTTP status, JSON-RPC outcome and any WWW-Authenticate challenge per operation."""
import json, sys, httpx
tok = open(sys.argv[1]).read().strip(); U = "http://127.0.0.1:4422/scope_fixture/mcp"
H = {"Authorization": "Bearer " + tok, "Accept": "application/json, text/event-stream", "Content-Type": "application/json", "MCP-Protocol-Version": "2025-06-18"}
PARAMS = {"tools/list": {}, "tools/call": {"name": "scope_fixture-read_thing", "arguments": {}}, "prompts/list": {}, "prompts/get": {"name": "scope_fixture-greet"},
          "resources/list": {}, "resources/templates/list": {}, "resources/read": {"uri": "fx://doc"}}
def rpc(c, method, params=None, id_=None):
    r = c.post(U, json={"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {}), **({"id": id_} if id_ is not None else {})}, headers=H)
    if r.headers.get("mcp-session-id"): H["Mcp-Session-Id"] = r.headers["mcp-session-id"]
    t = r.text
    if "text/event-stream" in r.headers.get("content-type", ""):
        d = [l[5:].strip() for l in t.splitlines() if l.startswith("data:")]; t = d[-1] if d else ""
    try: j = json.loads(t)
    except Exception: j = {}
    return r, j
with httpx.Client(timeout=60) as c:
    r, j = rpc(c, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "mcp-backport-verifier", "version": "0"}}, 1)
    print("initialize", r.status_code, "www-authenticate:", (r.headers.get("www-authenticate") or "")[:60] or None)
    rpc(c, "notifications/initialized")
    for i, m in enumerate(sys.argv[2:] or list(PARAMS), 2):
        r, j = rpc(c, m, PARAMS[m], i); res = j.get("result") or {}
        size = {k: len(v) for k, v in res.items() if isinstance(v, list)}
        ch = r.headers.get("www-authenticate"); err = j.get("error") or ({"isError": True} if res.get("isError") else None)
        print(f"{m:26s} http {r.status_code} | result {size or (sorted(res) if res else None)} | error {json.dumps(err)[:140] if err else None} | challenge {('insufficient_scope' in ch) if ch else None}")
